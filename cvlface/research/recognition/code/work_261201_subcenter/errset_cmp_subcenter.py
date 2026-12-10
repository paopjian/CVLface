"""
errset_cmp_subcenter.py - 错题集同图配 subcenter s4 分数 (定点提取版)

只对 pairs.parquet 涉及的行 (~2k 张) 从 rec 定点取图, 单卡过 TRT engine
(优先复用 /dev/shm 缓存 engine), 秒级完成; 不再全库提取。

产出:
  pairs_cmp.parquet   原列 + score_sub
  sheets_cmp/*.jpg    同图对比: 每对一个边框盒, 左图下=candidate 分数(琥珀),
                      右图下=subcenter s4 分数(蓝); 网格/顺序与原 sheets 一一对应
"""
import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=["__root__.txt"],
    pythonpath=True,
    dotenv=True,
)

import os
import time

os.environ.setdefault('TRT_BATCH_SIZE', '256')
os.environ.setdefault('TRT_NUM_WORKERS', '5')
os.environ.setdefault('TRT_DECODE', 'auto')
os.environ.setdefault('TRT_ENGINE_BS', '512')

import argparse
import numpy as np
import pandas as pd
import torch
import sklearn.preprocessing

from eval_all_trt_single import TRTInfer, build_trt_engine, get_transform
from dataset.base_dataset import MXFaceDataset


def ensure_engine(ckpt_path, cache_dir):
    """缓存 engine 存在则直接用, 否则单卡重建"""
    eng = os.path.join(cache_dir, 'model.engine')
    if os.path.isfile(eng) and os.path.getsize(eng) > 1 << 20:
        return eng
    from models import get_model
    from general_utils.config_utils import load_config
    cfg = load_config(os.path.join(ckpt_path, 'model.yaml'))
    cfg.start_from = ''
    cfg.freeze = False
    model = get_model(cfg, 'work_0605')
    model.load_state_dict_from_path(os.path.join(ckpt_path, 'model.pt'))
    model.eval()
    out = build_trt_engine(model, batch_size=512, cache_dir=cache_dir,
                           precision='fp16')
    del model
    torch.cuda.empty_cache()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/data1/dataset_260918/test_34t')
    parser.add_argument('--ckpt_path',
                        default='/smb_share/zkj_data/dataset/dataset_260918/'
                                'train_output/subcenter_260922_s4_full_09-29_2/'
                                'checkpoints_every_epoch/epoch:14')
    parser.add_argument('--engine_cache_dir',
                        default='/dev/shm/trt_engine_cache_subcenter_s4')
    parser.add_argument('--pairs', default='/data2/zkj-data/errset_candidate_34t/'
                                           'pairs.parquet')
    parser.add_argument('--out_dir', default='/data2/zkj-data/errset_candidate_34t')
    parser.add_argument('--tag', default='sub',
                        help='输出名后缀: pairs_cmp_<tag>.parquet / sheets_cmp_<tag>/ '
                             '/ score_<tag> 列名')
    parser.add_argument('--right_label', default='subcenter_s4',
                        help='对比图右栏模型名 (表头显示)')
    args = parser.parse_args()

    torch.cuda.set_device(0)

    # ---- 1) engine (单卡, 优先缓存) ----
    t0 = time.time()
    engine_path = ensure_engine(args.ckpt_path, args.engine_cache_dir)
    print(f"[1/4] engine: {time.time()-t0:.1f}s -> {engine_path}", flush=True)

    # ---- 2) 定点取图 + 提特征 (只读 pairs 涉及的行) ----
    t0 = time.time()
    df = pd.read_parquet(args.pairs)
    need = np.unique(np.concatenate([df['i'].values, df['j'].values]))
    print(f"      涉及图片 {len(need)} 张 (998 对去重)", flush=True)
    transform = get_transform()
    mx = MXFaceDataset(root_dir=args.dataset, local_rank=0)
    xs = []
    for k, row_idx in enumerate(need):
        img, _ = mx.read_sample(int(row_idx))
        xs.append(transform(img.convert('RGB')))
        if (k + 1) % 500 == 0:
            print(f"        解码 {k+1}/{len(need)}", flush=True)
    mx.dispose()
    x = torch.stack(xs)                     # (n,3,112,112) fp32 CPU
    infer = TRTInfer(engine_path, batch_size=512)
    feats = []
    with torch.no_grad():
        for s in range(0, len(x), 256):
            xb = x[s:s + 256].cuda(non_blocking=True)
            comb = torch.cat([xb, torch.flip(xb, dims=[3])], dim=0)
            out = infer(comb)
            feats.append((out[:len(xb)] + out[len(xb):]).cpu())
    emb_sel = sklearn.preprocessing.normalize(torch.cat(feats).numpy())
    pos = {int(r): k for k, r in enumerate(need)}
    print(f"[2/4] 定点提特征: {time.time()-t0:.1f}s ({len(need)} 张 / 1 GPU)",
          flush=True)

    # ---- 3) 同对算分 ----
    t0 = time.time()
    ii = np.asarray([pos[int(v)] for v in df['i'].values])
    jj = np.asarray([pos[int(v)] for v in df['j'].values])
    score_col = f'score_{args.tag}'
    df[score_col] = np.einsum('ij,ij->i', emb_sel[ii], emb_sel[jj])
    df.to_parquet(os.path.join(args.out_dir, f'pairs_cmp_{args.tag}.parquet'),
                  index=False)
    diff = df['score'] - df[score_col]
    print(f"[3/4] 同对算分: {time.time()-t0:.1f}s | cand-{args.tag} 均值 "
          f"{diff.mean():+.4f} / 中位 {diff.median():+.4f} / "
          f"cand更高 {(diff>0).sum()}/{len(df)}", flush=True)

    # ---- 4) 对比图: 左=candidate 右=subcenter ----
    from PIL import Image, ImageDraw, ImageFont
    t0 = time.time()
    sdir = os.path.join(args.out_dir, f'sheets_cmp_{args.tag}')
    os.makedirs(sdir, exist_ok=True)
    for f in os.listdir(sdir):
        if f.endswith('.jpg'):
            os.remove(os.path.join(sdir, f))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    mx = MXFaceDataset(root_dir=args.dataset, local_rank=0)
    img0, _ = mx.read_sample(0)
    w0, h0 = img0.size
    B, PAD, GAP_IMG, CAP, GAP = 3, 4, 10, 26, 18
    cell_w = B + PAD + w0 + GAP_IMG + w0 + PAD + B
    cell_h = B + PAD + h0 + PAD + B + CAP
    cols, rows, per_sheet = 4, 5, 20
    n_sheets = 0
    for wname, sub in df.groupby('window', sort=False):
        sub = sub.reset_index(drop=True)
        thr_txt = ''
        if len(sub) and not np.isnan(sub['thr'].iloc[0]):
            thr_txt = f" thr(cand)={sub['thr'].iloc[0]:.3f}"
        for s0 in range(0, len(sub), per_sheet):
            chunk = sub.iloc[s0:s0 + per_sheet]
            W = cols * cell_w + (cols + 1) * GAP
            H = rows * cell_h + (rows + 1) * GAP + 34
            canvas = Image.new('RGB', (W, H), (16, 16, 16))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 8), f"L=candidate  R={args.right_label} | {wname}{thr_txt}",
                      fill=(255, 210, 80), font=font)
            for k, (_, r) in enumerate(chunk.iterrows()):
                cx, cy = k % cols, k // cols
                x0 = GAP + cx * (cell_w + GAP)
                y0 = 34 + GAP + cy * (cell_h + GAP)
                box_h = B + PAD + h0 + PAD + B
                draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + box_h - 1],
                               outline=(90, 160, 255), width=B)
                try:
                    pa, _ = mx.read_sample(int(r['i']))
                    pb, _ = mx.read_sample(int(r['j']))
                    canvas.paste(pa.convert('RGB'), (x0 + B + PAD, y0 + B + PAD))
                    canvas.paste(pb.convert('RGB'),
                                 (x0 + B + PAD + w0 + GAP_IMG, y0 + B + PAD))
                except Exception:
                    draw.text((x0 + B + PAD, y0 + B + PAD), "read fail",
                              fill=(255, 0, 0), font=font)
                tL = f"{r['score']:.4f}"
                tR = f"{r[score_col]:.4f}"
                twL = draw.textlength(tL, font=font)
                twR = draw.textlength(tR, font=font)
                half = B + PAD + w0 + GAP_IMG // 2
                draw.text((x0 + (half - twL) / 2, y0 + box_h + 4), tL,
                          fill=(255, 205, 90), font=font)
                draw.text((x0 + half + (cell_w - half - B - twR) / 2,
                           y0 + box_h + 4), tR,
                          fill=(120, 200, 255), font=font)
            canvas.save(os.path.join(sdir, f"{wname}_{s0 // per_sheet + 1:02d}.jpg"),
                        quality=92)
            n_sheets += 1
    mx.dispose()
    print(f"[4/4] 对比图 {n_sheets} 张: {time.time()-t0:.1f}s -> {sdir}", flush=True)
    print("同图对比完成!", flush=True)
