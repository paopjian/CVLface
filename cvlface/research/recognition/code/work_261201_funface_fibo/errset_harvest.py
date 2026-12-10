"""
errset_harvest.py - 多层错题集采集器 (单遍全矩阵, 多线程 fp16 GEMM)

链路与 fa_harvest.py / eval_all_trt_single 同源 (engine + nvjpeg 提取 + flip-sum
归一化, 分数与评估阈值同刻度)。分块 GEMM 与 v7 一致 (fp16), 每块一次宽掩码
(sim >= min_thr-band) 取回少量候选行, CPU 端按层分桶归并, 不改 CUDA 内核。

窗口 (levels = "fpiR:阈值" 列表, 如 candidate_model 1e-6~1e-12 七档实测阈值):
  above_<fpir>  每层: 负对中分数最小的 >= 该层阈值 50 对 (决策线正上方)
  below_<fpir>  每层: 全体对中分数最大的  < 该层阈值 50 对 (正负混合, 决策线正下方)
  topneg100     全库最高分跨身份对 (撞脸震中)
  toppos100     全库最高分同身份对
  lowpos100     全库最低分同身份对 (最难真人 / FR 深尾)

产出 out_dir: pairs.parquet / sheets/*.jpg (每 20 对一张) / summary.json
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
import json
import shutil

os.environ.setdefault('TRT_BATCH_SIZE', '256')
os.environ.setdefault('TRT_NUM_WORKERS', '5')
os.environ.setdefault('TRT_DECODE', 'auto')
os.environ.setdefault('TRT_ENGINE_BS', '512')

import argparse
import sys
import threading
import queue as pyq
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import sklearn.preprocessing

from models import get_model
from general_utils.config_utils import load_config
from eval_all_trt_single import (
    worker_extract,
    gather_and_deduplicate,
    build_trt_engine,
    SHM_DIR,
)

BLOCK = 16384


def find_cached_engine(cache_dir, ckpt_path, engine_bs=512, precision='fp16'):
    if not os.path.isdir(cache_dir):
        return None
    import tensorrt as trt
    for name in sorted(os.listdir(cache_dir)):
        if not name.endswith('.json'):
            continue
        try:
            with open(os.path.join(cache_dir, name)) as f:
                meta = json.load(f)
            if os.path.realpath(meta.get('ckpt', '')) != os.path.realpath(ckpt_path):
                continue
            if meta.get('engine_bs') != engine_bs or meta.get('precision') != precision:
                continue
            eng_path = os.path.join(cache_dir, name[:-5] + '.engine')
            with open(eng_path, 'rb') as f:
                eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)) \
                    .deserialize_cuda_engine(memoryview(f.read()))
            if eng is not None:
                print(f"[engine缓存] 命中 {eng_path}", flush=True)
                return eng_path
        except Exception:
            continue
    return None


def harvest_pass(feats_f16, codes_i32, N, num_gpu, levels, band,
                 high_neg, high_pos, low_pos):
    """levels: [(fpir_str, thr)] 按 thr 升序。返回 {window_name: ndarray[i,j,score]}"""
    lv_names = [f'{tag}' for tag, _ in levels]
    thrs = np.asarray([t for _, t in levels], dtype=np.float64)
    thr_min = float(thrs[0])
    lo_any = thr_min - band
    win_names = ([f'above_{t}' for t in lv_names] + [f'below_{t}' for t in lv_names]
                 + ['topneg', 'toppos', 'lowpos'])
    nb = (N + BLOCK - 1) // BLOCK
    qs = [pyq.Queue() for _ in range(num_gpu)]
    tiles = [(bi, bj) for bi in range(nb) for bj in range(bi, nb)]
    for t in tiles:
        qs[t[1] % num_gpu].put(t)
    for q in qs:
        q.put(None)
    results = {w: [] for w in win_names}
    locks = {w: threading.Lock() for w in win_names}
    # 每窗口裁剪参数: (keep, largest)  above*=最小 50 / below*=最大 50 / top*最大 / lowpos 最小
    spec = {}
    for t in lv_names:
        spec[f'above_{t}'] = (512, False)
        spec[f'below_{t}'] = (512, True)
    spec['topneg'] = (2048, True)
    spec['toppos'] = (2048, True)
    spec['lowpos'] = (2048, False)

    def _prune(arr_list, keep, largest):
        arr_list = [a for a in arr_list if len(a)]
        if not arr_list:
            return []
        a = np.concatenate(arr_list, axis=0)
        if len(a) <= keep:
            return [a]
        idx = np.argpartition(-a[:, 2] if largest else a[:, 2], keep - 1)[:keep]
        return [a[idx]]

    def _worker(g, q):
        with torch.cuda.device(g):
            dev = torch.device(f'cuda:{g}')
            shard = {}
            for bj in range(g, nb, num_gpu):
                c0, c1 = bj * BLOCK, min((bj + 1) * BLOCK, N)
                shard[bj] = (feats_f16[c0:c1].to(dev), codes_i32[c0:c1].to(dev))
            torch.cuda.current_stream().synchronize()
            local = {w: [] for w in win_names}
            steps = 0
            while True:
                it = q.get()
                if it is None:
                    break
                bi, bj = it
                r0, r1 = bi * BLOCK, min((bi + 1) * BLOCK, N)
                c0, c1 = bj * BLOCK, min((bj + 1) * BLOCK, N)
                diag = bi == bj
                if diag:
                    blk1, cd1 = shard[bi]
                    blk2, cd2 = blk1, cd1
                else:
                    if bi % num_gpu == g:
                        blk1, cd1 = shard[bi]
                    else:
                        blk1 = feats_f16[r0:r1].to(dev)
                        cd1 = codes_i32[r0:r1].to(dev)
                    blk2, cd2 = shard[bj]
                sim = torch.matmul(blk1, blk2.T)      # fp16 GEMM (与 v7/阈值同刻度)
                R, C = sim.shape
                same = cd1[:, None] == cd2[None, :]
                if diag:
                    valid = torch.triu(torch.ones(R, C, dtype=torch.bool, device=dev),
                                       diagonal=1)
                else:
                    valid = torch.ones(R, C, dtype=torch.bool, device=dev)
                gi = r0 + torch.arange(R, device=dev)[:, None]
                gj = c0 + torch.arange(C, device=dev)[None, :]

                # 正负分流取候选 (rec 按身份连续排块, 同身份对角块整块高分,
                # 正对绝不能走宽掩码否则单块可回 2.68 亿行):
                #   负对: sim >= lo_any 宽掩码 (全局仅 ~4264 万, 每块均值 ~270 行)
                #   正对: 7 个 [t-band, t) 窄带 OR 上 >= high_pos 高带
                m_neg = (sim >= lo_any) & (~same) & valid
                m_pos = (sim >= high_pos)
                for t in thrs:
                    m_pos |= ((sim >= t - band) & (sim < t))
                m_pos &= same & valid
                h_neg = h_pos = None

                def _grab3(mask):
                    if mask.sum().item() == 0:
                        return None
                    ii = gi.expand(R, C)[mask].cpu().numpy().astype(np.int64)
                    jj = gj.expand(R, C)[mask].cpu().numpy().astype(np.int64)
                    ss = sim[mask].float().cpu().numpy().astype(np.float32)
                    return np.column_stack([ii, jj, ss])

                h_neg = _grab3(m_neg)
                h_pos = _grab3(m_pos)
                m_low = (sim <= low_pos) & same & valid
                h_low = _grab3(m_low)
                if h_low is not None:
                    local['lowpos'].append(h_low)
                del sim, same, valid, m_neg, m_pos, m_low

                for h, is_neg in ((h_neg, True), (h_pos, False)):
                    if h is None or not len(h):
                        continue
                    for k, t in enumerate(thrs):
                        if is_neg:
                            sel = h[h[:, 2] >= t]
                            if len(sel):
                                local[f'above_{lv_names[k]}'].append(
                                    sel.astype(np.float64))
                        lo_b, hi_b = t - band, t
                        sel = h[(h[:, 2] >= lo_b) & (h[:, 2] < hi_b)]
                        if len(sel):
                            local[f'below_{lv_names[k]}'].append(
                                sel.astype(np.float64))
                    if is_neg:
                        sel = h[h[:, 2] >= high_neg]
                        if len(sel):
                            local['topneg'].append(sel.astype(np.float64))
                    else:
                        sel = h[h[:, 2] >= high_pos]
                        if len(sel):
                            local['toppos'].append(sel.astype(np.float64))
                steps += 1
                if steps % 100 == 0:
                    for w, (keep, largest) in spec.items():
                        if local[w]:
                            local[w] = _prune(local[w], keep, largest)
            for w in win_names:
                if local[w]:
                    a = np.concatenate(local[w], axis=0)
                    with locks[w]:
                        results[w].append(a)

    threads = [threading.Thread(target=_worker, args=(g, qs[g])) for g in range(num_gpu)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"  全矩阵多窗口: {time.time()-t0:.1f}s ({len(tiles)} tiles / {num_gpu} GPU)",
          flush=True)

    out = {}
    final = {}
    for t in lv_names:
        final[f'above_{t}'] = (50, False, thrs[list(lv_names).index(t)])
        final[f'below_{t}'] = (50, True, thrs[list(lv_names).index(t)])
    final['topneg'] = (100, True, None)
    final['toppos'] = (100, True, None)
    final['lowpos'] = (100, False, None)
    for w, (keep, largest, thr) in final.items():
        if not results[w]:
            out[w] = np.zeros((0, 3))
            continue
        a = np.concatenate(results[w], axis=0)
        a = a[np.lexsort((a[:, 1], a[:, 0]))]
        uniq = np.ones(len(a), dtype=bool)
        uniq[1:] = (a[1:, 0] != a[:-1, 0]) | (a[1:, 1] != a[:-1, 1])
        a = a[uniq]
        if w.startswith('above_'):
            a = a[a[:, 2] >= thr - 1e-6]
        elif w.startswith('below_'):
            a = a[a[:, 2] < thr + 1e-6]
        if len(a) > keep:
            idx = np.argpartition(-a[:, 2] if largest else a[:, 2], keep - 1)[:keep]
            a = a[idx]
        a = a[np.argsort(-a[:, 2] if largest else a[:, 2])]
        out[w] = a
        print(f"    {w}: {len(a)} 对", flush=True)
    return out


def load_paths(dataset_path):
    info = pd.read_csv(os.path.join(dataset_path, 'train.tsv'), sep='\t', header=None)
    info.columns = ['_idx', 'path', 'label']
    return info['path'].tolist()


def render_sheets(dataset_path, df, sdir, per_sheet=20):
    """每 per_sheet 对一张: 每对独立边框盒 + 对间大间隔, 每对只标相似度"""
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(sdir, exist_ok=True)
    for f in os.listdir(sdir):          # 清掉旧图, 免得新旧混看
        if f.endswith('.jpg'):
            os.remove(os.path.join(sdir, f))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    from dataset.base_dataset import MXFaceDataset
    mx = MXFaceDataset(root_dir=dataset_path, local_rank=0)
    img0, _ = mx.read_sample(0)
    w0, h0 = img0.size
    B = 3          # 对盒边框宽
    PAD = 4        # 盒内边距
    GAP_IMG = 10   # 两图间距
    CAP = 26       # 相似度行高
    GAP = 18       # 对与对之间间隔
    cell_w = B + PAD + w0 + GAP_IMG + w0 + PAD + B
    cell_h = B + PAD + h0 + PAD + B + CAP
    cols, rows = 4, 5
    n_sheets = 0
    for wname, sub in df.groupby('window', sort=False):
        sub = sub.reset_index(drop=True)
        thr_txt = ''
        if len(sub) and not np.isnan(sub['thr'].iloc[0]):
            thr_txt = f" thr={sub['thr'].iloc[0]:.3f}"
        for s0 in range(0, len(sub), per_sheet):
            chunk = sub.iloc[s0:s0 + per_sheet]
            W = cols * cell_w + (cols + 1) * GAP
            H = rows * cell_h + (rows + 1) * GAP + 34
            canvas = Image.new('RGB', (W, H), (16, 16, 16))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 8), f"candidate_model @test_34t | {wname}{thr_txt}",
                      fill=(255, 210, 80), font=font)
            for k, (_, r) in enumerate(chunk.iterrows()):
                cx, cy = k % cols, k // cols
                x0 = GAP + cx * (cell_w + GAP)
                y0 = 34 + GAP + cy * (cell_h + GAP)
                # 对盒: 边框把两张图圈成一体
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
                # 只标相似度, 居中于盒下
                txt = f"{r['score']:.4f}"
                tw = draw.textlength(txt, font=font)
                draw.text((x0 + (cell_w - tw) / 2, y0 + box_h + 4), txt,
                          fill=(255, 255, 255), font=font)
            canvas.save(os.path.join(sdir, f"{wname}_{s0 // per_sheet + 1:02d}.jpg"),
                        quality=92)
            n_sheets += 1
    mx.dispose()
    return n_sheets


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/data1/dataset_260918/test_34t')
    parser.add_argument('--ckpt_path',
                        default='/data2/zkj-data/model_staging/test_model_1109')
    parser.add_argument('--engine_cache_dir',
                        default='/dev/shm/trt_engine_cache_test_model')
    # candidate_model 实测十档阈值 (2026-11-09 eval3_results/test_model_34t_1109)
    parser.add_argument('--levels',
                        default='1e-06:0.370,1e-07:0.416,1e-08:0.456,'
                                '1e-09:0.491,1e-10:0.518,1e-11:0.539,1e-12:0.558')
    parser.add_argument('--band', type=float, default=0.002)
    parser.add_argument('--high_neg', type=float, default=0.539)
    parser.add_argument('--high_pos', type=float, default=0.985)
    parser.add_argument('--low_pos', type=float, default=0.20)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--num_gpu', type=int, default=7)
    parser.add_argument('--render_only', action='store_true',
                        help='只重出图: 读 out_dir/pairs.parquet 重渲染 sheets/')
    args = parser.parse_args()

    if args.render_only:
        df = pd.read_parquet(os.path.join(args.out_dir, 'pairs.parquet'))
        t0 = time.time()
        n_sheets = render_sheets(args.dataset, df,
                                 os.path.join(args.out_dir, 'sheets'))
        print(f"[render_only] {len(df)} 对 / {n_sheets} 张图: "
              f"{time.time()-t0:.1f}s", flush=True)
        sys.exit(0)

    levels = []
    for kv in args.levels.split(','):
        tag, thr_s = kv.split(':')
        levels.append((tag, float(thr_s)))
    levels.sort(key=lambda x: x[1])
    lv_names = [t for t, _ in levels]
    thr_of = {t: th for t, th in levels}

    os.makedirs(args.out_dir, exist_ok=True)
    eval_name = os.path.basename(os.path.normpath(args.out_dir))

    # ---- 1) engine (优先命中缓存) ----
    torch.cuda.set_device(0)
    engine_path = find_cached_engine(args.engine_cache_dir, args.ckpt_path)
    t0 = time.time()
    if engine_path is None:
        model_config = load_config(os.path.join(args.ckpt_path, 'model.yaml'))
        model_config.start_from = ''
        model_config.freeze = False
        model = get_model(model_config, 'work_0605')
        model.load_state_dict_from_path(os.path.join(args.ckpt_path, 'model.pt'))
        model.eval()
        engine_path = build_trt_engine(model, batch_size=512,
                                       cache_dir='/tmp/trt_eval3_cache',
                                       precision='fp16')
        del model
        torch.cuda.empty_cache()
        assert engine_path, 'TRT engine 构建失败'
    print(f"[1/4] engine: {time.time()-t0:.1f}s -> {engine_path}", flush=True)

    # ---- 2) 特征提取 (与评估同链路) ----
    shm_path = os.path.join(SHM_DIR, eval_name)
    os.makedirs(shm_path, exist_ok=True)
    t0 = time.time()
    procs = []
    for rank in range(args.num_gpu):
        p = mp.Process(target=worker_extract,
                       args=(rank, args.num_gpu, engine_path, args.dataset, shm_path))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    assert not failed, f'GPU {failed} 特征提取失败'
    print(f"[2/4] 特征提取: {time.time()-t0:.1f}s", flush=True)

    fn, ff, labels = gather_and_deduplicate(shm_path, args.num_gpu)
    n = len(labels)
    embeddings = sklearn.preprocessing.normalize((fn + ff).numpy())
    query_ids = labels.numpy().astype(np.int64)
    feats_f16 = torch.from_numpy(embeddings).half().contiguous()
    codes_i32 = torch.from_numpy(
        np.unique(query_ids, return_inverse=True)[1].astype(np.int32)).contiguous()
    del fn, ff, embeddings
    print(f"      样本数: {n:,}", flush=True)

    # ---- 3) 单遍多窗口 ----
    t0 = time.time()
    wins = harvest_pass(feats_f16, codes_i32, n, args.num_gpu,
                        levels, args.band, args.high_neg, args.high_pos,
                        args.low_pos)
    print(f"[3/4] 多窗口: {time.time()-t0:.1f}s", flush=True)

    # ---- 4) 明细 + 拼图 ----
    t0 = time.time()
    paths = np.asarray(load_paths(args.dataset))
    assert len(paths) == n
    order = ([f'above_{t}' for t in lv_names] + [f'below_{t}' for t in lv_names]
             + ['topneg', 'toppos', 'lowpos'])
    frames = []
    for w in order:
        a = wins[w]
        if len(a) == 0:
            continue
        d = pd.DataFrame(a, columns=['i', 'j', 'score'])
        d['i'] = d['i'].astype(np.int64)
        d['j'] = d['j'].astype(np.int64)
        d['window'] = w
        d['thr'] = [thr_of[w.split('_', 1)[1]] if '_' in w else np.nan
                    for _ in range(len(d))]
        d['path_i'] = paths[d['i'].values]
        d['path_j'] = paths[d['j'].values]
        d['label_i'] = query_ids[d['i'].values]
        d['label_j'] = query_ids[d['j'].values]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(os.path.join(args.out_dir, 'pairs.parquet'), index=False)
    n_sheets = render_sheets(args.dataset, df,
                             os.path.join(args.out_dir, 'sheets'))
    summary = {
        'ckpt_path': args.ckpt_path, 'dataset': args.dataset,
        'levels': levels, 'band': args.band, 'n_samples': int(n),
        'windows': {w: int(len(wins[w])) for w in order},
        'n_sheets': int(n_sheets),
        'n_pairs': int(len(df)),
        'note': 'above_L=50 smallest neg>=thr_L per level; below_L=50 largest '
                'all-pairs<thr_L; topneg/toppos/lowpos global; above_1e-12 may '
                'be <50 (only ~43 FA pairs exist globally at that level)',
    }
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    shutil.rmtree(shm_path, ignore_errors=True)
    if os.path.exists('/tmp/trt_eval3_cache'):
        shutil.rmtree('/tmp/trt_eval3_cache')
    print(f"[4/4] 明细 {len(df)} 对 / {n_sheets} 张图: "
          f"{time.time()-t0:.1f}s -> {args.out_dir}", flush=True)
    print("错题集采集完成!", flush=True)
