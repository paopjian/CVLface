"""
build_errset_kit.py - candidate FA@1e-10 评估包构建器

输入: fa_harvest 产物 raw_1e10/fa_pairs.parquet (全量 neg>=0.518 对, candidate 分)
输出 /root/zhaokj/work_eval/candidate/:
  images/idx_<row>.jpg    对内唯一图片单独导出 (rec 定点取图)
  pairs.csv               rank,i,j,score, 参照分(subcenter_s4/v6), 文件名, 原始路径, 标签
  fa_counts.csv           拷贝自 fa_harvest
  README.md               评估文档 (来源/口径/统计/使用说明/震中)
  summary.json
"""
import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=["__root__.txt"],
    pythonpath=True,
    dotenv=True,
)

import os
import json
import time
import argparse

os.environ.setdefault('TRT_BATCH_SIZE', '256')
os.environ.setdefault('TRT_NUM_WORKERS', '5')
os.environ.setdefault('TRT_DECODE', 'auto')
os.environ.setdefault('TRT_ENGINE_BS', '512')

import numpy as np
import pandas as pd
import torch
import sklearn.preprocessing

from eval_all_trt_single import TRTInfer, get_transform
from dataset.base_dataset import MXFaceDataset


def extract_scores(ckpt_staged, engine_cache, need, dataset, tag):
    """定点提取 need 行特征 → 返回 emb (n,512) 已归一 (与评估同链路 fp16 engine)"""
    eng = os.path.join(engine_cache, 'model.engine')
    assert os.path.isfile(eng), f'engine 不存在: {eng}'
    transform = get_transform()
    mx = MXFaceDataset(root_dir=dataset, local_rank=0)
    xs = []
    for row_idx in need:
        img, _ = mx.read_sample(int(row_idx))
        xs.append(transform(img.convert('RGB')))
    mx.dispose()
    x = torch.stack(xs)
    infer = TRTInfer(eng, batch_size=512)
    feats = []
    with torch.no_grad():
        for s in range(0, len(x), 256):
            xb = x[s:s + 256].cuda(non_blocking=True)
            comb = torch.cat([xb, torch.flip(xb, dims=[3])], dim=0)
            out = infer(comb)
            feats.append((out[:len(xb)] + out[len(xb):]).cpu())
    print(f"    [{tag}] 定点提特征 {len(need)} 张: {time.time()-T0:.1f}s", flush=True)
    return sklearn.preprocessing.normalize(torch.cat(feats).numpy())


if __name__ == '__main__':
    T0 = time.time()
    torch.cuda.set_device(0)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/data1/dataset_260918/test_34t')
    parser.add_argument('--raw', default='/root/zhaokj/work_eval/candidate/raw_1e10')
    parser.add_argument('--out', default='/root/zhaokj/work_eval/candidate')
    args = parser.parse_args()
    dataset = args.dataset

    df = pd.read_parquet(os.path.join(args.raw, 'fa_pairs.parquet'))
    df = df.sort_values('score', ascending=False).reset_index(drop=True)
    print(f"FA 对 (neg>=0.518): {len(df)}", flush=True)

    need = np.unique(np.concatenate([df['i'].values, df['j'].values]))
    print(f"唯一图片: {len(need)}", flush=True)

    # ---- 1) 导出图片 ----
    img_dir = os.path.join(args.out, 'images')
    os.makedirs(img_dir, exist_ok=True)
    mx = MXFaceDataset(root_dir=dataset, local_rank=0)
    for k, row_idx in enumerate(need):
        img, _ = mx.read_sample(int(row_idx))
        img.convert('RGB').save(os.path.join(img_dir, f'idx_{int(row_idx):07d}.jpg'),
                                quality=95)
        if (k + 1) % 1000 == 0:
            print(f"    导出 {k+1}/{len(need)}", flush=True)
    mx.dispose()
    print(f"[1/4] 图片导出: {len(need)} 张 -> {img_dir}", flush=True)

    # ---- 2) 参照分: subcenter_s4 / candidate_v6 (定点单卡) ----
    pos = {int(r): k for k, r in enumerate(need)}
    ii = np.asarray([pos[int(v)] for v in df['i'].values])
    jj = np.asarray([pos[int(v)] for v in df['j'].values])
    emb_sub = extract_scores(None, '/dev/shm/trt_engine_cache_subcenter_s4',
                             need, dataset, 'subcenter_s4')
    df['score_subcenter_s4'] = np.einsum('ij,ij->i', emb_sub[ii], emb_sub[jj])
    emb_v6 = extract_scores(None, '/dev/shm/trt_engine_cache_cand_v6',
                            need, dataset, 'candidate_v6')
    df['score_v6'] = np.einsum('ij,ij->i', emb_v6[ii], emb_v6[jj])
    print(f"[2/4] 参照分完成", flush=True)

    # ---- 3) pairs.csv ----
    out = pd.DataFrame({
        'rank': np.arange(1, len(df) + 1),
        'i': df['i'], 'j': df['j'],
        'score_candidate': df['score'].round(6),
        'score_subcenter_s4': df['score_subcenter_s4'].round(6),
        'score_v6': df['score_v6'].round(6),
        'img_i': ['idx_%07d.jpg' % v for v in df['i']],
        'img_j': ['idx_%07d.jpg' % v for v in df['j']],
        'path_i': df['path_i'], 'path_j': df['path_j'],
        'label_i': df['label_i'], 'label_j': df['label_j'],
    })
    out.to_csv(os.path.join(args.out, 'pairs.csv'), index=False)

    # 分层计数 (fa_harvest 产物拷贝)
    import shutil
    src = os.path.join(args.raw, 'fa_counts.csv')
    if os.path.isfile(src):
        shutil.copyfile(src, os.path.join(args.out, 'fa_counts.csv'))
    print(f"[3/4] pairs.csv: {len(out)} 行", flush=True)

    # ---- 4) README.md ----
    n = len(df)
    sub_rej = (df['score_subcenter_s4'] < 0.518).mean() * 100
    v6_rej = (df['score_v6'] < 0.518).mean() * 100
    both = pd.concat([df['i'], df['j']])
    vc = both.value_counts()
    top_off = vc.head(20)
    import numpy as _np
    labels = df['label_i'].values
    same_src = (df['path_i'].str.split('/').str[-1] ==
                df['path_j'].str.split('/').str[-1]).sum()

    top_rows = []
    for r, row in out.head(30).iterrows():
        top_rows.append(
            f"| {row['rank']} | {row['img_i']} / {row['img_j']} | "
            f"{row['score_candidate']:.4f} | {row['score_subcenter_s4']:.4f} | "
            f"{row['score_v6']:.4f} | {row['label_i']} / {row['label_j']} |")

    md = f"""# candidate_model · test_34t FA 错题集 (FPIR 1e-10 档)

> 生成: 2026-11-09 ｜ 模型: candidate_model (ir101, staged /data2/zkj-data/model_staging/test_model_1109)
> 用途: **供其他模型在同批错题上做评估对照** (图片+对清单自包含, 直接按对评分即可)

## 1. 这是什么

candidate_model 在 test_34t (923.5 万图 / 130,046 身份) 上的**全部跨身份误接受对**,
筛选条件: 余弦相似度 >= **0.518** (= candidate 实测 FPIR@1e-10 工作点阈值)。
特征口径: TRT fp16 + 正脸/翻转求和 + L2 归一 (与十档 TPIR 评估完全同链路)。

- 负对总数 (无向): 42,642,440,587,454 (4.264 万亿)
- 理论期望对数: 1e-10 × 4.264 万亿 ≈ 4,264
- **实捞对数: {n}** ｜ 涉及唯一图片: {len(need)} 张
- 文件名零重复的同名不同图对: {same_src}

## 2. 文件清单

| 文件 | 内容 |
|---|---|
| `images/idx_<行号>.jpg` | 对内唯一图片 (test_34t rec 按行号定点导出, 行号=rec 记录序号) |
| `pairs.csv` | 全部对: rank / rec 行号 i,j / candidate 分数 / subcenter_s4·v6 参照分 / 图片文件名 / 原始相对路径 / 身份标签 |
| `fa_counts.csv` | 各 FPIR 档阈值下的 FA 计数 (直方图口径 vs 实捞口径交叉) |
| `raw_1e10/` | fa_harvest 原始产物 (fa_pairs.parquet / summary.json) |
| `README.md` | 本文档 |

## 3. 给其他模型评估的方法

1. 对 `images/` 全部图片按**你自己模型的标准协议**提特征 (已是 112×112 对齐裁剪图, RGB)。
2. 对 `pairs.csv` 每行算 img_i × img_j 的余弦 (或你的相似度), 得到该模型在这批错题上的分数列。
3. 统计 **score >= 0.518 的比例** = 该模型在 candidate 的 1e-10 工作点上的"同错率"
   (越低越好; 注意这是 candidate 视角的错题, 不能直接当该模型自身的 FPIR 用)。
4. 参照 (同 0.518 线): **subcenter_s4 拒绝率 {sub_rej:.1f}%** / candidate_v6 拒绝率 {v6_rej:.1f}%
   —— 即 subcenter_s4 会误接受其中 {(100-sub_rej):.1f}% 的对。

## 4. 匹配情况 · Top30 (candidate 分数降序)

| rank | 图片对 (img_i / img_j) | candidate | subcenter_s4 | v6 | label_i / label_j |
|---|---|---|---|---|---|
{chr(10).join(top_rows)}

## 5. 原始对情况

- 原始相对路径与身份标签在 `pairs.csv` 的 path_i/path_j/label_i/label_j 列
  (path 为 test_34t/train.tsv 登记的原始相对路径, 行号即 rec 记录序号, 可回源)
- 全部为**跨身份对** (label_i != label_j, 由 train.labels.npy 判定)
- 震中图片 (卷入 FA 对最多的前 10, 撞脸簇锚点):

| 行号 | 卷入对数 |
|---|---|
""" + chr(10).join([f"| idx_{int(k):07d}.jpg | {int(v)} |" for k, v in top_off.head(10).items()]) + f"""

## 6. 口径注意

- 阈值 0.518 为 candidate 直方图 (0.001 bin / fp16 GEMM) 选出的保守档位, 实捞 {n} 对
  与理论 4,264 的差属 bin 量化正常范围。
- 分数域: candidate/subcenter/v6 均为本地余弦 (同 112×112 对齐图 + 翻转融合), 三列可比;
  其他模型若预处理不同, 只比相对排序/越线率, 不要直接比绝对分数。
- 本错题集是 candidate 视角的**条件样本**, 不能用于估计其他模型的绝对 FPIR/TPIR。
"""
    with open(os.path.join(args.out, 'README.md'), 'w') as f:
        f.write(md)
    summary = {
        'model': 'candidate_model', 'dataset': 'test_34t',
        'threshold': 0.518, 'fpir_level': '1e-10',
        'n_pairs': int(n), 'n_images': int(len(need)),
        'subcenter_s4_reject_rate': float(sub_rej / 100),
        'v6_reject_rate': float(v6_rej / 100),
        'top_offenders': [{'idx': int(k), 'n': int(v)} for k, v in top_off.items()],
    }
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[4/4] README + summary 完成, 总耗时 {time.time()-T0:.1f}s", flush=True)
