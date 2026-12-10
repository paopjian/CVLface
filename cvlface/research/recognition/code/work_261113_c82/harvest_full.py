"""
harvest_full.py - 全量 FA 捞对 (独立版, 不碰共享 /tmp/trt_eval3_cache)

与 fa_harvest.py 等价: 复用 eval_all_trt_single 提取链路 + v7 neg_threshold
捞对模式, 但 engine 从私有缓存目录取 (find_cached_engine), 提取分片目录独立命名。
产出: <out_dir>/fa_pairs.parquet (i,j,score,paths,labels 按分降序)
      <out_dir>/fa_counts.csv (各档 hist vs 实捞交叉计数)
      <out_dir>/summary.json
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
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import sklearn.preprocessing

from eval_all_trt_single import (
    worker_extract, gather_and_deduplicate, SHM_DIR,
)
from errset_harvest import find_cached_engine
from evaluations.cluster_utils import get_sim_matrix_large_scale_v7

HIST_BINS = 2000


def load_paths(dataset_path):
    info = pd.read_csv(os.path.join(dataset_path, 'train.tsv'), sep='\t', header=None)
    info.columns = ['_idx', 'path', 'label']
    return info['path'].tolist()


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/data1/dataset_260918/test_34t')
    parser.add_argument('--ckpt_path',
                        default='/data2/zkj-data/model_staging/test_model_1109')
    parser.add_argument('--engine_cache_dir',
                        default='/dev/shm/trt_engine_cache_test_model')
    parser.add_argument('--neg_threshold', type=float, required=True)
    parser.add_argument('--levels', required=True,
                        help='"far:thr,..." 分层计数')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--num_gpu', type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    eval_name = os.path.basename(os.path.normpath(args.out_dir))
    shm_path = os.path.join(SHM_DIR, eval_name)

    # ---- 1) engine (私有缓存, 免共享 /tmp 撞车) ----
    torch.cuda.set_device(0)
    t0 = time.time()
    engine_path = find_cached_engine(args.engine_cache_dir, args.ckpt_path)
    assert engine_path, f'缓存 engine 未命中: {args.engine_cache_dir}'
    print(f"[1/4] engine: {time.time()-t0:.1f}s -> {engine_path}", flush=True)

    # ---- 2) 特征提取 (私有 shm 目录) ----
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
    del fn, ff
    print(f"      样本数: {n:,}", flush=True)

    # ---- 3) v7 捞对 ----
    t0 = time.time()
    pos_hist, neg_hist, neg_pairs, _ = get_sim_matrix_large_scale_v7(
        query_feats_list=embeddings,
        query_ids=query_ids,
        num_gpus=args.num_gpu,
        block_size=16384,
        hist_bins=HIST_BINS,
        hist_range=(-1.0, 1.0),
        neg_threshold=args.neg_threshold,
    )
    total_neg = int(neg_hist.sum())
    total_pos = int(pos_hist.sum())
    print(f"[3/4] sim+捞对: {time.time()-t0:.1f}s, "
          f"FA(>= {args.neg_threshold}) = {len(neg_pairs):,} "
          f"(neg 总数 {total_neg:,} / pos 总数 {total_pos:,})", flush=True)

    # ---- 4) 分层计数 + 明细 ----
    t0 = time.time()
    rows = []
    for kv in args.levels.split(','):
        far_s, thr_s = kv.split(':')
        far, thr = float(far_s), float(thr_s)
        b = int(np.floor((thr + 1.0) / 2.0 * HIST_BINS))
        cnt_hist = int(neg_hist[b:].sum())
        cnt_pairs = int((neg_pairs[:, 2] >= thr).sum()) if len(neg_pairs) else 0
        rows.append({'far': far, 'threshold': thr,
                     'fa_count_hist': cnt_hist, 'fa_count_pairs': cnt_pairs,
                     'expected_fpir_x_negtotal': far * total_neg})
        print(f"      FPIR {far:g} thr {thr:.3f}: hist {cnt_hist:,} / "
              f"实捞 {cnt_pairs:,} (期望 {far*total_neg:,.0f})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'fa_counts.csv'),
                              index=False)

    dfp = pd.DataFrame(neg_pairs, columns=['i', 'j', 'score'])
    dfp = dfp.sort_values('score', ascending=False).reset_index(drop=True)
    dfp['i'] = dfp['i'].astype(np.int64)
    dfp['j'] = dfp['j'].astype(np.int64)
    paths = np.asarray(load_paths(args.dataset))
    assert len(paths) == n
    dfp['path_i'] = paths[dfp['i'].values]
    dfp['path_j'] = paths[dfp['j'].values]
    dfp['label_i'] = query_ids[dfp['i'].values]
    dfp['label_j'] = query_ids[dfp['j'].values]
    dfp.to_parquet(os.path.join(args.out_dir, 'fa_pairs.parquet'), index=False)

    both = pd.concat([dfp['i'], dfp['j']])
    vc = both.value_counts()
    summary = {
        'ckpt_path': args.ckpt_path, 'dataset': args.dataset,
        'neg_threshold': args.neg_threshold, 'n_samples': int(n),
        'total_neg_pairs': total_neg, 'total_pos_pairs': total_pos,
        'fa_pairs_harvested': int(len(dfp)),
        'n_unique_images': int(len(vc)),
        'levels': rows,
        'top_offender_images': [
            {'index': int(k), 'n_fa_pairs': int(v), 'path': str(paths[int(k)]),
             'label': int(query_ids[int(k)])} for k, v in vc.head(20).items()],
    }
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    shutil.rmtree(shm_path, ignore_errors=True)
    print(f"[4/4] 明细+汇总: {time.time()-t0:.1f}s -> {args.out_dir}", flush=True)
    print("全量捞对完成!", flush=True)
