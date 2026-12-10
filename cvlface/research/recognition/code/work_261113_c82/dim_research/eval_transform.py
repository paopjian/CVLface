"""降维调研 · 特征级变换评估: 载入已落盘的 5 基准特征 (base512 提取), 施加变换后复算指标。

支持变换:
  none            恒等 (校验与 extract_and_eval 一致)
  pca384/pca256   PCA 投影 (transforms/pca*.npz): z' = normalize((z-mean)@W)
  proj384/proj256 可训练线性投影 (transforms/proj*.npz): z' = normalize(z@W)

用法:
  python dim_research/eval_transform.py --transform pca384 --tag pca384 [--num_gpu 8]
"""
import os, sys, json, argparse
import numpy as np

import common as C


def apply_transform(emb, transform):
    if transform == 'none':
        return emb
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'transforms', f'{transform}.npz')
    d = np.load(path)
    if transform.startswith('pca'):
        return _normalize((emb - d['mean']) @ d['W'])
    if transform.startswith('proj'):
        return _normalize(emb @ d['W'])
    raise ValueError(transform)


def _normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--transform', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--num_gpu', type=int, default=8)
    ap.add_argument('--benchmarks', default='')
    args = ap.parse_args()

    benches = {k: v for k, v in C.BENCHES.items()
               if not args.benchmarks or k in args.benchmarks.split(',')}
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    results = {}

    for name, (rel, eval_type) in benches.items():
        npz_path = os.path.join(C.FEATS_DIR, f'{name}.npz')
        if not os.path.exists(npz_path):
            print(f"[{args.tag}] 缺特征文件 {npz_path}, 跳过 {name}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        # 特征为未归一化 fused 落盘, 载入即归一化 (与拟合/主流程同口径)
        raw = d['embeddings'].astype(np.float32)
        nrm = np.clip(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12, None)
        emb = apply_transform((raw / nrm).astype(np.float32), args.transform)
        aux = {'paths': list(d['paths']) if 'paths' in d else None,
               'index': d['index'] if 'index' in d else None,
               'labels': d['labels'] if 'labels' in d else None}
        print(f"[{args.tag}] {name}: {emb.shape} -> 计算指标...", flush=True)
        metrics = C.compute_bench_metric(name, eval_type, emb, aux, num_gpus=args.num_gpu)
        results[name] = metrics
        print(f"  {C.result_row(name, eval_type, metrics)}")

    out = os.path.join(C.RESULTS_DIR, f'{args.tag}.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=float)
    print(f"\n==== [{args.tag}] 汇总 -> {out} ====")


if __name__ == '__main__':
    main()
