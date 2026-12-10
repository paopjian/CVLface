"""Phase 3 · 全量拟合: 在某 campaign 专属的全量特征上拟合 PCA384/256 与训练 proj384/256。

proj 训练: 512->d 线性投影 + 全身份 (80万类) 分类头, 余弦 CE (s=64), SGD+cosine;
按 epoch 平均 loss 判收敛 (连续 2 个 epoch 相对改善 <0.2% 提前停), 上限 --proj_epochs。
每个 dim 独立训练; 训练曲线存 <out>/proj<dim>_log.json。

用法 (单卡):
  python dim_research/fit_fullset.py --feats /data2/zkj-data/dim_research/fulltrain_long.npz \
      --out dim_research/transforms_long --dims 384,256 --proj_epochs 12
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm_rows(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def fit_pca(emb, dims, outdir):
    """emb: np.memmap/ndarray (N,512) 未归一化 fused。分块累计协方差 (fp64)。"""
    N = emb.shape[0]
    mean = np.zeros(512, dtype=np.float64)
    CH = 2_000_000
    for i in range(0, N, CH):
        z = norm_rows(emb[i:i+CH].astype(np.float32)).astype(np.float64)
        mean += z.sum(0)
    mean /= N
    cov = np.zeros((512, 512), dtype=np.float64)
    for i in range(0, N, CH):
        z = norm_rows(emb[i:i+CH].astype(np.float32)).astype(np.float64)
        z -= mean
        cov += z.T @ z
    cov /= (N - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    os.makedirs(outdir, exist_ok=True)
    tot = evals.sum()
    for d in dims:
        np.savez(os.path.join(outdir, f'pca{d}.npz'),
                 mean=mean.astype(np.float32), W=evecs[:, :d].astype(np.float32))
        print(f"[pca{d}] 方差解释率 {evals[:d].sum()/tot*100:.3f}% -> {outdir}/pca{d}.npz", flush=True)


class ProjHead(nn.Module):
    def __init__(self, ncls, dim):
        super().__init__()
        self.W = nn.Parameter(torch.empty(512, dim))
        nn.init.orthogonal_(self.W)
        self.cls = nn.Parameter(torch.empty(ncls, dim))
        nn.init.normal_(self.cls, std=0.01)
        self.S = 64.0

    def forward(self, z, y):                     # z: (B,512) 已归一化
        # loss 在副本内算好, 只回传 [loss, correct] 两个标量 —— DataParallel 会把
        # 输出 gather 回 GPU0, 回传 logits (8192x804k=24.5G) 必 OOM (11-18 实测)
        zb = F.normalize(z @ self.W, dim=1)
        logits = zb @ F.normalize(self.cls, dim=1).T * self.S
        loss = F.cross_entropy(logits, y)
        with torch.no_grad():
            correct = (logits.argmax(1) == y).sum().float()
        return torch.stack([loss, correct])


def train_proj(emb, labels, dim, epochs, bs, lr, outdir, log_path):
    """8 卡 DataParallel 全量训练 (2026-11-18 用户要求): 模型小但瓶颈在
    80 万类 logits GEMM, 数据并行 ~7x; 单进程持有唯一一份 38.6G 特征;
    CPU 随机取批用后台线程预取与 GPU 计算重叠。"""
    N = emb.shape[0]
    uniq, y_all = np.unique(labels, return_inverse=True)
    ncls = len(uniq)
    print(f"[proj{dim}] {N} 样本 / {ncls} 身份 / bs {bs} / 8x DataParallel", flush=True)

    model = nn.DataParallel(ProjHead(ncls, dim).cuda())
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    steps_per_ep = (N + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    y_all = torch.from_numpy(y_all.astype(np.int64))
    logs = {'dim': dim, 'epochs': [], 'converged_ep': None}
    best, stale = None, 0

    import threading, queue
    def make_batches(perm, q):
        for i in range(0, N, bs):
            b = perm[i:i+bs]
            z = torch.from_numpy(emb[b.numpy()].astype(np.float32))
            q.put((z, y_all[b]))
        q.put(None)

    for ep in range(epochs):
        perm = torch.randperm(N)
        q = queue.Queue(maxsize=4)
        th = threading.Thread(target=make_batches, args=(perm, q), daemon=True)
        th.start()
        tot_loss, correct, nb = 0.0, 0, 0
        while True:
            item = q.get()
            if item is None:
                break
            z, y = item
            z = F.normalize(z.cuda(non_blocking=True), dim=1)
            y = y.cuda(non_blocking=True)
            out = model(z, y).view(-1, 2)         # DP 对平铺张量是 concat: 8x(2,)->(16,), reshape 回 (8,2)
            loss = out[:, 0].mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot_loss += loss.item(); correct += out[:, 1].sum().item(); nb += 1
        th.join()
        ep_loss = tot_loss / nb
        logs['epochs'].append({'ep': ep, 'loss': round(ep_loss, 4),
                               'acc': round(correct / N * 100, 3)})
        print(f"[proj{dim}] ep{ep}: loss {ep_loss:.4f} acc {correct/N*100:.3f}", flush=True)
        if best is not None and (best - ep_loss) / best < 0.002:
            stale += 1
            if stale >= 2:
                logs['converged_ep'] = ep
                print(f"[proj{dim}] 收敛于 ep{ep} (连续 2 epoch 改善 <0.2%), 提前停", flush=True)
                break
        else:
            stale = 0
        best = min(best, ep_loss) if best is not None else ep_loss

    os.makedirs(outdir, exist_ok=True)
    W = model.module.W.detach().cpu().numpy()
    np.savez(os.path.join(outdir, f'proj{dim}.npz'), W=W)
    with open(log_path, 'w') as f:
        json.dump(logs, f, indent=2)
    print(f"[proj{dim}] -> {outdir}/proj{dim}.npz (收敛曲线 {log_path})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dims', default='384,256')
    ap.add_argument('--proj_epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--skip_pca', action='store_true')
    ap.add_argument('--skip_proj', action='store_true')
    args = ap.parse_args()

    d = np.load(args.feats)
    emb = d['embeddings']   # fp16 (N,512) fused 未归一化
    labels = d['labels']
    dims = [int(x) for x in args.dims.split(',')]

    if not args.skip_pca:
        fit_pca(emb, dims, args.out)
    if not args.skip_proj:
        for dim in dims:
            train_proj(emb, labels, dim, args.proj_epochs, args.bs, args.lr,
                       args.out, os.path.join(args.out, f'proj{dim}_log.json'))


if __name__ == '__main__':
    main()
