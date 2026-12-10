"""降维调研 · 变换拟合: PCA 与可训练线性投影 (512 -> 384/256)。

mode=pca   : 在 L2 归一化的训练样本特征上拟合 PCA, 存 mean + components (512xd)。
             变换: z' = normalize((z - mean) @ W)
mode=proj  : 训练线性投影 W(512->d) + 每身份分类头, 余弦 CE (scale=64, 无 margin)。
             数据 = 训练样本 fused 特征 (L2 归一化), 小而快 (单卡几分钟)。
             变换: z' = normalize(z @ W.T)
用法:
  python dim_research/fit_transforms.py --mode pca  --dims 384,256
  python dim_research/fit_transforms.py --mode proj --dim 256 --epochs 8
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

SAMPLE = '/data2/zkj-data/dim_research/train_sample.npz'
OUTDIR = os.path.join(HERE := os.path.dirname(os.path.abspath(__file__)), 'transforms')


def load_sample(dev='cuda:0'):
    d = np.load(SAMPLE)
    z = torch.from_numpy(d['embeddings']).to(dev)
    z = F.normalize(z, dim=1)
    y = torch.from_numpy(d['labels'])
    # 紧致化标签
    uniq, y = torch.unique(y, return_inverse=True)
    return z, y.to(dev), len(uniq)


def fit_pca(dims):
    z, _, _ = load_sample('cpu')
    zn = z.numpy().astype(np.float64)
    mean = zn.mean(axis=0)
    xc = zn - mean
    # 大样本下协方差特征分解 (512x512, 快)
    cov = xc.T @ xc / (len(xc) - 1)
    evals, evecs = np.linalg.eigh(cov)          # 升序
    evecs = evecs[:, ::-1]; evals = evals[::-1]  # 降序
    var_ratio = evals / evals.sum()
    os.makedirs(OUTDIR, exist_ok=True)
    for d in dims:
        W = evecs[:, :d].astype(np.float32)      # (512, d)
        np.savez(os.path.join(OUTDIR, f'pca{d}.npz'), mean=mean.astype(np.float32), W=W)
        print(f"PCA{d}: 方差解释率 {var_ratio[:d].sum()*100:.2f}% -> transforms/pca{d}.npz")


def train_proj(dim, epochs, bs, lr):
    z, y, ncls = load_sample()
    n = len(z)
    print(f"proj{dim}: {n} 样本 / {ncls} 身份")
    W = nn.Parameter(torch.empty(512, dim, device=z.device))
    nn.init.orthogonal_(W)                        # PCA-近似的初始化, 收敛更稳
    cls = nn.Parameter(torch.empty(ncls, dim, device=z.device))
    nn.init.normal_(cls, std=0.01)
    opt = torch.optim.SGD([W, cls], lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n + bs - 1) // bs))
    S = 64.0
    for ep in range(epochs):
        perm = torch.randperm(n, device=z.device)
        tot, correct, nb = 0.0, 0, 0
        for i in range(0, n, bs):
            b = perm[i:i+bs]
            zb = F.normalize(z[b] @ W, dim=1)     # 投影 + 归一化
            logits = zb @ F.normalize(cls, dim=1).T * S
            loss = F.cross_entropy(logits, y[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); correct += (logits.argmax(1) == y[b]).sum().item(); nb += 1
        print(f"  ep{ep}: loss {tot/nb:.4f} acc {correct/n*100:.2f}")
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(os.path.join(OUTDIR, f'proj{dim}.npz'), W=W.detach().cpu().numpy())
    print(f"proj{dim} -> transforms/proj{dim}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['pca', 'proj'], required=True)
    ap.add_argument('--dims', default='384,256')
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--bs', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=0.1)
    args = ap.parse_args()
    if args.mode == 'pca':
        fit_pca([int(x) for x in args.dims.split(',')])
    else:
        train_proj(args.dim, args.epochs, args.bs, args.lr)


if __name__ == '__main__':
    main()
