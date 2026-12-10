"""降维调研 · 训练集抽样特征: 从 train_rec_v2 随机抽 N 张, 提 512 维 fused 特征,
供 PCA 拟合 / 投影层训练 (拟合数据与评估集完全隔离, 无泄漏)。

用法 (单卡, CUDA_VISIBLE_DEVICES 由外层指定):
  python dim_research/extract_train_sample.py --n 300000 --engine <engine_path> \
      --out /data2/zkj-data/dim_research/train_sample.npz
"""
import os, sys, time, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import common as C

os.environ.setdefault('TRT_BATCH_SIZE', '256')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300000)
    ap.add_argument('--ckpt_dir', required=True, help='含 model.pt+model.yaml, 自建 engine')
    ap.add_argument('--out', default='/data2/zkj-data/dim_research/train_sample.npz')
    ap.add_argument('--rec_dir', default='/data1/dataset_260918/train_rec_v2')
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    import eval_all_trt_single as E
    from dataset.base_dataset import MXFaceDataset
    from general_utils.config_utils import load_config
    from models import get_model

    model_config = load_config(os.path.join(args.ckpt_dir, 'model.yaml'))
    model_config.start_from = ''; model_config.freeze = False
    model = get_model(model_config, '')
    model.load_state_dict_from_path(os.path.join(args.ckpt_dir, 'model.pt'))
    model.eval()
    engine_path = E.build_trt_engine(model, batch_size=256,
                                     cache_dir='/tmp/trt_dimres_cache_sample', precision='fp16')
    del model; torch.cuda.empty_cache()
    assert engine_path, 'engine 构建失败' 

    mx = MXFaceDataset(root_dir=args.rec_dir, local_rank=0)
    mx.transform = E.get_transform()
    total = len(mx)
    rng = np.random.RandomState(20261116)
    idx = rng.choice(total, min(args.n, total), replace=False)
    # IndexedDataset 包装: MXFaceDataset 原生返回 (img,label) tuple,
    # 包装后才输出 {pixel_values, labels, index} dict (与 worker_extract 同构)
    sub = Subset(E.IndexedDataset(mx), idx.tolist())
    print(f"训练集 {total} 张 -> 抽样 {len(sub)} 张 (seed=20261116)")

    loader = DataLoader(sub, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, collate_fn=E._collate_fn,
                        pin_memory=True)
    infer = E.TRTInfer(engine_path, batch_size=256)

    feats_n, feats_f, labels = [], [], []
    t0 = time.time()
    for batch in loader:
        x = batch['pixel_values'].cuda(non_blocking=True)
        xf = torch.flip(x, dims=[3])
        with torch.no_grad():
            f = infer(torch.cat([x, xf], dim=0))
        B = x.shape[0]
        feats_n.append(f[:B].cpu()); feats_f.append(f[B:].cpu())
        labels.append(batch['labels'])
    emb = (torch.cat(feats_n) + torch.cat(feats_f)).numpy().astype(np.float32)
    lab = torch.cat(labels).numpy().astype(np.int64)
    print(f"提取 {len(emb)} 张 / {time.time()-t0:.0f}s, fused {emb.shape}, "
          f"唯一身份 {len(np.unique(lab))}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, embeddings=emb, labels=lab)
    print(f"已保存: {args.out}")


if __name__ == '__main__':
    main()
