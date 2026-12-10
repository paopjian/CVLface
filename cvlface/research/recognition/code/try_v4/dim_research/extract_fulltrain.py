"""Phase 3 · 全量训练集特征提取: 用指定 ckpt 对 train_rec_v2 全部 37.7M 图提 512 维
fused 特征 (fp16 落盘), 供该 campaign 专属 PCA/投影层的全量拟合。

用法 (card8_2, 8卡):
  python dim_research/extract_fulltrain.py --ckpt_dir <epoch:14目录> \
      --out /data2/zkj-data/dim_research/fulltrain_<campaign>.npz
"""
import os, sys, time, shutil, argparse
import numpy as np
import torch
import torch.multiprocessing as mp

import common as C

os.environ.setdefault('TRT_BATCH_SIZE', '256')
os.environ.setdefault('TRT_NUM_WORKERS', '5')
os.environ.setdefault('TRT_DECODE', 'auto')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_gpu', type=int, default=8)
    ap.add_argument('--rec_dir', default='/data1/dataset_260918/train_rec_v2')
    args = ap.parse_args()

    import eval_all_trt_single as E
    from general_utils.config_utils import load_config
    from models import get_model

    model_config = load_config(os.path.join(args.ckpt_dir, 'model.yaml'))
    model_config.start_from = ''
    model_config.freeze = False
    model = get_model(model_config, '')
    model.load_state_dict_from_path(os.path.join(args.ckpt_dir, 'model.pt'))
    model.eval()
    print(f"[fulltrain] 构建 TRT engine: {args.ckpt_dir}", flush=True)
    engine_path = E.build_trt_engine(model, batch_size=256,
                                     cache_dir='/tmp/trt_dimres_fulltrain', precision='fp16')
    del model
    torch.cuda.empty_cache()
    assert engine_path

    shm_path = '/dev/shm/dimres_fulltrain'
    if os.path.exists(shm_path):
        shutil.rmtree(shm_path)
    os.makedirs(shm_path, exist_ok=True)

    t0 = time.time()
    procs = []
    for rank in range(args.num_gpu):
        p = mp.Process(target=E.worker_extract,
                       args=(rank, args.num_gpu, engine_path, args.rec_dir, shm_path))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    assert not failed, f'GPU {failed} 提取失败'
    print(f"提取完成: {time.time()-t0:.0f}s, 聚合(fp16)...", flush=True)

    # 逐 rank 转 fp16 融合再拼接 (峰值内存 ~8GB 而非 77GB fp32)
    feats, labels = [], []
    for rank in range(args.num_gpu):
        d = torch.load(os.path.join(shm_path, f'rank_{rank}.pt'), map_location='cpu')
        feats.append(((d['features_normal'] + d['features_flip']).numpy().astype(np.float16)))
        labels.append(d['labels'].numpy().astype(np.int32))
        del d
    emb = np.concatenate(feats); del feats
    lab = np.concatenate(labels); del labels
    shutil.rmtree(shm_path, ignore_errors=True)
    nuniq = len(np.unique(lab))
    print(f"fused: {emb.shape} fp16 ({emb.nbytes/1e9:.1f}G), 唯一身份 {nuniq}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, embeddings=emb, labels=lab)
    print(f"已保存: {args.out}")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
