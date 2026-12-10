"""降维调研 · 特征提取+基线评估: 对一个 ckpt 在 5 基准上提特征、算指标、(可选)落盘特征。

用法 (card8_2, 8 卡):
  python dim_research/extract_and_eval.py --ckpt_dir dim_research/ckpts/base512 \
      --tag base512 --num_gpu 8 --save_feats

特征落盘 FEATS_DIR/<bench>.npz (float32 fused = normal+flip), 供 eval_transform.py
做 PCA/投影层等特征级变换复算 —— 免重提特征。
ckpt_dir 需含 model.pt + model.yaml (stub 目录即可, 见 ckpts/base512)。
"""
import os, sys, json, time, shutil, argparse
import numpy as np
import torch
import torch.multiprocessing as mp

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--num_gpu', type=int, default=8)
    ap.add_argument('--save_feats', action='store_true', help='特征落盘 (供特征级变换复算)')
    ap.add_argument('--benchmarks', default='', help='逗号分隔子集, 默认全部')
    ap.add_argument('--skip_metrics', action='store_true')
    args = ap.parse_args()

    os.environ.setdefault('TRT_BATCH_SIZE', '256')
    os.environ.setdefault('TRT_NUM_WORKERS', '5')
    os.environ.setdefault('TRT_DECODE', 'auto')

    benches = {k: v for k, v in C.BENCHES.items()
               if not args.benchmarks or k in args.benchmarks.split(',')}

    # ---- engine ----
    import eval_all_trt_single as E
    from general_utils.config_utils import load_config
    from models import get_model
    model_config = load_config(os.path.join(args.ckpt_dir, 'model.yaml'))
    model_config.start_from = ''
    model_config.freeze = False
    model = get_model(model_config, '')
    model.load_state_dict_from_path(os.path.join(args.ckpt_dir, 'model.pt'))
    model.eval()
    print(f"[{args.tag}] 构建 TRT engine...", flush=True)
    engine_path = E.build_trt_engine(model, batch_size=256,
                                     cache_dir='/tmp/trt_dimres_cache', precision='fp16')
    del model
    torch.cuda.empty_cache()
    assert engine_path, 'TRT engine 构建失败'

    if args.save_feats:
        os.makedirs(C.FEATS_DIR, exist_ok=True)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    results = {}

    for name, (rel, eval_type) in benches.items():
        data_path = os.path.join(C.DATA_ROOT, rel)
        worker_fn, gather_fn, aux_key = C.worker_and_gather(eval_type)
        shm_path = os.path.join('/dev/shm', f"dimres_{args.tag}_{name}")
        if os.path.exists(shm_path):
            shutil.rmtree(shm_path)
        os.makedirs(shm_path, exist_ok=True)

        print(f"\n===== [{args.tag}] {name} ({eval_type}) =====", flush=True)
        t0 = time.time()
        procs = []
        for rank in range(args.num_gpu):
            p = mp.Process(target=worker_fn,
                           args=(rank, args.num_gpu, engine_path, data_path, shm_path))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
        failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
        if failed:
            print(f"  GPU {failed} 提取失败, 跳过 {name}")
            continue
        print(f"  提取: {time.time()-t0:.0f}s")

        got = gather_fn(shm_path, args.num_gpu)
        if aux_key == 'paths':
            f_n, f_f, index, paths = got
        else:
            f_n, f_f, aux_tensor = got
            paths = None
        # 与 eval_all_trt_single 主流程一致: fused 后 L2 归一化 (type4/ijbc 的
        # v7/模板比对不吃裸点积, 不归一化会饱和到 1.0 -> 阈值失真)
        import sklearn.preprocessing
        emb = sklearn.preprocessing.normalize((f_n + f_f).numpy().astype(np.float32))
        print(f"  fused 特征 (normalized): {emb.shape}")

        if args.save_feats:
            npz = {'embeddings': emb}
            if paths is not None:
                npz['paths'] = np.array(paths, dtype=object)
            else:
                npz[aux_key] = aux_tensor.numpy()
            np.savez(os.path.join(C.FEATS_DIR, f'{name}.npz'), **npz)
            print(f"  特征已落盘: {C.FEATS_DIR}/{name}.npz")

        if not args.skip_metrics:
            t1 = time.time()
            aux = {'paths': paths, 'index': aux_tensor if aux_key == 'index' else None,
                   'labels': aux_tensor if aux_key == 'labels' else None}
            metrics = C.compute_bench_metric(name, eval_type, emb, aux, num_gpus=args.num_gpu)
            results[name] = metrics
            print(f"  指标 ({time.time()-t1:.0f}s): {C.result_row(name, eval_type, metrics)}")

        shutil.rmtree(shm_path, ignore_errors=True)

    out = os.path.join(C.RESULTS_DIR, f'{args.tag}.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=float)
    print(f"\n==== [{args.tag}] 汇总 -> {out} ====")
    for name, metrics in results.items():
        print(f"  {name:22s} {C.result_row(name, C.BENCHES[name][1] if name in C.BENCHES else 'custom_verification4', metrics)}")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
