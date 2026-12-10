"""Phase 3 · campaign s4 全 epoch × 降维变换 扫描: 对每个 s4 epoch 提一次 5 基准特征,
内联施加 [none, pca384, pca256, proj384, proj256] (该 campaign 专属变换) 复算指标。
特征不落盘 (每 epoch 用完即弃), 结果按 <campaign>_s4_e<k>_<tf>.json 逐个写。

用法 (card8_2, 8卡):
  python dim_research/sweep_campaign.py --campaign long \
      --s4_dir /data2/zkj-data/train_output/subcenter_261113_long_s4_full_11-14_0/checkpoints_every_epoch \
      --transforms_dir dim_research/transforms_long --epochs 0,14
"""
import os, sys, json, time, shutil, argparse
import numpy as np
import torch
import torch.multiprocessing as mp

import common as C

os.environ.setdefault('TRT_BATCH_SIZE', '256')
os.environ.setdefault('TRT_NUM_WORKERS', '5')
os.environ.setdefault('TRT_DECODE', 'auto')


def load_transform(transforms_dir, tf):
    if tf == 'none':
        return None
    d = np.load(os.path.join(transforms_dir, f'{tf}.npz'))
    return {'mean': d['mean'] if 'mean' in d else None, 'W': d['W']}


def apply_transform(emb, spec):
    if spec is None:
        return emb
    W = spec['W']
    if spec['mean'] is not None:
        return _norm((emb - spec['mean']) @ W)
    return _norm(emb @ W)


def _norm(x):
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--s4_dir', required=True)
    ap.add_argument('--transforms_dir', required=True)
    ap.add_argument('--epochs', default='0,14', help='闭区间 "0,14"')
    ap.add_argument('--tfs', default='none,pca384,pca256,proj384,proj256')
    ap.add_argument('--num_gpu', type=int, default=8)
    ap.add_argument('--benches', default='', help='逗号分隔子集 (冒烟用), 默认全部')
    ap.add_argument('--ignore_done', action='store_true', help='忽略 .done 标记强制重评 (补新变换用)')
    args = ap.parse_args()

    lo, hi = [int(x) for x in args.epochs.split(',')]
    tfs = args.tfs.split(',')
    specs = {tf: load_transform(args.transforms_dir, tf) for tf in tfs}

    import eval_all_trt_single as E
    from general_utils.config_utils import load_config
    from models import get_model
    import sklearn.preprocessing

    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    for ep in range(lo, hi + 1):
        ckpt = os.path.join(args.s4_dir, f'epoch:{ep}')
        done_marker = os.path.join(C.RESULTS_DIR, f'{args.campaign}_s4_e{ep}.done')
        if os.path.exists(done_marker) and not args.ignore_done:
            print(f"[{args.campaign} e{ep}] 已评估, 跳过", flush=True)
            continue
        assert os.path.isfile(os.path.join(ckpt, 'model.pt')), ckpt

        model_config = load_config(os.path.join(ckpt, 'model.yaml'))
        model_config.start_from = ''
        model_config.freeze = False
        model = get_model(model_config, '')
        model.load_state_dict_from_path(os.path.join(ckpt, 'model.pt'))
        model.eval()
        t0 = time.time()
        engine_path = E.build_trt_engine(model, batch_size=256,
                                         cache_dir=f'/tmp/trt_dimres_{args.campaign}/e{ep}',
                                         precision='fp16')
        del model
        torch.cuda.empty_cache()
        assert engine_path, f'engine 失败 {ckpt}'
        print(f"\n===== [{args.campaign}] epoch {ep} (engine {time.time()-t0:.0f}s) =====", flush=True)

        bench_items = [(k, v) for k, v in C.BENCHES.items()
                       if not args.benches or k in args.benches.split(',')]
        for name, (rel, eval_type) in bench_items:
            data_path = os.path.join(C.DATA_ROOT, rel)
            worker_fn, gather_fn, aux_key = C.worker_and_gather(eval_type)
            shm_path = os.path.join('/dev/shm', f'dimres_swp_{args.campaign}_{name}')
            if os.path.exists(shm_path):
                shutil.rmtree(shm_path)
            os.makedirs(shm_path, exist_ok=True)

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
                print(f"  {name}: GPU {failed} 提取失败, 跳过")
                continue

            got = gather_fn(shm_path, args.num_gpu)
            if aux_key == 'paths':
                f_n, f_f, index, paths = got
                aux = {'paths': paths, 'index': index.numpy() if hasattr(index, 'numpy') else index, 'labels': None}
            else:
                f_n, f_f, aux_tensor = got
                paths = None
                _aux_np = aux_tensor.numpy() if hasattr(aux_tensor, 'numpy') else aux_tensor
                aux = {'paths': None,
                       'index': _aux_np if aux_key == 'index' else None,
                       'labels': _aux_np if aux_key == 'labels' else None}
            emb = sklearn.preprocessing.normalize((f_n + f_f).numpy().astype(np.float32))
            del f_n, f_f, got
            shutil.rmtree(shm_path, ignore_errors=True)

            for tf in tfs:
                emb_t = apply_transform(emb, specs[tf])
                metrics = C.compute_bench_metric(name, eval_type, emb_t, aux, num_gpus=args.num_gpu)
                out = os.path.join(C.RESULTS_DIR, f'{args.campaign}_s4_e{ep}_{name}_{tf}.json')
                with open(out, 'w') as f:
                    json.dump(metrics, f, indent=2, ensure_ascii=False, default=float)
                print(f"  {name:22s} {tf:7s} {C.result_row(name, eval_type, metrics)}", flush=True)
                del emb_t
            del emb
        with open(done_marker, 'w') as f:
            f.write('ok\n')
        try:
            os.remove(engine_path)
        except OSError:
            pass

    print(f"\n==== [{args.campaign}] sweep 完成 ====", flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
