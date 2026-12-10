#!/usr/bin/env python
"""从已跑完评估的 epoch_*_summary.csv 回填 eval/*tpir_at_far 镜像到 wandb。

背景 (2026-11-17): summary/ 前缀下 tpir_at_far 与 thresh_at_far 混排, wandb
面板不易看; evaluations/summary() 已改为自动附带 eval/ 前缀镜像, 但历史 run
已按旧代码记录。wandb history 只能追加不能改写 (同 run 回填会打乱 Step 轴),
因此从 CSV 重建一个只含 eval/* TPIR 指标的新 run —— 图表干净, x 轴=epoch。

用法 (在 work_261113 下, 带代理):
  python scripts/eval/backfill_eval_prefix.py \
      --csv_glob 'eval3_results/<前缀>_epoch_*/epoch_*_summary.csv' \
      --project work_261113_test --run_name <原run名>_eval
幂等性: 新 run 每次重跑会整段重写 (先删旧 run 或换名字)。
"""
import argparse
import glob
import re

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_glob', required=True,
                    help="epoch_N_summary.csv 的 glob, 引号包裹防 shell 展开")
    ap.add_argument('--project', required=True)
    ap.add_argument('--run_name', required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(args.csv_glob),
                   key=lambda p: int(re.search(r'epoch_(\d+)_summary', p).group(1)))
    if not files:
        raise SystemExit(f'no csv matched: {args.csv_glob}')

    import wandb
    run = wandb.init(project=args.project, name=args.run_name, job_type='eval-backfill',
                     config={'source_csv_glob': args.csv_glob,
                             'note': 'eval/ 前缀 TPIR 镜像, 由 summary CSV 回填 (不含阈值)'})
    for f in files:
        ep = int(re.search(r'epoch_(\d+)_summary', f).group(1))
        df = pd.read_csv(f, index_col=0)['val']
        payload = {'epoch': ep}
        for k, v in df.items():
            ks = str(k)
            if ks.startswith('summary/') and 'tpir_at_far' in ks:
                payload['eval/' + ks[len('summary/'):]] = float(v)
        run.log(payload, step=ep)
        print(f'epoch {ep}: {len(payload) - 1} 条 eval/* 指标')
    run.finish()
    print(f'BACKFILL_DONE run={args.run_name} epochs={len(files)} url={run.url}')


if __name__ == '__main__':
    main()
