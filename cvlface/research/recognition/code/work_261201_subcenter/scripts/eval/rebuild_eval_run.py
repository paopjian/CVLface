#!/usr/bin/env python
"""用测试评估 CSV 完整重建 wandb run (原 summary/* 全量 + eval/* TPIR 镜像)。

背景 (2026-11-17 修正): add_eval_section.py 曾用错 CSV 源 (训练期 val 评估的
..._full_*_epoch_* 目录), 把 val 数字追加进了测试评估 run 且缺 ijbc 键; wandb
history 不可删改, 唯一干净解法 = 删 run 后从正确的测试 CSV (eval3_results/<run名>/
epoch_*_summary.csv, 由 eval_all_trt_launcher 产出) 整段重录:
  - 原键 (summary/* 含 thresh/acc/rank) 逐行原样重录, 与旧 run 等价;
  - 每行额外附带 eval/*tpir_at_far 镜像 (含 ijbc_all_/ijbc_001_ 变体);
  - step=epoch (0..N-1), eval/* 经 define_metric 绑 x 轴=epoch。
注意: 会改变 run id (URL 变), 项目/名称不变; CSV 本地留存为唯一事实源。

用法 (work_261113 下, 带代理):
  python scripts/eval/rebuild_eval_run.py \
      --csv_dir eval3_results/subcenter_261113_long_s4 \
      --run_name subcenter_261113_long_s4
"""
import argparse
import glob
import os
import re
import sys

import pandas as pd

# 复用 evaluations 的标准化改名与 eval 镜像逻辑 (单一事实来源, 与 summary() 行为一致)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluations import _rename_standardized, _add_eval_mirror  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_dir', required=True, help='eval_all_trt_launcher 的输出目录 (含 epoch_N_summary.csv)')
    ap.add_argument('--project', default='work_261113_test')
    ap.add_argument('--run_name', required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.csv_dir, 'epoch_*_summary.csv')),
                   key=lambda p: int(re.search(r'epoch_(\d+)_summary', p).group(1)))
    if not files:
        raise SystemExit(f'no csv in {args.csv_dir}')

    import wandb
    api = wandb.Api()
    old = list(api.runs(args.project, filters={'display_name': args.run_name}))
    for r in old:
        r.delete()
        print(f'deleted old run: {r.name} ({r.id})')

    run = wandb.init(project=args.project, name=args.run_name, job_type='eval-rebuild',
                     config={'source_csv_dir': args.csv_dir,
                             'note': '测试评估 CSV 重录 (含 eval/* TPIR 镜像, 修正此前误用 val CSV)'})
    run.define_metric('epoch')
    run.define_metric('eval/*', step_metric='epoch')
    n_keys = 0
    for f in files:
        ep = int(re.search(r'epoch_(\d+)_summary', f).group(1))
        payload = {}
        for k, v in pd.read_csv(f, index_col=0)['val'].items():
            ks = _rename_standardized(str(k))   # IJBC 规范口径 → TPR@FPR<百分比> (替换长名)
            if ks in ('epoch', 'step', 'n_images_seen', 'trainer/global_step', 'trainer/epoch'):
                continue
            payload[ks] = float(v)
        _add_eval_mirror(payload)               # eval/* 镜像: tpir_at_far + TPR@FPR
        payload['epoch'] = ep
        run.log(payload, step=ep)
        n_keys = len(payload)
        print(f'epoch {ep}: {len(payload) - 1} 键 (含 eval/* 镜像)')
    run.finish()
    print(f'REBUILD_DONE run={args.run_name} epochs={len(files)} keys/row={n_keys} url={run.url}')


if __name__ == '__main__':
    main()
