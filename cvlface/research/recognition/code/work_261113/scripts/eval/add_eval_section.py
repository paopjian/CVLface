#!/usr/bin/env python
"""往已完成的评估 run 里追加 eval/*tpir_at_far 段 (wandb 按前缀自动分 section)。

背景 (2026-11-17): 评估 run 的 summary/ 段里 tpir 与 thresh 混排; 用户要 run 内
新增一个只含评估结果、无阈值的 section。wandb history 只能追加、step 全局单调
递增, 无法回填到原 step —— 因此以 define_metric('eval/*', step_metric='epoch')
声明 x 轴后追加行: eval/* 面板以 epoch (0..N-1) 对齐原曲线, 原 summary/* 面板
的 step 轴不受影响, 两段并存互不干扰。

用法 (work_261113 下, 带代理):
  python scripts/eval/add_eval_section.py \
      --csv_glob 'eval3_results/<前缀>_epoch_*/epoch_*_summary.csv' \
      --run_name subcenter_261113_long_s4
幂等性: 重复跑会在尾部再追加一段 (面板出现重复点), 勿重复执行。
"""
import argparse
import glob
import re

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_glob', required=True, help='epoch_N_summary.csv 的 glob, 引号包裹防 shell 展开')
    ap.add_argument('--project', default='work_261113_test')
    ap.add_argument('--run_name', required=True, help='已存在的 run display_name (精确匹配, 须唯一)')
    args = ap.parse_args()

    files = sorted(glob.glob(args.csv_glob),
                   key=lambda p: int(re.search(r'epoch_(\d+)_summary', p).group(1)))
    if not files:
        raise SystemExit(f'no csv matched: {args.csv_glob}')

    import wandb
    api = wandb.Api()
    runs = list(api.runs(args.project, filters={'display_name': args.run_name}))
    if len(runs) != 1:
        raise SystemExit(f'run {args.run_name!r} matched {len(runs)} runs (须唯一)')
    run_id, last_step = runs[0].id, runs[0].summary.get('_step', '?')
    print(f'target run: {args.run_name} id={run_id} last_step={last_step} epochs_on_disk={len(files)}')

    run = wandb.init(id=run_id, project=args.project, resume='allow')
    # eval/* 面板 x 轴绑定 epoch 列 (追加行的 step 是 last_step+1.., 不与原 0..N-1 重叠)
    run.define_metric('epoch')
    run.define_metric('eval/*', step_metric='epoch')
    for f in files:
        ep = int(re.search(r'epoch_(\d+)_summary', f).group(1))
        df = pd.read_csv(f, index_col=0)['val']
        payload = {'epoch': ep}
        for k, v in df.items():
            ks = str(k)
            if ks.startswith('summary/') and 'tpir_at_far' in ks:
                payload['eval/' + ks[len('summary/'):]] = float(v)
        run.log(payload)
        print(f'epoch {ep}: {len(payload) - 1} 条 eval/* 指标')
    run.finish()
    print(f'ADD_SECTION_DONE run={args.run_name} id={run_id} (原 last_step={last_step})')


if __name__ == '__main__':
    main()
