"""重算 work_260911 各阶段 eval_summary CSV (2026-11-11 补丁后的白名单).

背景: work_260911 复制自 work_260922, evaluations/__init__.py 的 summary() 白名单
缺 work_261102_* 键 -> s1/s2(/s3) 的 eval_summary_*.csv 与 wandb 里没有 34t/glint/
enhance/fibo 指标 (raw eval_*.csv 一直完整)。2026-11-11 已补白名单; 本脚本用补丁后
的 summary() 从 raw 重生成已落盘的 summary CSV (幂等, 可反复跑, s3 结束后再跑一遍
补最后一轮)。wandb 历史无法追溯, 以本目录 CSV 为准。

用法: cd <work_260911> && python fix_summary_261102.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from evaluations import summary

EXP_ROOT = '/root/zhaokj/CVLface_rec/cvlface/research/recognition/experiments/work_260911'


def regen_run(run_dir):
    rdir = os.path.join(run_dir, 'result')
    if not os.path.isdir(rdir):
        print(f'skip (no result): {run_dir}')
        return 0, 0
    n_done, n_key = 0, 0
    for f in sorted(os.listdir(rdir)):
        m = re.match(r'eval_(\d+)_(\d+)\.csv$', f)
        if not m:
            continue
        epoch, step = int(m.group(1)), int(m.group(2))
        spath = os.path.join(rdir, f'eval_summary_{epoch}_{step}.csv')
        # n_images_seen 沿用原 summary 里的值 (仅展示用, 无则 0)
        n_seen = 0
        if os.path.isfile(spath):
            old = pd.read_csv(spath, index_col=0)
            if 'n_images_seen' in old.index:
                n_seen = int(float(old.loc['n_images_seen', 'val']))
        raw = pd.read_csv(os.path.join(rdir, f), index_col=0)
        _, sd = summary(raw, epoch, step, n_seen)
        pd.DataFrame(pd.Series(sd), columns=['val']).to_csv(spath)
        k = sum(1 for x in sd if 'work_261102' in x)
        n_done += 1
        n_key += k
        print(f'  {os.path.basename(run_dir)} epoch {epoch}: {k} work_261102 keys')
    return n_done, n_key


if __name__ == '__main__':
    total_files = total_keys = 0
    for run in sorted(os.listdir(EXP_ROOT)):
        run_dir = os.path.join(EXP_ROOT, run)
        if not os.path.isdir(run_dir) or not run.startswith('adaface_260911'):
            continue
        print(run)
        a, b = regen_run(run_dir)
        total_files += a
        total_keys += b
    print(f'DONE: {total_files} summary files regenerated, {total_keys} work_261102 keys total')
