"""把多个 eval3_results 目录里的 epoch_N_summary.csv 合并进指定的 wandb run (按 run id 定向)。

用法: python merge_into_run.py <project> <run_id> <csv_dir> [<csv_dir> ...]
幂等: run history 里已有的 epoch 跳过。
"""
import glob
import os
import re
import sys

import pandas as pd
import wandb

project, run_id = sys.argv[1], sys.argv[2]
csv_dirs = sys.argv[3:]

rows = {}
for d in csv_dirs:
    for f in glob.glob(os.path.join(d, 'epoch_*_summary.csv')):
        ep = int(re.search(r'epoch_(\d+)_summary', f).group(1))
        rows[ep] = f
assert rows, f'no csv found in {csv_dirs}'

run = wandb.init(project=project, id=run_id, resume='must')
done = {int(r['epoch']) for r in wandb.Api().run(f'{project}/{run_id}').scan_history(keys=['epoch']) if r.get('epoch') is not None}
print(f'run {run_id} 已有 epoch: {sorted(done)}; 本地 csv: {sorted(rows)}')

for ep in sorted(rows):
    if ep in done:
        print(f'  epoch={ep} 已存在, 跳过')
        continue
    d = pd.read_csv(rows[ep], index_col=0)['val'].to_dict()
    d['epoch'] = ep
    wandb.log(d)
    print(f'  已合并 epoch={ep} ({len(d)} 项)')
wandb.finish()

final = sorted({int(r['epoch']) for r in wandb.Api().run(f'{project}/{run_id}').scan_history(keys=['epoch']) if r.get('epoch') is not None})
print(f'合并后 run {run_id} epochs: {final}')
