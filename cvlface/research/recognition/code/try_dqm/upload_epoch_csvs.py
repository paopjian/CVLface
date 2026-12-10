"""把 eval3_results/<name>/epoch_N_summary.csv 补录进 wandb 指定 project/name 的 run。

- 与 eval_all_trt_launcher 的记录方式逐字一致: pd.read_csv(csv, index_col=0)['val'].to_dict() -> wandb.log(dict)
- 幂等: 已在该 run history 里的 epoch 跳过 (与 launcher 断点续评同口径)
用法: python upload_epoch_csvs.py <csv_dir> <project> <name>
"""
import glob
import os
import re
import sys

import pandas as pd
import wandb

csv_dir, project, name = sys.argv[1], sys.argv[2], sys.argv[3]

files = sorted(glob.glob(os.path.join(csv_dir, 'epoch_*_summary.csv')),
               key=lambda p: int(re.search(r'epoch_(\d+)_summary', p).group(1)))
assert files, f'no epoch_*_summary.csv under {csv_dir}'

existing_id, done_epochs = None, set()
try:
    for r in wandb.Api().runs(project, filters={'display_name': name}):
        existing_id = r.id
        for row in r.scan_history(keys=['epoch']):
            if row.get('epoch') is not None:
                done_epochs.add(int(row['epoch']))
        break
except Exception as e:
    print(f'查询 wandb 失败(将新建 run): {e}')

if existing_id:
    run = wandb.init(project=project, id=existing_id, resume='must')
else:
    run = wandb.init(project=project, name=name)
print(f'wandb run: {run.id} | history 已有 epoch: {sorted(done_epochs)}')

logged = 0
for f in files:
    ep = int(re.search(r'epoch_(\d+)_summary', f).group(1))
    if ep in done_epochs:
        print(f'  epoch={ep} 已存在, 跳过')
        continue
    d = pd.read_csv(f, index_col=0)['val'].to_dict()
    d['epoch'] = ep
    wandb.log(d)
    logged += 1
    print(f'  已补录 epoch={ep} ({len(d)} 项)')
wandb.finish()
print(f'完成: 新补录 {logged} 个 epoch')
