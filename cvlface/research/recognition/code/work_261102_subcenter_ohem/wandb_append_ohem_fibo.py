"""把 fibo 补评估结果追加进 subcenter_ohem_261102_s4 测试评估 run (2026-11-13, v2).

v1 两个坑的修复:
- result JSON 为嵌套结构, 指标在 data['all_result'] 里
- resume 后 wandb.log(step=...) 必须严格大于 run 现有最大 step, 否则整行被静默
  丢弃 (只打 wandb: 警告); 本版全量 scan_history 取真实 max_step, 且幂等: 已有
  fibo 行则直接退出

用法 (card8_2, 需代理): python wandb_append_ohem_fibo.py
"""
import json
import os

import wandb

PROJECT = 'work_260922_test'
RUN_ID = 'lf71m1e3'          # subcenter_ohem_261102_s4
RESULT_DIR = '/data2/zkj-data/260911_eval/ohem_fibo'
N_EPOCH = 16
STRAY_KEY = 'summary/total_elapsed_seconds'   # v1 误入的计时键, 顺手清 summary


def main():
    api = wandb.Api()
    run = api.run(f'{PROJECT}/{RUN_ID}')
    hist = list(run.scan_history())
    max_step = max((h.get('_step', 0) for h in hist), default=-1)
    has_fibo = any('work_261102_fibo' in k for h in hist for k in h)
    print('原 run:', run.name, '| 现有行数:', len(hist), '| max_step:', max_step, '| 已有fibo:', has_fibo)
    if has_fibo:
        print('已存在 fibo 行, 幂等退出')
        return

    payload = []
    for e in range(N_EPOCH):
        p = os.path.join(RESULT_DIR, f'fibo_ep{e}.json')
        if not os.path.isfile(p):
            raise SystemExit(f'缺少结果文件: {p}')
        with open(p) as f:
            data = json.load(f)
        metrics = data.get('all_result', data)
        row = {'epoch': e}
        for k, v in metrics.items():
            if k == 'epoch' or not isinstance(v, (int, float)):
                continue
            row['summary/' + k.replace('/', '_')] = float(v)
        if not any('fibo' in k for k in row):
            raise SystemExit(f'ep{e} 解析不到 fibo 指标, 拒绝写入 (JSON 结构又变了?)')
        payload.append(row)

    wandb.init(project=PROJECT, id=RUN_ID, resume='must')
    for i, row in enumerate(payload, 1):
        wandb.log(row, step=max_step + i)
    wandb.finish()
    print(f'完成: 追加 {len(payload)} 行 (step {max_step + 1}..{max_step + len(payload)})')

    # 清掉 v1 误入 summary 的计时键 (history 行无法删, summary 可以)
    try:
        r2 = api.run(f'{PROJECT}/{RUN_ID}')
        if STRAY_KEY in r2.summary:
            del r2.summary[STRAY_KEY]
            r2.update()
            print(f'已从 summary 移除 {STRAY_KEY}')
    except Exception as err:
        print(f'summary 清理失败 (不影响主结果): {err}')


if __name__ == '__main__':
    main()
