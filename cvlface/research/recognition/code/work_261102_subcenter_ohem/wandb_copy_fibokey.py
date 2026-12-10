"""复制 subcenter_s4_261102 测试评估 run, fibo 指标键去掉 _test 后缀 (2026-11-13).

背景: 三战役 fibo 测试指标键不统一 — adaface/subcenter_ohem 用 work_261102_fibo,
subcenter_261102 的评估配置用的是 work_261102_fibo_test。本脚本把 subcenter run
整体复制为一个新 run (原名 + _fibokey 后缀), 复制中把
work_261102_fibo_test_* 改名为 work_261102_fibo_*, 其余指标/step/config 原样,
原 run 不动。

用法 (card8_2, 需代理): python wandb_copy_fibokey.py
"""
import wandb

PROJECT = 'work_260922_test'
SRC_ID = 'jtsewk82'          # subcenter_s4_261102
NEW_NAME = 'subcenter_s4_261102_fibokey'


def rename(k):
    return k.replace('work_261102_fibo_test_', 'work_261102_fibo_')


def main():
    api = wandb.Api()
    src = api.run(f'{PROJECT}/{SRC_ID}')
    print('源 run:', src.name, src.id, src.state)

    hist = list(src.scan_history())
    print('history 行数:', len(hist))

    run = wandb.init(project=PROJECT, name=NEW_NAME, config=dict(src.config),
                     tags=list(src.tags or []) + [f'copy-from-{SRC_ID}', 'fibo-key-unify'],
                     notes='从 subcenter_s4_261102 复制, 仅 fibo 键去 _test 后缀')
    n_rows = 0
    for row in hist:
        out = {}
        for k, v in row.items():
            if k.startswith('_') or v is None:
                continue
            if isinstance(v, (int, float, str, bool)):
                out[rename(k)] = v
        if out:
            wandb.log(out, step=row.get('_step'))
            n_rows += 1
    # summary 兜底: 以源 run summary 为准改名回填 (log 已覆盖大多数, 此处补齐)
    for k, v in dict(src.summary).items():
        if isinstance(v, (int, float, str, bool)):
            run.summary[rename(k)] = v
    wandb.finish()
    print(f'完成: 新 run {NEW_NAME} (id={run.id}), 写入 {n_rows} 行')


if __name__ == '__main__':
    main()
