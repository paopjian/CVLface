"""Phase 3 · wandb 上传: 把 s4 逐 epoch 降维扫描结果与 Phase1/2 汇总上传到
kejian-zhao-tsinghua-university/work_261113_test (与已有 subcenter_*_s4 runs 同 project)。

命名: <campaign>_s4_<tf> (tf ∈ none/pca384/pca256/proj384/proj256) —— none 后缀显式,
避免与已有 test 口径 runs 混淆 (本扫描 = val_34t/val_glint 口径)。
幂等: 已存在的 run 只补缺失 epoch。
"""
import os, sys, json, glob, re
import wandb

ENTITY = 'kejian-zhao-tsinghua-university'
PROJECT = 'work_261113_test'
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def sweep_runs():
    """(campaign, tf) -> {epoch: {bench: metrics}}"""
    pat = re.compile(r'^(?P<cam>[a-z0-9_]+?)_s4_e(?P<ep>\d+)_(?P<bench>[a-z0-9_]+?)_(?P<tf>none|pca384|pca256|proj384|proj256)\.json$')
    out = {}
    for f in glob.glob(os.path.join(RESULTS, '*_s4_e*.json')):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        cam, tf, bench = m.group('cam'), m.group('tf'), m.group('bench')
        out.setdefault((cam, tf), {}).setdefault(int(m.group('ep')), {})[bench] = json.load(open(f))
    return out


def logged_epochs(run):
    try:
        hist = run.history(keys=['epoch'], pandas=False)
        return {int(h['epoch']) for h in hist if h.get('epoch') is not None}
    except Exception:
        return set()


def upload_sweeps():
    data = sweep_runs()
    api = wandb.Api()
    for (cam, tf), eps in sorted(data.items()):
        if tf == 'none':
            continue  # none = 原模型 test 基线, 已有 subcenter_*_s4 runs, 不重复上传
        run_name = f'{cam}_s4_{tf}'
        existing = [r for r in api.runs(f'{ENTITY}/{PROJECT}') if r.name == run_name]
        done = set()
        if existing:
            done = logged_epochs(existing[0])
            run = wandb.init(entity=ENTITY, project=PROJECT, name=run_name,
                             id=existing[0].id, resume='allow', reinit=True)
        else:
            run = wandb.init(entity=ENTITY, project=PROJECT, name=run_name, reinit=True)
        todo = sorted(set(eps) - done)
        if not todo:
            print(f'[skip] {run_name} 已全量上传')
            run.finish()
            continue
        for ep in todo:
            logd = {'epoch': ep}
            for bench, metrics in eps[ep].items():
                for k, v in metrics.items():
                    logd[f'summary/{bench}_{k}'] = float(v)
            run.log(logd, step=ep)
        run.finish()
        print(f'[ok] {run_name}: 补传 {len(todo)} epoch (已有 {len(done)})')


def upload_phase12_summary():
    """Phase1/2 八组 (base512/pca*/proj*/head*/partial*) 各基准核心数, 一个 run 汇总。"""
    run_name = 'dimres_phase12_summary'
    tags = ['base512_test', 'pca384_test', 'pca256_test', 'proj384_test', 'proj256_test']
    core_keys = {'work_260922_34t': ['tpir_at_far_1e-06', 'tpir_at_far_1e-08'],
                 'work_260922_glint': ['tpir_at_far_1e-06', 'tpir_at_far_1e-08']}
    core = {'agedb': ['acc'], 'tinyface': ['rank-1'],
            'ijbc': ['all_tpir_at_far_0.0001', 'all_tpir_at_far_1e-06'],
            'val_34t': ['tpir_at_far_1e-06', 'tpir_at_far_1e-08'],
            'val_glint': ['tpir_at_far_1e-06', 'tpir_at_far_1e-08']}
    run = wandb.init(entity=ENTITY, project=PROJECT, name=run_name, reinit=True)
    for i, t in enumerate(tags):
        p = os.path.join(RESULTS, f'{t}.json')
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        logd = {'epoch': i, 'arm': t}
        for bench, keys in core.items():
            for k in keys:
                if k in d.get(bench, {}):
                    logd[f'summary/{bench}_{k}'] = float(d[bench][k])
        run.log(logd)
    run.finish()
    print(f'[ok] {run_name} (8 arm)')


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'sweep'):
        upload_sweeps()
    if which in ('all', 'phase12'):
        upload_phase12_summary()
    print('UPLOAD_DONE')
