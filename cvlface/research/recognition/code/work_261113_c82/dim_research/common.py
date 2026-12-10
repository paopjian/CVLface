"""dim_research 公共件: 基准定义 + 从 (embeddings, aux) 计算指标。

基准 (2026-11-17 用户定稿: test 全套 + 开源, 不用 val):
  test 全套 (键名=评估配置原名, wandb 可与已有 runs 同图叠加):
    work_260922_34t / work_260922_enhance / work_260922_glint / work_261102_fibo_test /
    work_1201 (custom_verification4) + ijbc (ijbc_custom)
  开源 (facerec_val):
    agedb_30 / lfw / cfp_fp / cplfw / calfw (verification) + tinyface

所有 metric 函数与 eval_all_trt_single 完全同源 (直接 import 复用), 口径一致。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)          # work_261113
sys.path.insert(0, WORK)

DATA_ROOT = '/data1/dataset_260918'
FEATS_DIR = '/data2/zkj-data/dim_research/feats'
RESULTS_DIR = os.path.join(HERE, 'results')

# name -> (相对路径, 评估类型)
BENCHES = {
    # ---- test 全套 ----
    'work_260922_34t':    ('test_34t', 'custom_verification4'),
    'work_260922_enhance': ('test_enhance', 'custom_verification4'),
    'work_260922_glint':  ('test_glint', 'custom_verification4'),
    'work_261102_fibo_test': ('fibo_test_rec_v1', 'custom_verification4'),
    'work_1201':          ('test_1201', 'custom_verification4'),
    'ijbc':               ('facerec_val/IJBC_gt_aligned', 'ijbc_custom'),
    # ---- 开源 ----
    'agedb_30': ('facerec_val/agedb_30', 'verification'),
    'lfw':      ('facerec_val/lfw', 'verification'),
    'cfp_fp':   ('facerec_val/cfp_fp', 'verification'),
    'cplfw':    ('facerec_val/cplfw', 'verification'),
    'calfw':    ('facerec_val/calfw', 'verification'),
    'tinyface': ('facerec_val/tinyface_aligned_pad_0.1', 'tinyface'),
}


def worker_and_gather(eval_type):
    """返回 (worker_fn, gather_fn, aux_key) — 与 eval_all_trt_single 主流程同映射。"""
    import eval_all_trt_single as E
    if eval_type == 'tinyface':
        return E.worker_extract_hf_tinyface, E.gather_and_deduplicate_tinyface, 'paths'
    if eval_type in ('ijbc_custom', 'verification'):
        return E.worker_extract_hf, E.gather_and_deduplicate_hf, 'index'
    # custom_verification4
    return E.worker_extract, E.gather_and_deduplicate, 'labels'


def compute_bench_metric(name, eval_type, embeddings, aux, num_gpus=8):
    """从 fused embeddings + aux(labels/index/paths) 算指标, 返回 dict。"""
    import eval_all_trt_single as E
    data_path = os.path.join(DATA_ROOT, BENCHES[name][0])
    metadata_path = os.path.join(data_path, 'metadata.pt')
    if eval_type == 'verification':
        return E.compute_metric_verification(embeddings, data_path)
    if eval_type == 'tinyface':
        return E.compute_metric_tinyface(embeddings, aux['paths'], metadata_path)
    if eval_type == 'ijbc_custom':
        return E.compute_metric_ijbc_custom(embeddings, aux['index'], metadata_path, num_gpus=num_gpus)
    if eval_type == 'custom_verification4':
        return E.compute_metric_type4(embeddings, aux['labels'], num_gpus=num_gpus)
    raise ValueError(eval_type)


def result_row(name, eval_type, metrics):
    """按评估类型取核心展示字段 (完整 dict 另存 JSON)。"""
    row = {}
    if eval_type == 'verification':
        row['acc'] = round(metrics.get('acc', float('nan')), 2)
    elif eval_type == 'tinyface':
        for k in ('rank-1', 'rank-5', 'rank-20'):
            if k in metrics:
                row[k] = round(float(metrics[k]), 2)
    elif eval_type == 'ijbc_custom':
        for k, v in metrics.items():
            if 'tpr' in k or 'tpir' in k:
                row[k] = round(float(v), 2)
    else:  # custom_verification4
        for k in ('tpir_at_far_1e-05', 'tpir_at_far_1e-06', 'tpir_at_far_1e-08', 'tpir_at_far_1e-10'):
            if k in metrics:
                row[k] = round(float(metrics[k]), 2)
    return row
