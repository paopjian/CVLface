import os
import re

import torch

from .verification_evaluator import VerificationEvaluator
from .ijbbc_evaluator import IJBBCEvaluator
from .tinyface_evaluator import TinyFaceEvaluator
from .custom_verification_evaluator import CustomVerificationEvaluator
from .custom_ijbbc_evaluator import CustomIJBCEvaluator
def get_evaluator_by_name(eval_type, name, eval_data_path, transform, fabric, batch_size, num_workers, decode='cv2'):

    assert os.path.isdir(eval_data_path), ('Evaluation Dataset does not exist. Check that cvlface/.env file is set correctly '
                                           'and the dataset is downloaded.')

    if eval_type == 'verification':
        return VerificationEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'ijbbc':
        return IJBBCEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'tinyface':
        return TinyFaceEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type == 'ijbc_custom':
        return CustomIJBCEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers)
    elif eval_type.startswith('custom_verification'):
        # 提取 custom_verification 后面的数字作为 type 参数
        if eval_type == 'custom_verification':
            type_param = None
        else:
            type_param = eval_type.replace('custom_verification', '')
        return CustomVerificationEvaluator(name, eval_data_path, transform, fabric, batch_size, num_workers, type=type_param, decode=decode)

    else:
        raise ValueError('Unknown evaluation type: %s' % eval_type)


def run_combined_evaluations(evaluators_dict, combined_config):
    """
    合并多个评估器的缓存特征，计算联合 TPIR 指标。
    仅在 rank 0 调用。

    Args:
        evaluators_dict: {name: evaluator} 评估器字典
        combined_config: 合并评估配置，如 {"work_0320": {"sources": ["work_0320_3t", "work_0320_glint"]}}

    Returns:
        dict: 合并后的评估结果，key 格式为 "combined_name/metric_name"
    """
    import numpy as np
    import time
    from .cluster_utils import get_sim_matrix_large_scale_v7
    from .custom_verification_evaluator import compute_tpir_from_hist

    all_combined_results = {}

    for combined_name, cfg in combined_config.items():
        sources = list(cfg.sources)

        # 检查所有源评估器是否都有缓存数据
        missing = [s for s in sources if s not in evaluators_dict
                   or not hasattr(evaluators_dict[s], 'cached_embeddings')
                   or evaluators_dict[s].cached_embeddings is None]
        if missing:
            print(f"跳过合并评估 '{combined_name}': 缺少源数据 {missing}")
            continue

        print(f"\n{'='*60}")
        print(f"开始合并评估: {combined_name} (sources: {sources})")
        print(f"{'='*60}")

        # 合并 embeddings 和 query_ids，使用 offset 防止 ID 冲突
        all_embeddings = []
        all_query_ids = []
        offset = 0
        for source_name in sources:
            evaluator = evaluators_dict[source_name]
            emb = evaluator.cached_embeddings
            ids = evaluator.cached_query_ids.copy()

            print(f"  {source_name}: {len(emb)} samples, "
                  f"{len(np.unique(ids))} classes, "
                  f"id range [{ids.min()}, {ids.max()}]")

            ids = ids + offset
            all_embeddings.append(emb)
            all_query_ids.append(ids)
            offset = int(ids.max()) + 1

        combined_embeddings = np.concatenate(all_embeddings, axis=0)
        combined_query_ids = np.concatenate(all_query_ids, axis=0)

        print(f"  合并后: {len(combined_embeddings)} samples, "
              f"{len(np.unique(combined_query_ids))} classes")

        # 计算合并评估
        start = time.time()
        target_fars = [1e-10, 1e-9, 1e-8, 1e-7, 1e-6]

        # 与 type4 评估器同口径: v7 CUDA fp16 双桶核, EVAL_NUM_GPUS 覆盖 GPU 数 (默认 8)
        eval_num_gpus = int(os.environ.get('EVAL_NUM_GPUS', '8'))
        pos_hist, neg_hist = get_sim_matrix_large_scale_v7(
            query_feats_list=combined_embeddings,
            query_ids=combined_query_ids,
            num_gpus=eval_num_gpus,
            block_size=16384,
            hist_bins=2000,
            hist_range=(-1.0, 1.0),
        )

        # hist_bins/hist_range 必须与上面的直方图一致, 否则阈值映射错位
        result, thresholds = compute_tpir_from_hist(
            pos_hist, neg_hist, hist_bins=2000, hist_range=(-1.0, 1.0),
            target_fars=target_fars
        )
        print(f"合并评估 '{combined_name}' 耗时: {time.time() - start:.2f} 秒")
        print(f"result: {result}")
        print(f"thresholds: {thresholds}")

        all_combined_results.update(
            {combined_name + "/" + k: v for k, v in result.items()}
        )

        # 清理合并数据
        del combined_embeddings, combined_query_ids

    # 清理源评估器缓存
    for evaluator in evaluators_dict.values():
        if hasattr(evaluator, 'cached_embeddings'):
            evaluator.cached_embeddings = None
            evaluator.cached_query_ids = None

    return all_combined_results


def run_combined_evaluations_distributed(
    fabric, evaluators_dict, combined_config, epoch, step, n_images_seen
):
    """Run combined GPU metrics without parking non-zero ranks in NCCL."""
    if not evaluators_dict:
        return {}
    coordinator = next(iter(evaluators_dict.values()))
    return coordinator.run_rank_zero_metric(
        lambda: run_combined_evaluations(evaluators_dict, combined_config),
        epoch,
        f"combined_{step}",
        n_images_seen,
    )




# ---- summary 指标自动提取 (work_261113, 2026-11-13) ----
# 不再维护手工 key 白名单: 评估结果里有什么数据集, summary 就自动带出什么指标,
# 新增评估数据集/新评估配置无需改本文件。
# 旧白名单的两类事故就此消除:
#   1) 新数据集 key 不在白名单 -> 走 fallback 全量均值, threshold 值 (0~1 的
#      相似度阈值) 混进 mean 污染 IsBestTracker 选优;
#   2) 每加一个数据集要手工补 10 行 key, 漏补即静默丢指标。
# 判定规则只看 key 最后一个 '/' 之后的指标名 (leaf):
#   精确保留: acc / auc / eer
#   前缀保留: rank-1/5/10/20 (检索指标)
#   包含保留: tpir_at_far_* / tpr_at_fpr_* (含 Norm:True_Det:True_ / all_ / 001_
#             等任意前缀形态, 故用包含而非前缀匹配)
#   排除: 含 thresh 的 (阈值不是性能, 但会单独记录进 summary 供溯源, 见
#         _is_threshold_metric) / std (十折散布) / 其它未知指标
_SUMMARY_LEAF_EXACT = {'acc', 'auc', 'eer'}
_SUMMARY_LEAF_TOKENS = ('tpir_at_far_', 'tpr_at_fpr_')

# ---- IJBC 规范口径标准化改名 (2026-11-17 用户定案, 保留历史标准化标注) ----
# 仅作用于 <数据集>/Norm:False_Det:True_tpr_at_fpr_<far> (真值对齐 + 纯 cosine +
# 检测框, 历史交付口径), tpr_at_fpr_<far> 改名 TPR@FPR<百分比>:
#   0.0001 -> TPR@FPR0.01  (历史标准化标注, 与旧白名单时代同名)
#   1e-05  -> TPR@FPR0.001 ; 1e-06 -> TPR@FPR0.0001 ; 0.001 -> TPR@FPR0.1
#   0.01   -> TPR@FPR1     ; 0.1   -> TPR@FPR10
# 改名是替换 (原长名键不再保留, 避免同一指标重复计入 mean); 其它口径
# (Norm:True / Det:False) 不改名。
_TPR_AT_FPR_PCT = {'0.1': '10', '0.01': '1', '0.001': '0.1', '0.0001': '0.01',
                   '1e-05': '0.001', '1e-06': '0.0001'}


def _rename_standardized(name):
    m = re.match(r'^(.*?)_?Norm:False_Det:True_tpr_at_fpr_([0-9eE.+-]+)$', str(name))
    if m:
        pct = _TPR_AT_FPR_PCT.get(m.group(2))
        if pct is not None:
            return f'{m.group(1)}_TPR@FPR{pct}'
    return str(name)


def _is_summary_metric(key):
    leaf = str(key).rsplit('/', 1)[-1].lower()
    if leaf in _SUMMARY_LEAF_EXACT or leaf.startswith('rank-'):
        return True
    if 'thresh' in leaf:
        return False
    return any(tok in leaf for tok in _SUMMARY_LEAF_TOKENS)


def _is_threshold_metric(key):
    """阈值键 (thresh_at_far_* / thresh_at_fpr_* / ..._thresh_at_fpr_*):
    溯源用——评估后可直接从 summary CSV / wandb 查到每个 FAR 档的判定阈值。"""
    leaf = str(key).rsplit('/', 1)[-1].lower()
    return 'thresh' in leaf


def _add_eval_mirror(summary_dict):
    """eval/ 镜像 (2026-11-17 用户需求): summary/ 下性能指标与 thresh 混排,
    wandb 面板里不易看。复制一份 eval/ 前缀 —— 过滤 eval/ 即得纯性能视图,
    阈值仍只在 summary/ 下溯源。纳入镜像的键:
      - 所有 tpir_at_far_* (含 ijbc_all_/ijbc_001_ 变体)
      - IJBC 规范口径标准化改名后的 TPR@FPR* (Norm:False_Det:True 全档, 含
        1e-5/1e-6 深档 —— 2026-11-17 用户补充要求)
    只是复制, mean/选优不受影响。原地修改并返回 summary_dict。"""
    for k in [k for k in list(summary_dict)
              if k.startswith('summary/') and ('tpir_at_far' in k or 'TPR@FPR' in k)]:
        summary_dict['eval/' + k[len('summary/'):]] = summary_dict[k]
    return summary_dict


def summary(save_result, epoch, step, n_images_seen):
    key_metrics_in_save_result = [k for k in save_result.index if _is_summary_metric(k)]
    # 阈值键随 summary 一起记录 (summary/<数据集>_thresh_*), 但不进 mean——
    # 阈值是 0~1 相似度刻度, 混进性能均值会污染 IsBestTracker 选优
    threshold_keys = [k for k in save_result.index
                      if _is_threshold_metric(k) and k not in key_metrics_in_save_result]
    if key_metrics_in_save_result:
        summary = save_result.loc[key_metrics_in_save_result]
        summary.index = ['summary/'+str(k).replace('/', '_') for k in summary.index]
        summary.index = [_rename_standardized(k) for k in summary.index]
        summary.index = [str(k).replace('_gt_aligned', '') for k in summary.index]
        mean = summary['val'].mean()

        summary_dict = summary['val'].to_dict()
        for k in threshold_keys:
            name = 'summary/' + str(k).replace('/', '_').replace('_gt_aligned', '')
            try:
                summary_dict[name] = float(save_result.loc[k, 'val'])
            except (TypeError, ValueError):
                summary_dict[name] = save_result.loc[k, 'val']
        # eval/ 镜像: 见 _add_eval_mirror 说明
        _add_eval_mirror(summary_dict)
        summary_dict['epoch'] = epoch
        summary_dict['step'] = step
        summary_dict['n_images_seen'] = n_images_seen
        summary_dict['trainer/global_step'] = step
        summary_dict['trainer/epoch'] = epoch

    else:
        # 兜底 (调试配置不产出任何已知指标时): 全量均值, 与旧行为一致
        mean = save_result['val'].mean()
        summary_dict = save_result['val'].to_dict()
        summary_dict['epoch'] = epoch
        summary_dict['step'] = step
        summary_dict['n_images_seen'] = n_images_seen
        summary_dict['trainer/global_step'] = step
        summary_dict['trainer/epoch'] = epoch
    return mean, summary_dict


class IsBestTracker():

    def __init__(self, fabric):
        self._is_best = True
        self.prev_best_metric = -1
        self.fabric = fabric


    def set_is_best(self, metric):
        # metric = self.fabric.broadcast(metric, 0)
        metric_tensor = torch.tensor(metric, device=self.fabric.device)
        self.fabric.barrier()
        self.fabric.broadcast(metric_tensor, 0)
        metric = metric_tensor.item()

        if metric > self.prev_best_metric:
            self.prev_best_metric = metric
            self._is_best = True
        else:
            self._is_best = False


    def is_best(self):
        return self._is_best
