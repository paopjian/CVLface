import pyrootutils
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=["__root__.txt"],
    pythonpath=True,
    dotenv=True,
)
import os, sys
import json

sys.path.append(os.path.join(root))
import numpy as np

import pandas as pd
import torch
import config
from config import Config
from models import get_model
from classifiers import get_classifier
from aligners import get_aligner
from losses import get_margin_loss
from dataset import get_train_dataset, visualize_dataset, set_epoch
from evaluations import get_evaluator_by_name
from general_utils import random_utils, os_utils
from optims.optims import make_optimizer, make_qgface_optimizers
from lightning.fabric.loggers import CSVLogger
from lightning.pytorch.loggers import WandbLogger
from optims.lr_scheduler import make_scheduler, scheduler_step, get_last_lr
from pipelines import pipeline_from_config, pipeline_from_name
import omegaconf
import lovely_tensors as lt
lt.monkey_patch()
from tqdm import tqdm
from evaluations import IsBestTracker, summary
from evaluations import run_combined_evaluations_distributed
import time
import mlflow
from lightning.fabric import Fabric
from lightning.fabric.strategies import DDPStrategy
import datetime
from pefts import apply_peft
from general_utils.dist_utils import verify_ddp_weights_equal
from functools import partial
from fabric.fabric import setup_dataloader_from_dataset
import threading, queue
import gc
from contextlib import nullcontext

from external_torch_eval import run_external_torch_eval
from train_speed_utils import compile_backbone, pin_rank_cpus, release_cpus_for_child, repin_after_child

# MLflow 异步写入线程 (避免 SQLite I/O 阻塞训练循环)
_mlflow_queue = queue.Queue()
# rank0 主线程 start_run 后回填 run_id; 写线程用它显式绑定 run。
# MLflow 的 active-run 是线程局部的, 写线程不绑定就会自建游离 run,
# 历史库里所有指标因此落在 capable-pug-* 而非正式命名 run (2026-11-01 发现)
_mlflow_run_id = None

def _mlflow_writer():
    started = False
    while True:
        item = _mlflow_queue.get()
        if item is None:
            break
        metrics, step = item
        if not started and _mlflow_run_id is not None:
            try:
                mlflow.start_run(run_id=_mlflow_run_id)  # 本线程绑定已有 run
                started = True
            except Exception:
                pass
        try:
            mlflow.log_metrics(metrics, step=step)
        except Exception:
            pass

_mlflow_thread = threading.Thread(target=_mlflow_writer, daemon=True)
_mlflow_thread.start()


# ---- LAE (Local Anchor Embedding, models/iresnet/lae.py) 的训练钩子 ----
# 只在模型配置带 lae 段时生效 (models=iresnet/configs/v1_ir101_lae.yaml); 其余配置下这些函数都是空操作,
# 训练路径与改动前逐元素相同.
_LAE_RAW = None      # IResNetModel 本体 (剥掉 DDP / torch.compile 包装后); None = 本 run 不带 LAE


def _raw_module(module):
    """剥掉 torch.compile (_orig_mod) 与 DDP (module) 的包装. 包装层与本体共用同一份参数和 buffer."""
    current = module
    for _ in range(8):
        inner = getattr(current, '_orig_mod', None)
        if inner is None:
            inner = getattr(current, 'module', None)
        if inner is None or inner is current:
            break
        current = inner
    return current


def lae_bind(model):
    """训练开始前调用一次 (各 rank 都要调). 返回 True 表示本 run 带 LAE."""
    global _LAE_RAW
    raw = _raw_module(model)
    _LAE_RAW = raw if getattr(raw, 'lae', None) is not None else None
    return _LAE_RAW is not None


def lae_set_epoch(epoch):
    """每轮开始时按 lae 段的日程改写 lambda / gamma 两个 buffer (各 rank 各算一次, 值相同)."""
    if _LAE_RAW is not None:
        _LAE_RAW.lae_set_epoch(epoch)
        _LAE_RAW._probe_epoch = int(epoch)      # 仅供梯度占比诊断打印


def lae_add_entropy(loss):
    """总损失 = 原损失 - gamma * 注意力熵 (论文 3.4 的熵正则). 不带 LAE 时原样返回."""
    if _LAE_RAW is None:
        return loss
    entropy = _LAE_RAW.lae_entropy()
    if entropy is None:
        return loss
    return loss - _LAE_RAW.lae_gamma.to(loss.dtype) * entropy.to(loss.dtype)


def lae_clear():
    """外部评估前丢掉上一批的统计量."""
    if _LAE_RAW is not None:
        _LAE_RAW.lae_clear()


def lae_log_dict():
    """写日志用的 LAE 统计量 (python float). 不带 LAE 时返回空字典."""
    if _LAE_RAW is None or _LAE_RAW.last_lae_stats is None:
        return {}
    out = {
        'train/lae_lambda': _LAE_RAW.lae_lambda.detach().float().item(),
        'train/lae_gamma': _LAE_RAW.lae_gamma.detach().float().item(),
    }
    for key, value in _LAE_RAW.last_lae_stats.items():
        out['train/lae_' + key] = value.float().item()
    return out


def _grad_norms_by_group(module):
    """梯度 L2 范数, 分"骨干"与"LAE 参数"两组."""
    sq_net = sq_lae = 0.0
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        value = p.grad.detach().float().pow(2).sum().item()
        if 'lae.' in name:
            sq_lae += value
        else:
            sq_net += value
    return sq_net ** 0.5, sq_lae ** 0.5


def lae_grad_probe(fabric, train_pipeline, batch, model, optimizer, batch_idx):
    """诊断 (环境变量 LAE_GRAD_PROBE=<逗号分隔的 batch 序号>, 只在冒烟里用): 在真实批次上分别量"原损失"和
    "熵正则项"对骨干与 LAE 参数的梯度范数. 损失数值不代表梯度大小 (GIF 首跑的教训), 正式训练前必须看一眼
    熵项占多大. 做法是三次前向: 第 1 次只反传原损失, 第 2 次只反传熵正则项 (这两次都包在 no_backward_sync 里,
    不做 DDP 归约, 量的是本卡的局部梯度), 第 3 次的损失交给主循环照常做完整的反向与更新. 不能用
    retain_graph 复用同一次前向 —— 编译过的反向不支持; 熵和原损失共用骨干的计算图, 反传过一次就释放了."""
    with fabric.no_backward_sync(model, enabled=True):
        optimizer.zero_grad(set_to_none=True)
        fabric.backward(train_pipeline(batch))
        main_net, main_lae = _grad_norms_by_group(model)
        optimizer.zero_grad(set_to_none=True)
        train_pipeline(batch)
        fabric.backward(-_LAE_RAW.lae_gamma * _LAE_RAW.lae_entropy())
        ent_net, ent_lae = _grad_norms_by_group(model)
    optimizer.zero_grad(set_to_none=True)
    if fabric.local_rank == 0:
        print('[lae-probe] epoch %d batch %d | lambda %.4f gamma %.5f | 原损失梯度: 骨干 %.4f LAE %.4f | '
              '熵正则项梯度: 骨干 %.6f LAE %.6f | 熵项/原损失: 骨干 %.3f LAE %.3f' % (
                  _LAE_RAW._probe_epoch, batch_idx, _LAE_RAW.lae_lambda.item(), _LAE_RAW.lae_gamma.item(),
                  main_net, main_lae, ent_net, ent_lae,
                  ent_net / max(main_net, 1e-12), ent_lae / max(main_lae, 1e-12)))
    return train_pipeline(batch)


def get_norm(module):
    """计算模块梯度的 L2 norm (GPU 上累积, 只一次 sync)."""
    params = [p for p in module.parameters() if p.grad is not None]
    if not params:
        return 0.0
    # 利用 clip_grad_norm_ 的 fused multi-tensor kernel, max_norm=inf 不做裁剪
    return torch.nn.utils.clip_grad_norm_(params, max_norm=float('inf')).item()
    
def compute_update_ratio(module, param_cache):
    if module is None or len(param_cache) == 0:
        return 0.0
    device = next(module.parameters()).device
    total_delta_sq = torch.zeros(1, device=device)
    total_param_sq = torch.zeros(1, device=device)
    for name, p in module.named_parameters():
        if name in param_cache:
            delta = p.data - param_cache[name]
            total_delta_sq += delta.norm(2) ** 2
            total_param_sq += param_cache[name].norm(2) ** 2
    if total_param_sq.item() > 0:
        return (total_delta_sq.sqrt() / total_param_sq.sqrt()).item()
    else:
        return 0.0

def log_classifier(classifier, log_dict):
    if classifier is not None and hasattr(classifier, 'partial_fc') and hasattr(classifier.partial_fc, 'batch_mean') and hasattr(classifier.partial_fc, 'batch_std'): 
        try:
            mean_t = classifier.partial_fc.batch_mean.detach().float()
            std_t = classifier.partial_fc.batch_std.detach().float()
            
            # 确保张量是标量
            if mean_t.numel() > 1:
                mean_t = mean_t.mean()
            if std_t.numel() > 1:
                std_t = std_t.mean()
                
            # 直接记录全局的batch_mean和batch_std
            log_dict['train/adaface_batch_mean'] = float(mean_t.item())
            log_dict['train/adaface_batch_std'] = float(std_t.item())

        except Exception as e:
            print(f"Error occurred while processing classifier statistics: {e}")
    # OHEM 统计: train/loss 开 OHEM 后只聚合困难样本(不可与基线直接比),
    # ohem_loss_all 是同批全样本均值, 可跨 run 对比; kept/batch 为保留比例
    if classifier is not None and hasattr(classifier, 'partial_fc'):
        ce = getattr(classifier.partial_fc, 'dist_cross_entropy', None)
        if ce is not None and getattr(ce, 'last_stats', None) is not None:
            try:
                s = ce.last_stats
                log_dict['train/ohem_loss_all'] = float(s[0].item())
                log_dict['train/ohem_loss_kept'] = float(s[1].item())
                log_dict['train/ohem_kept'] = float(s[2].item())
                log_dict['train/ohem_batch'] = float(s[3].item())
                log_dict['train/ohem_ratio_eff'] = float(ce.last_ratio_eff)
            except Exception as e:
                print(f"Error occurred while processing ohem statistics: {e}")
    return log_dict

# 添加用于早停的类
class EarlyStoppingMonitor:
    def __init__(self, patience=5):
        self.patience = patience  # 连续多少个epoch没有改进后停止
        self.best_metric = -float('inf')  # 对于准确率等指标，初始值设为负无穷
        self.no_improvement_count = 0
    
    def update(self, metric):
        """更新指标并检查是否需要早停"""
        if metric > self.best_metric:
            self.best_metric = metric
            self.no_improvement_count = 0
            return False
        else:
            self.no_improvement_count += 1
            # 如果连续patience个epoch没有改进，返回True表示需要早停
            print(f'EarlyStoppingMonitor: metric={metric:.4f}, best_metric={self.best_metric:.4f}, no_improvement_count={self.no_improvement_count}/{self.patience}')
            return self.no_improvement_count >= self.patience

class MetricImprovementMonitor:
    """监控特定指标是否在连续N个epoch内有足够的改进，否则触发早停"""
    def __init__(self, metric_name, patience=5, min_improvement=0.01, mode='max', relative=True):
        """
        Args:
            metric_name: 要监控的指标名称
            patience: 连续多少个epoch没有足够改进后触发早停
            min_improvement: 最小改进量（relative=True时为比例，relative=False时为绝对值）
            mode: 'max' 表示指标越大越好, 'min' 表示指标越小越好
            relative: True表示min_improvement是相对比例（如0.01=1%），False表示绝对值
        """
        self.metric_name = metric_name
        self.patience = patience
        self.min_improvement = min_improvement
        self.mode = mode
        self.relative = relative
        self.best_value = None
        self.no_improvement_count = 0

    def update(self, value):
        """
        更新指标值并检查是否需要早停
        Returns:
            should_stop: 是否应该停止训练
        """
        if self.best_value is None:
            self.best_value = value
            self.no_improvement_count = 0
            print(f"[{self.metric_name}] 初始值: {value:.4f}")
            return False

        # 计算改进量
        if self.relative:
            # 相对改进：相对于best的比例
            if self.mode == 'max':
                improved = value > self.best_value * (1 + self.min_improvement)
            else:
                improved = value < self.best_value * (1 - self.min_improvement)
        else:
            # 绝对改进
            if self.mode == 'max':
                improved = value > self.best_value + self.min_improvement
            else:
                improved = value < self.best_value - self.min_improvement

        if improved:
            old_best = self.best_value
            self.best_value = value
            self.no_improvement_count = 0
            print(f"[{self.metric_name}] 改进: {old_best:.4f} -> {value:.4f}")
        else:
            self.no_improvement_count += 1
            print(f"[{self.metric_name}] 无足够改进: 当前={value:.4f}, 最佳={self.best_value:.4f} ({self.no_improvement_count}/{self.patience})")

        if self.no_improvement_count >= self.patience:
            print(f"[{self.metric_name}] 早停触发: 连续{self.patience}个epoch无足够改进")
            return True
        return False

    def check(self, all_result):
        """从评估结果字典中提取指标并更新"""
        if self.metric_name not in all_result:
            print(f"Warning: Metric '{self.metric_name}' not found in results, keys: {list(all_result.keys())}")
            return False
        return self.update(all_result[self.metric_name])


def broadcast_should_stop(fabric, should_stop):
    """广播早停信号到所有 rank，确保 DDP 同步退出"""
    stop_tensor = torch.tensor(int(should_stop), device=fabric.device)
    fabric.broadcast(stop_tensor, src=0)
    return stop_tensor.item()

def _disable_thp_for_process():
    """进程级 THP 防护: 大 RSS 进程的 THP 缺页在内存碎片化时触发内核同步 direct
    compaction, 吞吐从 GB/s 掉到 10~100MB/s, 表现为评估期间全 GPU 空转的"死窗口"
    (7 卡机 2026-09-23 A/B 验证根因; 机器级修复见 /etc/tmpfiles.d/thp-defrag.conf,
    本函数不依赖机器 sysfs 配置, 随 fork 继承)。CVLFACE_DISABLE_THP=0 可关闭。
    """
    if os.environ.get('CVLFACE_DISABLE_THP', '1') == '0':
        print('CVLFACE_DISABLE_THP=0, 跳过进程级 THP disable')
        return
    import ctypes
    PR_SET_THP_DISABLE = 41
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(PR_SET_THP_DISABLE, 0, 0, 0, 0) != 0:
        print(f'PR_SET_THP_DISABLE 失败 (errno={ctypes.get_errno()}), 继续运行')
    else:
        print('PR_SET_THP_DISABLE 已生效 (本进程禁用 THP 缺页)')


def resolve_wandb_run(resume_dir, prefix, override_id=''):
    """断点续训时重连之前的 wandb run, 避免每次重启新建 run。

    id 解析优先级: CLI 显式指定 > resume checkpoint 的 config.yaml 里存的
    trainers.wandb_run_id > 原始 run 目录 wandb/latest-run 的目录名解析
    (run-<时间戳>-<id>) > 按 prefix+时间戳新生成。
    返回 (run_id, run_name); run_name 取原始 output_dir 名, 保持面板显示稳定。
    """
    run_id = override_id or None
    run_name = None
    if resume_dir and not run_id:
        saved_cfg_path = os.path.join(resume_dir, 'config.yaml')
        if os.path.isfile(saved_cfg_path):
            try:
                saved = omegaconf.OmegaConf.load(saved_cfg_path)
                run_id = omegaconf.OmegaConf.select(saved, 'trainers.wandb_run_id') or None
                prev_out = omegaconf.OmegaConf.select(saved, 'trainers.output_dir')
                if prev_out:
                    prev_out = str(prev_out)
                    run_name = os.path.basename(prev_out)
                    if not run_id and os.path.exists(os.path.join(prev_out, 'wandb', 'latest-run')):
                        cand = os.path.basename(os.path.realpath(
                            os.path.join(prev_out, 'wandb', 'latest-run'))).split('-')[-1]
                        if len(cand) == 8:
                            run_id = cand
            except Exception as error:
                print(f'wandb run id 恢复失败 (忽略, 将新建 run): {error}')
    if not run_id:
        run_id = f"{prefix}_{datetime.datetime.now().strftime('%m%d_%H%M%S')}"
    return run_id, run_name


if __name__ == '__main__':
    _disable_thp_for_process()
    cfg: Config = config.init(root)
    # print(f"cfg:{cfg}")
    torch.set_float32_matmul_precision(cfg.trainers.float32_matmul_precision)
    torch.backends.cudnn.benchmark = True
    # print('matmul precision', cfg.trainers.float32_matmul_precision)
    # print('precision', cfg.trainers.precision)

    random_utils.setup_seed(seed=cfg.trainers.seed, cuda_deterministic=False)

    loggers = []
    csv_logger = CSVLogger(root_dir=cfg.trainers.output_dir, flush_logs_every_n_steps=1)
    loggers.append(csv_logger)
    if cfg.trainers.using_wandb:
        # WandbLogger 内部固定 resume="allow": id 命中已有 run 则续写, 否则以该 id 新建
        wandb_run_id, wandb_run_name = resolve_wandb_run(
            cfg.trainers.resume, cfg.trainers.prefix, cfg.trainers.wandb_run_id)
        cfg.trainers.wandb_run_id = wandb_run_id  # 随每 epoch checkpoint 的 config.yaml 落盘, 供下次续训重连
        wandb_logger = WandbLogger(project=cfg.trainers.task, save_dir=cfg.trainers.output_dir,
                                   name=wandb_run_name or os.path.basename(cfg.trainers.output_dir),
                                   id=wandb_run_id,
                                   log_model=False)
        loggers.append(wandb_logger)
        print(f'wandb run: id={wandb_run_id} '
              f'name={wandb_run_name or os.path.basename(cfg.trainers.output_dir)} (resume=allow)')

    # grad_max_norm?
    nccl_timeout_min = getattr(cfg.trainers, 'timeout_minutes', 120)
    ddp_strategy = DDPStrategy(timeout=datetime.timedelta(minutes=nccl_timeout_min))
    fabric = Fabric(precision=cfg.trainers.precision,
                    loggers=loggers,
                    accelerator="auto",
                    strategy=ddp_strategy,
                    devices=cfg.trainers.num_gpu)
    
    
    fabric.seed_everything(cfg.trainers.seed)
    if cfg.trainers.num_gpu == 1:
        fabric.launch()
    fabric.setup_dataloader_from_dataset = partial(setup_dataloader_from_dataset, fabric=fabric, seed=cfg.trainers.seed)

    cfg.trainers.local_rank = fabric.local_rank
    cfg.trainers.world_size = fabric.world_size
    # Bind each worker before constructing CUDA-backed objects. This avoids
    # creating idle CUDA contexts on GPU 0 in non-zero ranks.
    if torch.cuda.is_available():
        torch.cuda.set_device(fabric.local_rank)
    # print = fabric.print

    # MLflow: 仅 rank 0 启动 run 并记录超参数 (离线 SQLite, 无需启动服务)
    if fabric.local_rank == 0:
        mlflow_db_path = os.path.join(cfg.trainers.output_dir, "mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
        mlflow.set_experiment(cfg.trainers.task)
        mlflow_run = mlflow.start_run(run_name=os.path.basename(cfg.trainers.output_dir))
        _mlflow_run_id = mlflow_run.info.run_id  # 写线程复用, 避免游离 run
        mlflow_params = {
            "model": cfg.models.yaml_path,
            "loss": cfg.losses.name if hasattr(cfg.losses, 'name') else str(cfg.losses),
            "optimizer": cfg.optims.optimizer,
            "lr": cfg.optims.lr,
            "batch_size": cfg.trainers.batch_size,
            "num_gpu": cfg.trainers.num_gpu,
            "precision": cfg.trainers.precision,
            "dataset": cfg.dataset.rec if hasattr(cfg.dataset, 'rec') else str(cfg.dataset),
            "peft": cfg.pefts.method if hasattr(cfg.pefts, 'method') else "none",
            "num_epoch": cfg.optims.num_epoch,
        }
        mlflow.log_params(mlflow_params)

    # get model
    model = get_model(cfg.models, cfg.trainers.task)

    train_transform = model.make_train_transform()
    test_transform = model.make_test_transform()

    # get dataloader
    dataset, label_mapping = get_train_dataset(cfg.dataset, train_transform, cfg.data_augs, local_rank=cfg.trainers.local_rank)
    dataloader = fabric.setup_dataloader_from_dataset(dataset=dataset,
                                                      is_train=True,
                                                      batch_size=cfg.trainers.batch_size,
                                                      num_workers=cfg.trainers.num_workers)
    cfg.trainers.total_batch_size = cfg.trainers.batch_size * cfg.trainers.world_size
    batch_length = len(dataloader.dataset) // cfg.trainers.total_batch_size
    batch_length = batch_length if cfg.trainers.limit_num_batch <= 0 else cfg.trainers.limit_num_batch
    cfg.trainers.warmup_step = batch_length * cfg.optims.warmup_epoch
    cfg.trainers.total_step = batch_length * cfg.optims.num_epoch
    if fabric.local_rank == 0:
        visualize_dataset(dataloader, os.path.join(cfg.trainers.output_dir, 'train_data.png'))


    # get classifier
    margin_loss_fn = get_margin_loss(cfg.losses)

    extra_classes = 0
    classifier = get_classifier(cfg.classifiers,
                                margin_loss_fn=margin_loss_fn,
                                model_cfg=cfg.models,
                                num_classes=cfg.dataset.num_classes+extra_classes,
                                rank=fabric.local_rank,
                                world_size=fabric.world_size)

    # get aligner
    aligner = get_aligner(cfg.aligners)

    # apply peft if needed
    model, classifier = apply_peft(cfg.pefts, model=model, classifier=classifier, data_cfg=cfg.dataset, label_mapping=label_mapping)
    # channels_last 加速卷积；QGFace 两路图像由同一个编码器统一处理
    model = model.to(memory_format=torch.channels_last)
    # torch.compile (在DDP包装前compile): 骨干冻结 (s1/s3) 时整网编译; 骨干参与训练 (s2/s4) 时按层段分别编译,
    # 否则所有梯度同时就绪, DDP 的梯度同步无法与反向重叠 (2026-11-28 实测, 见 train_speed_utils.py)
    backbone_trainable = model.has_trainable_params()
    model = compile_backbone(model, trainable=backbone_trainable)
    if backbone_trainable and os.environ.get('TRAIN_PIN_CPU', 'auto').strip().lower() not in ('0', 'false', 'no', 'off'):
        # 主进程绑核、取图子进程避开 (取图子进程抢 CPU 会拖慢主进程下发指令). 须在第一次迭代之前:
        # 取图子进程要到那时才 fork, 才能带上 TRAIN_WORKER_CPUS
        pin_rank_cpus(fabric.local_rank)

    # QGFace: backbone 与超大 PFC 分类器用独立优化器/裁剪预算, PFC 梯度不参与
    # backbone 的 grad clip (见 optims/optims.py: make_qgface_optimizers)
    is_qgface_pipeline = cfg.pipelines.name == 'TrainQGFacePipeline'
    model_optimizer = classifier_optimizer = None
    model_lr_scheduler = classifier_lr_scheduler = None
    optimizer = lr_scheduler = None
    if is_qgface_pipeline:
        if aligner.has_trainable_params():
            raise ValueError("TrainQGFacePipeline does not support a trainable aligner")
        model_optimizer, classifier_optimizer = make_qgface_optimizers(cfg, model, classifier)
        if model_optimizer is not None:
            model_lr_scheduler = make_scheduler(
                cfg,
                model_optimizer,
                base_lr=cfg.optims.lr,
                warmup_steps=cfg.trainers.warmup_step,
            )
        if classifier_optimizer is not None:
            classifier_lr_scheduler = make_scheduler(
                cfg,
                classifier_optimizer,
                base_lr=getattr(cfg.optims, 'classifier_lr', cfg.optims.lr),
                warmup_steps=getattr(cfg.trainers, 'classifier_warmup_step', cfg.trainers.warmup_step),
            )
    else:
        # get optimizer
        optimizer = make_optimizer(cfg, model, classifier, aligner)
        lr_scheduler = make_scheduler(cfg, optimizer)

    # prepare accelerator
    dummy_model = None
    if model.has_trainable_params():
        if is_qgface_pipeline:
            model, model_optimizer = fabric.setup(model, model_optimizer)
        else:
            model, optimizer = fabric.setup(model, optimizer)
    else:
        model = model.to(fabric.device)
        if is_qgface_pipeline:
            # 分类器单独训练阶段 (s1/s3): 分类器不走 DDP, 优化器直接挂到 fabric
            if classifier_optimizer is not None:
                classifier_optimizer = fabric.setup_optimizers(classifier_optimizer)
        else:
            dummy_model = torch.nn.Linear(1, 1).to(fabric.device)
            dummy_model, optimizer = fabric.setup(dummy_model, optimizer)
    if classifier is not None:
        if classifier.apply_ddp:
            classifier = fabric.setup(classifier)
        else:
            classifier = classifier.to(fabric.device)  # no ddp as it divides fc into multiple GPUs
    if is_qgface_pipeline and classifier_optimizer is not None and model.has_trainable_params():
        classifier_optimizer = fabric.setup_optimizers(classifier_optimizer)
    if aligner.has_trainable_params():
        aligner = fabric.setup(aligner)
    elif aligner is not None:
        aligner = aligner.to(fabric.device)


    verify_ddp_weights_equal(model)
    if classifier is not None and classifier.apply_ddp:
        # 只校验"整份复制到每张卡"的分类器(fc). 分片式分类器(partial_fc, apply_ddp=False)各卡
        # 持有的行本来就不同, 这项校验对它没有意义(全新训练时能过只是因为各卡同种子初始化);
        # 而且它会一次性分配 3 份整个分类器大小的显存: 149 万类 x K=3 时约 27 GB, 24G 的卡
        # 启动即 OOM(2026-11-28 train_rec_v4 冒烟实测, 80 万类的 train_rec_v2 是刚好擦边过).
        verify_ddp_weights_equal(classifier)

    # make train pipe (after accelerator setup)
    if is_qgface_pipeline:
        train_pipeline = pipeline_from_config(
            cfg.pipelines,
            model,
            classifier,
            aligner,
            model_optimizer=model_optimizer,
            classifier_optimizer=classifier_optimizer,
            model_lr_scheduler=model_lr_scheduler,
            classifier_lr_scheduler=classifier_lr_scheduler,
            fabric=fabric,
        )
    else:
        train_pipeline = pipeline_from_config(cfg.pipelines, model, classifier, aligner, optimizer, lr_scheduler)
    train_pipeline.integrity_check(dataloader.dataset)

    # LAE: 绑定骨干本体 (须在 compile / fabric.setup 之后, 各 rank 都要调); 配置不带 lae 段时返回 False
    lae_enabled = lae_bind(model)
    print('[lae] enabled=%s' % lae_enabled)
    
 
    # make inference pipe (after accelerator setup)
    eval_pipeline = pipeline_from_name(cfg.pipelines.eval_pipeline_name, model, aligner)
    eval_pipeline.integrity_check(dataloader.dataset.color_space)

    # External evaluation constructs evaluators in the child process.
    evaluators = []
    if not cfg.trainers.external_eval:
        for name, info in cfg.evaluations.per_epoch_evaluations.items():
            eval_data_path = os.path.join(cfg.evaluations.data_root, info.path)
            eval_type = info.evaluation_type
            eval_batch_size = info.batch_size * 4
            eval_num_workers = info.num_workers
            evaluator = get_evaluator_by_name(eval_type=eval_type, name=name, eval_data_path=eval_data_path,
                                              transform=eval_pipeline.make_test_transform(),
                                              fabric=fabric, batch_size=eval_batch_size, num_workers=eval_num_workers)
            evaluator.integrity_check(info.color_space, eval_pipeline.color_space)
            evaluator.config = info
            evaluators.append(evaluator)

    # copy project files
    if fabric.local_rank == 0:
        code_dir = os.path.dirname(os.path.abspath(__file__))
        os_utils.copy_project_files(code_dir, cfg.trainers.output_dir)
        omegaconf.OmegaConf.save(cfg, os.path.join(cfg.trainers.output_dir, 'config.yaml'))
        os.makedirs(os.path.join(cfg.trainers.output_dir, 'lightning_logs'), exist_ok=True)

    # train
    step = train_pipeline.step
    n_images_seen = train_pipeline.n_images_seen
    n_epochs = cfg.optims.num_epoch - train_pipeline.start_epoch
    print(f"start at {train_pipeline.start_epoch} and training for {n_epochs} epochs")
    is_best_tracker = IsBestTracker(fabric)
    
    # 初始化早停监视器
    # 早停开关 (2026-11-03): TRAIN_EARLY_STOP=0 时禁用全部早停 (patience 置 1e9,
    # 常规轮次内必不触发); 默认不设该变量保持原 patience=10 行为。
    # subcenter_ft2_260922 / qgface_subcenter_ft2_260922 战役要求固定轮次不早停。
    _es_patience = 10 ** 9 if os.environ.get('TRAIN_EARLY_STOP', '1') == '0' else 10
    early_stopping = EarlyStoppingMonitor(patience=_es_patience)

    # 基于改进幅度的早停监控器
    improvement_monitors = [
        # work_260922_34t/tpir_at_far_1e-10: 10个epoch没有提升0.5%则早停 (mode='max', 越大越好)
        MetricImprovementMonitor(metric_name='work_260922_34t/tpir_at_far_1e-10', patience=_es_patience, min_improvement=0.005, mode='max', relative=True),
    ]
    # train/mean_loss: 5个epoch没有降低0.1则早停 (mode='min', 绝对值)
    loss_improvement_monitor = MetricImprovementMonitor(metric_name='train/mean_loss', patience=_es_patience, min_improvement=0.1, mode='min', relative=False)
    
    
    # LAE 梯度占比诊断: LAE_GRAD_PROBE=100,280 (batch 序号, 每轮都量这两个位置); 正式训练不设
    lae_probe_steps = set()
    if _LAE_RAW is not None and optimizer is not None:
        lae_probe_steps = {int(x) for x in os.environ.get('LAE_GRAD_PROBE', '').split(',') if x.strip().isdigit()}

    tic = time.time()
    epoch = train_pipeline.start_epoch
    for epoch in range(train_pipeline.start_epoch, cfg.optims.num_epoch):
        epoch_start_time = time.time()
        epoch_loss_sum = torch.zeros(1, device=fabric.device, dtype=torch.float32)
        epoch_loss_count = 0
        param_cache_backbone = {}
        param_cache_classifier = {}
        
        # QGFace: 按 epoch 更新 contrast_weight 调度 (contrast_start_epoch 之后开启)
        if hasattr(train_pipeline, 'set_epoch'):
            train_pipeline.set_epoch(epoch)
        lae_set_epoch(epoch)      # LAE: 本轮的混合比例与熵正则系数
        train_pipeline.train()
        
        set_epoch(dataloader, epoch, cfg)
        batch_length = len(dataloader) if cfg.trainers.limit_num_batch <= 0 else cfg.trainers.limit_num_batch
        pbar = tqdm(total=batch_length, disable=fabric.local_rank != 0)
        if cfg.trainers.local_rank == 0:
            print('\nRun Name', os.path.basename(cfg.trainers.output_dir))
        for batch_idx, batch in enumerate(dataloader):

            if cfg.trainers.limit_num_batch > 0 and batch_idx >= cfg.trainers.limit_num_batch:
                break

            if cfg.trainers.mock_lr_run:
                loss = 0
            else:
                is_accumulating = batch_idx % cfg.trainers.gradient_acc != 0
                sync_module = (
                    model if model.has_trainable_params() else dummy_model
                ) if not is_qgface_pipeline else (
                    model if model.has_trainable_params() else None
                )
                sync_context = (
                    fabric.no_backward_sync(sync_module, enabled=is_accumulating)
                    if sync_module is not None
                    else nullcontext()
                )
                with sync_context:
                    with fabric.autocast():
                        loss = train_pipeline(batch)
                        if batch_idx in lae_probe_steps:
                            loss = lae_grad_probe(fabric, train_pipeline, batch, model, optimizer, batch_idx)
                        loss = lae_add_entropy(loss)      # LAE: 减去 gamma * 注意力熵; 不带 LAE 时不变
                        fabric.backward(loss)
                if not is_accumulating:
                    if batch_idx % 200 == 0:
                        # ========== 分别计算 backbone 和 classifier 的 grad_norm ==========
                        grad_norm_backbone = get_norm(model)
                        grad_norm_classifier = get_norm(classifier) if classifier is not None else 0.0

                        # ========== 缓存参数（分开缓存） ==========
                        param_cache_backbone = {
                            name: p.data.clone()
                            for name, p in model.named_parameters() if p.requires_grad
                        }
                        param_cache_classifier = {}
                        if classifier is not None:
                            param_cache_classifier = {
                                name: p.data.clone()
                                for name, p in classifier.named_parameters() if p.requires_grad
                            }
                    if is_qgface_pipeline:
                        # 双优化器独立 step + 独立裁剪预算 (PFC 梯度不稀释 backbone clip)
                        if model_optimizer is not None:
                            fabric.clip_gradients(model, model_optimizer, max_norm=cfg.optims.max_grad_norm)
                            model_optimizer.step()
                            model_optimizer.zero_grad(set_to_none=True)
                        if classifier_optimizer is not None:
                            fabric.clip_gradients(
                                classifier, classifier_optimizer,
                                max_norm=getattr(cfg.optims, 'classifier_max_grad_norm', cfg.optims.max_grad_norm),
                            )
                            classifier_optimizer.step()
                            classifier_optimizer.zero_grad(set_to_none=True)
                    else:
                        # 源代码的梯度裁剪
                        fabric.clip_gradients(model, optimizer, max_norm=cfg.optims.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

            if is_qgface_pipeline:
                if model_lr_scheduler is not None:
                    scheduler_step(model_lr_scheduler, step)
                if classifier_lr_scheduler is not None:
                    scheduler_step(classifier_lr_scheduler, step)
                last_lr = get_last_lr(model_optimizer) if model_optimizer is not None else (
                    get_last_lr(classifier_optimizer) if classifier_optimizer is not None else 0.0)
            else:
                scheduler_step(lr_scheduler, step)
                last_lr = get_last_lr(optimizer)
            
            # 记录loss (GPU上累积, 不触发sync)
            epoch_loss_sum.add_(loss.detach().float())
            epoch_loss_count += 1
            
            n_images_seen += cfg.trainers.total_batch_size
            step += 1

            if batch_idx % 200 == 0:
                # ========== 分别计算 update_ratio ==========
                update_ratio_backbone = compute_update_ratio(model, param_cache_backbone)
                update_ratio_classifier = compute_update_ratio(classifier, param_cache_classifier) if classifier is not None else 0.0

                log_dict = {}
                log_dict['epoch'] = epoch
                log_dict['step'] = step
                log_dict['n_images_seen'] = n_images_seen
                log_dict['train/loss'] = loss
                log_dict['train/lr'] = last_lr
                log_dict['trainer/global_step'] = step
                log_dict['trainer/epoch'] = epoch
                
                log_dict['train/mean_loss'] = (epoch_loss_sum / epoch_loss_count).item() if epoch_loss_count > 0 else 0.0
                log_dict['train/grad_norm_backbone']= grad_norm_backbone
                log_dict['train/grad_norm_classifier']= grad_norm_classifier
                log_dict['train/update_ratio_backbone']= update_ratio_backbone
                log_dict['train/update_ratio_classifier']= update_ratio_classifier
                
                log_dict = log_classifier(classifier, log_dict)
                # QGFace 分项指标 (classification_loss / contrastive_loss / quality_weight ...)
                if hasattr(train_pipeline, 'get_log_dict'):
                    log_dict.update(train_pipeline.get_log_dict())
                # LAE: lambda / gamma / 注意力熵 / 最大锚占比 / 两路特征的夹角与模长 (不带 LAE 时为空)
                log_dict.update(lae_log_dict())

                fabric.log_dict(log_dict, step=step)
                # MLflow 记录训练指标 (仅 rank 0, 异步写入)
                if fabric.local_rank == 0:
                    mlflow_metrics = {}
                    for k, v in log_dict.items():
                        if isinstance(v, torch.Tensor):
                            mlflow_metrics[k] = v.detach().cpu().item()
                        elif isinstance(v, (int, float)):
                            mlflow_metrics[k] = float(v)
                    _mlflow_queue.put((mlflow_metrics, step))

            speed = cfg.trainers.batch_size / (time.time() - tic)
            speed_total = speed * fabric.world_size
            if batch_idx % 10 == 0:
                # 每 10 batch 更新 pbar, 避免每 batch 都 format tensor (.item() sync)
                loss_val = loss.item()
                pbar.set_description(f"Epoch {epoch} | Step {step} | Batch {batch_idx} | Speed {speed_total:.0f} | LR {last_lr:.5f} | Loss {loss_val:.4f}")
            pbar.update(1)
            tic = time.time()
        
        # 每个epoch保存模型
        fabric.barrier()
        save_dir = os.path.join(
            cfg.dataset.model_save_dir,
            os.path.basename(cfg.trainers.output_dir),
            'checkpoints_every_epoch',
            f'epoch:{epoch}',
        )
        train_pipeline.save_pipelines_and_configs(save_dir, fabric, train_pipeline, cfg, epoch, step, n_images_seen)
        fabric.barrier()


        # 计算epoch平均损失
        avg_epoch_loss = (epoch_loss_sum / epoch_loss_count).item() if epoch_loss_count > 0 else float('inf')


        # validation (skip when only classifier is training — model embeddings unchanged)
        if cfg.evaluations.eval_every_n_epochs > 0 and model.has_trainable_params():
            print('Evaluation Started')
            eval_start_time = time.time()
            should_evaluate = (
                epoch % cfg.evaluations.eval_every_n_epochs == 0
                or epoch == (cfg.optims.num_epoch - 1)
                or epoch + 1 in cfg.optims.lr_milestones
            )
            all_result = {}
            if should_evaluate and cfg.trainers.external_eval:
                # Release epoch-local tensors before the child loads a second model copy.
                batch = None
                loss = None
                lae_clear()                 # LAE: 丢掉上一批的统计量
                param_cache_backbone.clear()
                param_cache_classifier.clear()
                gc.collect()
                with torch.cuda.device(fabric.device):
                    torch.cuda.empty_cache()
                fabric.barrier()
                # 评估子进程继承本进程的 CPU 亲和: 绑核的阶段先放开, 评估返回后恢复
                release_cpus_for_child()
                all_result = run_external_torch_eval(
                    fabric=fabric,
                    cfg=cfg,
                    checkpoint_dir=save_dir,
                    epoch=epoch,
                )
                repin_after_child()
            elif should_evaluate:
                # 每数据集计时: 定位评估耗时波动 (THP 死窗口曾随机落在不同数据集)
                eval_timings = {}
                for evaluator in evaluators:
                    if fabric.local_rank == 0:
                        print(f"Evaluating {evaluator.name}")
                    eval_t0 = time.time()
                    result = evaluator.evaluate(eval_pipeline, epoch=epoch, step=step, n_images_seen=n_images_seen)
                    eval_dt = time.time() - eval_t0
                    if fabric.local_rank == 0:
                        eval_timings[evaluator.name] = eval_dt
                        print(f"[eval-timing] {evaluator.name}: {eval_dt:.1f}s ({eval_dt/60:.2f} min)")
                    all_result.update({evaluator.name + "/" + k: v for k, v in result.items()})
                if fabric.local_rank == 0 and eval_timings:
                    os.makedirs(os.path.join(cfg.trainers.output_dir, 'result'), exist_ok=True)
                    with open(os.path.join(cfg.trainers.output_dir, f'result/eval_timing_{epoch}.json'),
                              'w', encoding='utf-8') as handle:
                        json.dump(eval_timings, handle, ensure_ascii=False, indent=2)
            eval_time = (time.time() - eval_start_time) / 60
            if fabric.local_rank == 0:
                print(f'Evaluation Time: {eval_time:.2f} mins')
            

            # Combined evaluations (合并多源评估)
            combined_config = None if cfg.trainers.external_eval else getattr(cfg.evaluations, 'combined_evaluations', None)
            if combined_config:
                evaluators_dict = {e.name: e for e in evaluators}
                combined_start = time.time()
                combined_result = run_combined_evaluations_distributed(
                    fabric, evaluators_dict, combined_config, epoch, step, n_images_seen
                )
                all_result.update(combined_result)
                if fabric.local_rank == 0:
                    print(f'合并评估完成，耗时: {(time.time() - combined_start) / 60:.2f} mins')

            if fabric.local_rank == 0:
                if all_result:
                    os.makedirs(os.path.join(cfg.trainers.output_dir, 'result'), exist_ok=True)
                    save_result = pd.DataFrame(pd.Series(all_result), columns=['val'])
                    save_result.to_csv(os.path.join(cfg.trainers.output_dir, f'result/eval_{epoch}_{step}.csv'))
                    mean, summary_dict = summary(save_result, epoch, step, n_images_seen)
                    fabric.log_dict(summary_dict)
                    # MLflow 记录评估指标
                    mlflow_eval = {k.replace("@", "_at_"): float(v) for k, v in summary_dict.items() if isinstance(v, (int, float))}
                    _mlflow_queue.put((mlflow_eval, step))
                    summary_result = pd.DataFrame(pd.Series(summary_dict), columns=['val'])
                    summary_result.to_csv(os.path.join(cfg.trainers.output_dir, f'result/eval_summary_{epoch}_{step}.csv'))
                else:
                    print('Skipped evaluation. So best is not updated')
                    mean = is_best_tracker.prev_best_metric
            else:
                mean = -1.0
            is_best_tracker.set_is_best(mean)
            if fabric.local_rank == 0:
                fabric.log_dict({'is_best': float(is_best_tracker.is_best())})
                print(f'Epoch {epoch} | Step {step} | Best {is_best_tracker.is_best()}')
                if all_result:
                    print(summary_result.round(2).to_markdown())

            # 检查是否需要早停（合并所有早停条件，统一广播）
            should_stop = False
            if fabric.local_rank == 0:
                # 1. loss 连续无改进
                if loss_improvement_monitor.update(avg_epoch_loss):
                    print(f"早停触发: train/mean_loss 连续{loss_improvement_monitor.patience}个epoch未降低{loss_improvement_monitor.min_improvement}")
                    should_stop = True
                # 2. summary mean 连续无提升
                if early_stopping.update(mean):
                    print(f"Early stopping triggered after {early_stopping.patience} epochs without improvement.")
                    should_stop = True
                # 3. 特定指标连续无足够改进
                if all_result:
                    for monitor in improvement_monitors:
                        if monitor.check(all_result):
                            print(f"早停触发: {monitor.metric_name} 连续{monitor.patience}个epoch无足够改进")
                            should_stop = True
            if broadcast_should_stop(fabric, should_stop):
                break

            # save model
            
            train_pipeline.save(fabric, train_pipeline, cfg, epoch, step, n_images_seen,
                                is_best=is_best_tracker.is_best())
            print('Evaluation Finished and Model Saved')

        epoch_time = (time.time() - epoch_start_time) / 60
        print(f'Epoch Time: {epoch_time:.2f} mins')

        torch.cuda.empty_cache()
    # load best model and do final eval
    is_best_path = os.path.join(cfg.trainers.output_dir, 'checkpoints', 'best')
    epoch = epoch + 1
    step = step + 1
    n_images_seen = n_images_seen + 1
    if os.path.exists(is_best_path) and cfg.trainers.skip_final_eval is False:
        fabric.barrier()
        time.sleep(fabric.local_rank * 5)  # prevent concurrent file access
        eval_pipeline.model.load_state_dict_from_path(os.path.join(is_best_path, 'model.pt'))
        print('Final Evaluation Started')

        # evaluation callbacks
        cfg.evaluations = config.load_yaml('final', directory='evaluations')
        evaluators = []
        for name, info in cfg.evaluations.per_epoch_evaluations.items():
            eval_data_path = os.path.join(cfg.evaluations.data_root, info.path)
            eval_type = info.evaluation_type
            eval_batch_size = info.batch_size
            eval_num_workers = info.num_workers
            evaluator = get_evaluator_by_name(eval_type=eval_type, name=name, eval_data_path=eval_data_path,
                                              transform=eval_pipeline.make_test_transform(),
                                              fabric=fabric, batch_size=eval_batch_size, num_workers=eval_num_workers)
            evaluator.integrity_check(info.color_space, eval_pipeline.color_space)
            evaluators.append(evaluator)


        all_result = {}
        for evaluator in evaluators:
            print(f"Evaluating {evaluator.name}")
            result = evaluator.evaluate(eval_pipeline, epoch=epoch, step=step, n_images_seen=n_images_seen)
            all_result.update({evaluator.name + "/" + k: v for k, v in result.items()})

        # Combined evaluations (合并多源评估)
        combined_config = getattr(cfg.evaluations, 'combined_evaluations', None)
        if combined_config:
            evaluators_dict = {e.name: e for e in evaluators}
            combined_start = time.time()
            combined_result = run_combined_evaluations_distributed(
                fabric, evaluators_dict, combined_config, epoch, step, n_images_seen
            )
            all_result.update(combined_result)
            if fabric.local_rank == 0:
                print(f'合并评估完成，耗时: {(time.time() - combined_start) / 60:.2f} mins')

        if fabric.local_rank == 0:
            os.makedirs(os.path.join(cfg.trainers.output_dir, 'result'), exist_ok=True)
            save_result = pd.DataFrame(pd.Series(all_result), columns=['val'])
            save_result.to_csv(os.path.join(cfg.trainers.output_dir, f'result/eval_best.csv'))
            mean, summary_dict = summary(save_result, epoch, step, n_images_seen)
            summary_dict = {k.replace('summary/', 'final/'): v for k, v in summary_dict.items()}
            # round to 2 decimal places
            summary_dict = {k: np.round(v, 2) for k, v in summary_dict.items()}
            fabric.log_dict(summary_dict)
            # MLflow 记录最终评估指标
            mlflow_final = {k.replace("@", "_at_"): float(v) for k, v in summary_dict.items() if isinstance(v, (int, float, np.floating))}
            _mlflow_queue.put((mlflow_final, step))
            pd.DataFrame(pd.Series(summary_dict), columns=['val']).to_csv(
                os.path.join(cfg.trainers.output_dir, f'result/eval_summary_best.csv'))
    else:
        print('Skip final evaluation')

    # close
    if fabric.local_rank == 0:
        # 等待 MLflow 异步队列写完再关闭
        _mlflow_queue.put(None)
        _mlflow_thread.join(timeout=30)
        mlflow.end_run()
        for logger in fabric.loggers:
            if hasattr(logger, 'experiment') and hasattr(logger.experiment, 'finish'):
                logger.experiment.finish()
    print('done')
