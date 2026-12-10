"""训练提速的三个开关 (2026-11-28 落地; 基准、原型与逐项对照的脚本在 /root/zhaokj/gpu_speed/).

只改"怎么跑", 不改训练的数学:
  compile_backbone()   骨干冻结 (s1/s3) 时整网 torch.compile; 骨干参与训练 (s2/s4) 时按分辨率层段分别编译.
                       整网编译把反向压成一整块, 所有梯度同时就绪, DDP 的梯度同步只能等反向结束再做
                       (实测七卡约 29 ms/步、八卡约 57 ms/步); 分段后深层梯度先就绪, 同步与反向重叠
                       (八卡 s4 骨干一步 153 -> 110 ms). 只换 forward, 模块结构与 state_dict 键名都不变.
  pin_rank_cpus()      骨干参与训练的阶段, 把本 rank 进程绑到"自己显卡所在 NUMA 节点的一个物理核", 取图子进程
                       避开各 rank 预留的核 (经环境变量 TRAIN_WORKER_CPUS 交给 fabric/sampler.py 的 worker_init_fn).
                       否则取图子进程会抢 CPU, 拖慢主进程给 GPU 下发指令 (实测 s4 每步多 16~42 ms).
                       必须在取图子进程和编译线程创建之前调用 (它们要到第一次迭代 / 第一次前向才创建).
  release_cpus_for_child() / repin_after_child()
                       拉起外部评估子进程前临时放开 CPU 亲和 (子进程继承本进程的亲和, 否则评估进程连同它的
                       取图子进程都被挤在一个核上), 评估返回后恢复.
开关 (环境变量, 默认即上述行为):
  TRAIN_BACKBONE_COMPILE = auto | whole | chunked | eager
  TRAIN_PIN_CPU          = auto | 0 | 1
"""
import os
import subprocess
import types

import torch

_CPUS_AT_IMPORT = sorted(os.sched_getaffinity(0))   # 进程启动时的 CPU 亲和 (全部核). Lightning 在 fabric.setup (初始化分布式)
                                                    # 时会把本进程限制到显卡所在的 NUMA 节点, 所以取图子进程可用的核要按这里的
                                                    # 全集来算; 本进程自己绑核前的亲和 (_ALLOWED_CPUS) 才是评估子进程该继承的
_ALLOWED_CPUS = None        # 绑核前本进程的 CPU 亲和
_PINNED_CPUS = None         # 绑核后本 rank 用的逻辑 CPU; None = 没绑


def _run_units(modules, x):
    for m in modules:
        x = m(x)
    return x


def compile_backbone(model, trainable):
    """返回用于训练的骨干: 冻结时整网编译, 参与训练时分段编译 (只换 forward)."""
    mode = (os.environ.get('TRAIN_BACKBONE_COMPILE', 'auto').strip().lower() or 'auto')
    if mode == 'auto':
        mode = 'chunked' if trainable else 'whole'
    if mode == 'eager':
        print('[speed] backbone: channels_last, no torch.compile')
        return model
    if mode == 'whole':
        print('[speed] backbone: torch.compile on the whole model')
        return torch.compile(model, dynamic=False)

    body = model.net.body                               # nn.Sequential, 各层段 = BasicBlockIR/BottleneckIR
    units = list(body)
    # 每个分辨率层段的第一块带卷积捷径 (shortcut_layer 是 Sequential), 以它为层段边界; ir18/50/100/152/200 通用
    cuts = [0] + [i for i, u in enumerate(units) if i > 0 and isinstance(getattr(u, 'shortcut_layer', None), torch.nn.Sequential)] + [len(units)]
    chunks = [units[a:b] for a, b in zip(cuts, cuts[1:])]
    funcs = [torch.compile((lambda mods, x: _run_units(mods, x)), dynamic=False) for _ in chunks]

    def body_forward(self, x):
        for f, mods in zip(funcs, chunks):
            x = f(mods, x)
        return x
    body.forward = types.MethodType(body_forward, body)
    for name in ('input_layer', 'output_layer'):
        mod = getattr(model.net, name, None)
        if isinstance(mod, torch.nn.Module):
            mod.forward = torch.compile(mod.forward, dynamic=False)
    print('[speed] backbone: torch.compile per stage, body units %s + input_layer + output_layer' % (
        ['%d-%d' % (a, b - 1) for a, b in zip(cuts, cuts[1:])],))
    return model


def _gpu_cpu_plan():
    """从 `nvidia-smi topo -m` 读每块显卡的 CPU 亲和列 (如 0-15,64-79): 同一 NUMA 节点上的第 i 块显卡用该节点第 i 个物理核
    (两个逻辑 CPU). 返回 {物理显卡号: {逻辑 CPU}}; 读不到或格式不对时返回 {}."""
    try:
        out = subprocess.run(['nvidia-smi', 'topo', '-m'], capture_output=True, text=True, timeout=30).stdout
    except Exception as error:
        print('[speed] nvidia-smi topo -m failed, CPU pinning skipped: %r' % (error,))
        return {}
    groups = {}
    for line in out.splitlines():
        fields = [x.strip() for x in line.split('\t') if x.strip()]
        if fields and fields[0].startswith('GPU') and len(fields) >= 3 and '-' in fields[-3]:
            groups.setdefault(fields[-3], []).append(int(fields[0][3:]))
    plan = {}
    for affinity, gpus in groups.items():
        ranges = [[int(v) for v in r.split('-')] for r in affinity.split(',')]
        lo, hi = ranges[0][0], ranges[0][-1]
        siblings = []
        for r in ranges[1:]:
            siblings += list(range(r[0], r[-1] + 1))
        for i, gpu in enumerate(sorted(gpus)):
            cpus = {lo + i}
            if len(siblings) == hi - lo + 1:
                cpus.add(siblings[i])
            plan[gpu] = cpus
    return plan


def _physical_gpu(local_rank):
    spec = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').strip()
    if spec and spec.lower() not in ('all', 'none', 'void'):
        try:
            return int(spec.split(',')[local_rank])
        except (ValueError, IndexError):
            return local_rank
    return local_rank


def pin_rank_cpus(local_rank):
    """把本 rank 进程 (以及之后由它创建的线程) 绑到一个物理核, 并让取图子进程避开所有 rank 预留的核. 成功返回 True."""
    global _ALLOWED_CPUS, _PINNED_CPUS
    current = sorted(os.sched_getaffinity(0))
    if _ALLOWED_CPUS is None:
        _ALLOWED_CPUS = current
    plan = _gpu_cpu_plan()
    if not plan:
        return False
    mine = plan.get(_physical_gpu(local_rank))
    if not mine or not set(mine) <= set(current):
        print('[speed] CPU pinning skipped: no usable CPU for this rank in %s' % (plan,))
        return False
    reserved = set().union(*plan.values())
    # 取图子进程沿用原来的做法放开到全部核 (跨 NUMA 节点), 只是避开各 rank 预留的核; 与提速研究里的仿真是同一配置
    for_workers = _CPUS_AT_IMPORT if len(_CPUS_AT_IMPORT) >= len(current) else current
    workers = [c for c in for_workers if c not in reserved]
    if len(workers) < 16:
        print('[speed] CPU pinning skipped: only %d CPUs would remain for the data workers' % len(workers))
        return False
    # 取图子进程 fork 时带上这个环境变量, fabric/sampler.py 的 worker_init_fn 据此设亲和
    os.environ['TRAIN_WORKER_CPUS'] = ','.join(str(c) for c in workers)
    os.sched_setaffinity(0, sorted(mine))
    _PINNED_CPUS = sorted(mine)
    print('[speed] CPU pinning: rank %d (physical GPU %d) on logical CPUs %s; data workers use %d logical CPUs outside the reserved ones' % (
        local_rank, _physical_gpu(local_rank), _PINNED_CPUS, len(workers)))
    return True


def release_cpus_for_child():
    """子进程在 fork 那一刻继承调用线程的 CPU 亲和: 拉起外部评估前把本线程放回全部 CPU."""
    if _PINNED_CPUS is None or _ALLOWED_CPUS is None:
        return
    os.sched_setaffinity(0, _ALLOWED_CPUS)


def repin_after_child():
    if _PINNED_CPUS is not None:
        os.sched_setaffinity(0, _PINNED_CPUS)
