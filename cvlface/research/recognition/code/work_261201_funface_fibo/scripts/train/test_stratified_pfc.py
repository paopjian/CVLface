#!/usr/bin/env python
"""分层 PFC (class_strata, 2026-12-07) 的 CPU 测试 (gloo, 不占显卡).

用法 (card8_2, 由 scripts/train/run_test_stratified.sh 带好环境来跑):
    python scripts/train/test_stratified_pfc.py --orig <改前的 partial_fc.py>
输出全用 ASCII (经跳板机读回时中文会被改写). 任何一项不符直接抛异常, 全部通过时最后一行是 ALL PASS.

检查项:
  1 v4 八卡的名额: 每张卡每段抽多少类, 合计 34t+glint 287,702 + fibo 30,838
  2 采样分布 (单卡): 每段抽到的类数恒等于名额, 每步类数固定、有序、无重复, 正类必入选且标签重排指向自己,
    取出的权重行正确; 不是正类的那些步里, 34t+glint 的类被抽中的频率约 0.4、fibo 约 0.04;
    把采样器故意换回不分层, 同一判据必须拒绝它
  3 不分层时与改前的代码逐位一致 (同样的随机数下抽到的类、loss、两种梯度、优化器一步后的权重), 2 卡,
    样本标签带 -1; 只配一段覆盖全部类时也逐位一致; 真分层时抽到的类与不分层不同 (比较本身有分辨力)
  4 两卡端到端对拍: 模块算的 loss、特征梯度、分类器梯度 = "把两卡抽到的类并成一张表另写一遍" 的结果,
    AdaFace 和 FunFace 两种 margin, 标签带 -1
  5 学习: 分层采样下一个小任务的 loss 明显下降 (与不分层对照)
  6 配置接线: 新 yaml 经 from_config 建出的分类器带分层计划, 旧 yaml 不带; 写错的配置在建分类器时报错;
    某段名额装不下一批里的正类时, 第 1 步 (或之后最近的日志行) 报错
  7 (可选, --nccl N) N 张显卡用 NCCL 跑 3 步, 段界落在一台卡的类号中间 (真实布局: 一台卡两段都有类), 每步都做日志行里的核对
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import math
import os
import socket
import sys

import pyrootutils

pyrootutils.setup_root(search_from=__file__, indicator=["__root__.txt"], pythonpath=True, cwd=False)
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WS)
# 测试走未编译的子中心取最大值路径 (CPU 上不编译; 编译核由 gpu_speed/verify_strat_gpu.py 和冒烟覆盖)
os.environ.setdefault('TRAIN_FAST_SUBCENTER_MAX', '0')

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.nn.functional import normalize  # noqa: E402
from losses.adaface import AdaFaceLoss  # noqa: E402
from losses.funface import FunFaceLoss  # noqa: E402

V4_CLASSES, V4_REAL = 1490255, 719262          # train_rec_v4: 1,490,255 类, 类号 < 719,262 的是 34t+glint
FIBO04 = [{'max_label': V4_REAL, 'sample_rate': 0.4}, {'sample_rate': 0.04}]
# 与 losses/configs/funface.yaml 和 classifiers/configs/partial_fc_subcenter_k3_strat_fibo04.yaml 相同的超参
MARGINS = {
    'adaface': lambda: AdaFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01, quality_scale=0,
                                   interclass_filtering_threshold=0),
    'funface': lambda: FunFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01, mixing_factor=0.1, cr_eps=1e-5,
                                   quality_scale=0, interclass_filtering_threshold=0),
}


def load_module(path):
    spec = importlib.util.spec_from_file_location('pf_' + hashlib.md5(path.encode()).hexdigest()[:8], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def init_pg(rank, ws, port):
    torch.set_num_threads(4)
    dist.init_process_group('gloo', init_method='tcp://127.0.0.1:%d' % port, rank=rank, world_size=ws)


def batch(seed, ws, B, N, E, proto=None):
    """全体样本的特征和类号, 每张卡用同一个种子各自生成同一份 (特征长度约 10~20, 与真实特征同量级).
    给了 proto (每个类的类中心) 时特征 = 自己的类中心 + 噪声."""
    g = torch.Generator().manual_seed(seed)
    lab = torch.randint(0, N, (ws * B,), generator=g)
    if proto is None:
        emb = torch.randn(ws * B, E, generator=g) * 3.5
    else:
        emb = (proto[lab] + 0.5 * torch.randn(ws * B, E, generator=g)) * 3.5
    return emb, lab


def plan3(m):
    return [p[:3] for p in m.strata_local]


# ---------------------------------------------------------------- 1 v4 八卡名额
def worker_plan(rank, ws, port, new_path):
    init_pg(rank, ws, port)
    NEW = load_module(new_path)
    m = NEW.PartialFC_V2(rank, ws, torch.nn.Identity(), 8, V4_CLASSES, sample_rate=0.4, num_subcenters=3,
                         class_strata=FIBO04)
    want = [[(0, 186282, 74512)]] * 3 + [[(0, 160416, 64166), (160416, 186282, 1034)]] + [[(0, 186282, 7451)]] * 4
    assert plan3(m) == want[rank], (rank, plan3(m))
    assert m.num_sample == sum(q for _, _, q in plan3(m))
    assert m.strata_slots == ([0, 1] if rank == 3 else [0] if rank < 3 else [1])
    # 不分层: 每卡 int(0.4 x 186,282) = 74,512, 没有计划
    u = NEW.PartialFC_V2(rank, ws, torch.nn.Identity(), 8, V4_CLASSES, sample_rate=0.4, num_subcenters=3)
    assert u.strata_local is None and u.num_sample == 74512, (rank, u.num_sample)
    # 各卡的类首尾相接、覆盖全部 1,490,256 个类号 (含 1 个补齐类)
    assert u.class_start == rank * 186282
    parts = [None] * ws
    dist.all_gather_object(parts, (rank, plan3(m)))
    real = sum(q for r, plan in parts for i, (lo, hi, q) in enumerate(plan) if r < 3 or (r == 3 and i == 0))
    fibo = sum(q for r, plan in parts for i, (lo, hi, q) in enumerate(plan) if r > 3 or (r == 3 and i == 1))
    # 分类器自己按分片公式算出的"各卡合计"与上面把 8 份计划加起来的一致 (每张卡不通信就能知道)
    assert m.strata_all_ranks == [real, fibo] == [287702, 30838], (rank, m.strata_all_ranks)
    if rank == 0:
        print('[1] plan per rank (local lo, hi, classes sampled per step): %s' % parts)
        print('[1] all ranks per step: 34t+glint %d, fibo %d, total %d (uniform 0.4: %d)' % (
            real, fibo, real + fibo, 8 * 74512))
    # 真按这个布局走两步 (第 3 张卡上两段都有类, 其余卡只有一段): 每步都做日志行里的核对, 不报错, loss 有限
    os.environ['PFC_STRATA_LOG_EVERY'] = '1'
    g = torch.Generator().manual_seed(11)
    m = NEW.PartialFC_V2(rank, ws, MARGINS['adaface'](), 8, V4_CLASSES, sample_rate=0.4, num_subcenters=3,
                         class_strata=FIBO04).to(torch.float32)
    for step in range(2):
        loss = m(torch.randn(16, 8, generator=g) * 3.5, torch.randint(0, V4_CLASSES, (16,), generator=g))
        assert loss.isfinite() and float(loss) > 0
    dist.destroy_process_group()


# ---------------------------------------------------------------- 2 采样分布 (单卡)
def measure(m, N, B, steps):
    """跑 steps 步抽样, 每步核对; 返回 (每个类在"不是正类的步"里被抽中的频率, 每段每步平均有多少个正类)."""
    inc, elig = torch.zeros(N, dtype=torch.long), torch.zeros(N, dtype=torch.long)
    n_strata = len(m.strata_local or [])
    pos_sum = [0] * n_strata
    g = torch.Generator().manual_seed(123)
    for _ in range(steps):
        labels = torch.randint(0, N, (B,), generator=g)
        remapped = labels.clone()                       # sample() 原地把类号改成"在抽到的类里的位置"
        m.sample(remapped, torch.ones(B, dtype=torch.bool))
        index = m.weight_index
        assert index.numel() == m.num_sample and bool((index[1:] > index[:-1]).all())   # 每步类数固定, 有序, 无重复
        assert torch.equal(index[remapped], labels)                                      # 正类必入选, 重排后指向自己
        rows = m.weight[m.subcenter_weight_index]
        assert torch.equal(rows, m.weight.data.view(N, m.num_subcenters, -1)[index].reshape(rows.shape))
        for i, (lo, hi, quota, _) in enumerate(m.strata_local or []):
            inside = (labels >= lo) & (labels < hi)
            assert int(((index >= lo) & (index < hi)).sum()) == quota                     # 每段恒等于名额
            pos_sum[i] += int(inside.sum())
        is_pos, got = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
        is_pos[labels], got[index] = True, True
        inc += (got & ~is_pos).long()
        elig += (~is_pos).long()
    return inc.double() / elig.double(), [p / steps for p in pos_sum]


def test_sampling(NEW):
    # 两段各 1 万个类, 名额 4000 / 400 (名额必须装得下一批里的正类, 否则第 6 项那个报错)
    N, HALF, E, B, steps = 20000, 10000, 16, 64, 2000
    strata = [{'max_label': HALF, 'sample_rate': 0.4}, {'sample_rate': 0.04}]
    m = NEW.PartialFC_V2(0, 1, torch.nn.Identity(), E, N, sample_rate=0.4, num_subcenters=3, class_strata=strata)
    assert plan3(m) == [(0, HALF, 4000), (HALF, N, 400)] and m.num_sample == 4400
    f, mpos = measure(m, N, B, steps)
    real, fibo = f[:HALF].mean().item(), f[HALF:].mean().item()
    # 正类占名额, 所以留给负类的概率略低于采样率: (名额 - 平均正类数) / (段内类数 - 平均正类数)
    want = [(4000 - mpos[0]) / (HALF - mpos[0]), (400 - mpos[1]) / (HALF - mpos[1])]
    print('[2] %d steps, batch %d: P(sampled | not a positive class): 34t+glint-like %.4f, fibo-like %.4f, ratio %.1f '
          '(expected from the quota minus the positives: %.4f / %.4f, rates 0.4 / 0.04; positives per step %.1f / %.1f) '
          '| per class min/max: %.4f/%.4f and %.4f/%.4f' % (
              steps, B, real, fibo, real / fibo, want[0], want[1], mpos[0], mpos[1],
              f[:HALF].min(), f[:HALF].max(), f[HALF:].min(), f[HALF:].max()))
    assert all(abs(x - w) < 0.002 for x, w in zip((real, fibo), want)), ((real, fibo), want)
    assert 9.0 < real / fibo < 11.0
    assert f[:HALF].min() > 0.34 and 0.008 < f[HALF:].min() and f[HALF:].max() < 0.075
    # 同一判据对"故意改坏"的采样器 (换回不分层, 每步同样 4400 个类) 必须报警
    m.strata_local, m.num_sample = None, 4400
    fb, _ = measure(m, N, B, steps)
    broken = (fb[:HALF].mean().item(), fb[HALF:].mean().item())
    rejected = not all(abs(x - w) < 0.002 for x, w in zip(broken, want))
    print('[2] sampler put back to uniform (same 4400 classes per step): %.4f / %.4f -> %s' % (
        broken[0], broken[1], 'REJECTED by the same criterion' if rejected else 'NOT rejected'))
    assert rejected


# ---------------------------------------------------------------- 6 配置接线与报错
def expect_error(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError) as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError('no error for: ' + text)


def test_wiring(NEW):
    from classifiers.partial_fc import PartialFCClassifier
    here = os.path.join(WS, 'classifiers', 'configs')
    model_cfg = OmegaConf.create({'output_dim': 16})
    cfg = OmegaConf.create(yaml.safe_load(open(os.path.join(here, 'partial_fc_subcenter_k3_strat_fibo04.yaml'))))
    assert cfg.class_strata[0].max_label == V4_REAL and cfg.class_strata[1].sample_rate == 0.04
    assert {k: v for k, v in cfg.items() if k != 'class_strata'} == yaml.safe_load(
        open(os.path.join(here, 'partial_fc_subcenter_k3_sample40.yaml')))
    OmegaConf.set_struct(cfg, True)                     # hydra 读配置的方式
    c = PartialFCClassifier.from_config(cfg, MARGINS['funface'](), model_cfg, V4_CLASSES, 0, 1)
    # 单卡时两段都整段落在这张卡上 (单卡不用补齐类): 名额 = int(采样率 x 段内类数)
    want = [(0, V4_REAL, int(0.4 * V4_REAL)), (V4_REAL, V4_CLASSES, int(0.04 * (V4_CLASSES - V4_REAL)))]
    assert plan3(c.partial_fc) == want, plan3(c.partial_fc)
    assert c.partial_fc.num_sample == sum(q for _, _, q in want) and isinstance(c.partial_fc.margin_softmax, FunFaceLoss)
    old = OmegaConf.create(yaml.safe_load(open(os.path.join(here, 'partial_fc_subcenter_k3_sample40.yaml'))))
    OmegaConf.set_struct(old, True)
    c_old = PartialFCClassifier.from_config(old, MARGINS['funface'](), model_cfg, 2000, 0, 1)
    assert c_old.partial_fc.strata_local is None and c_old.partial_fc.num_sample == 800
    print('[6] from_config with the new yaml: plan %s, classes per step %d; with the old yaml: no strata' % (
        plan3(c.partial_fc), c.partial_fc.num_sample))

    N = 1000
    make = lambda **kw: NEW.PartialFC_V2(0, 1, MARGINS['adaface'](), 8, N, **kw)
    expect_error(lambda: make(sample_rate=1.0, class_strata=FIBO04[:1]), 'class_strata needs 0 < sample_rate < 1')
    expect_error(lambda: make(sample_rate=0.4, class_strata=[{'max_label': 500, 'sample_rate': 0.4}]),
                 'the last stratum must run to the end')
    expect_error(lambda: make(sample_rate=0.4, class_strata=[{'max_label': 800, 'sample_rate': 0.4},
                                                              {'max_label': 800, 'sample_rate': 0.04}]), 'must increase')
    expect_error(lambda: make(sample_rate=0.4, class_strata=[{'max_label': 1200, 'sample_rate': 0.4},
                                                              {'sample_rate': 0.04}]), 'must increase and not exceed')
    expect_error(lambda: make(sample_rate=0.4, class_strata=[{'max_label': 500, 'sample_rate': 0},
                                                              {'sample_rate': 0.04}]), 'must be in (0, 1]')
    # 某段的名额装不下一批里的正类 (配错了采样率): 第 1 步就是日志行, 立刻报错, 不带着错往下训
    small = make(sample_rate=0.4, class_strata=[{'sample_rate': 0.04}])       # 名额 40, 一批 64 个样本的正类约 62 个
    expect_error(lambda: small(torch.randn(64, 8), torch.arange(64)),
                 'positive-class misses since the previous check; in this step: [\'stratum 0: 64 positive classes in this '
                 'batch > quota 40\']')
    # 第 1 步装得下、后面某几步装不下: 每步在显卡上记的数, 到下一个日志行报出来 (步 4、5 各少 4 个正类 -> 步 6 报 8)
    os.environ['PFC_STRATA_LOG_EVERY'] = '3'
    late = make(sample_rate=0.4, class_strata=[{'sample_rate': 0.06}])        # 名额 60
    fits, over = torch.arange(64) % 60, torch.arange(64)
    for _ in range(3):
        late(torch.randn(64, 8), fits)                                        # 步 1~3: 60 个正类, 正常
    late(torch.randn(64, 8), over)
    late(torch.randn(64, 8), over)                                            # 步 4~5: 64 个正类, 4 个进不了名额
    expect_error(lambda: late(torch.randn(64, 8), fits),                      # 步 6: 日志行
                 '8 positive-class misses since the previous check')
    os.environ['PFC_STRATA_LOG_EVERY'] = '500'
    ok = make(sample_rate=0.4, class_strata=[{'sample_rate': 0.2}])        # 名额 200 >= 一批 64 个正类
    assert torch.isfinite(ok(torch.randn(64, 8), torch.arange(64)))
    print('[6] wiring ok; 5 miswritten configs raise ValueError at construction, a stratum quota too small for its '
          'positives raises RuntimeError at the first step (or at the next log line when it happens later)')


# ---------------------------------------------------------------- 5 学习 (单卡)
def learn(NEW, strata, lr=0.1, steps=500):
    torch.manual_seed(5)
    # 4000 个类各 10 张图 (类中心 + 噪声), 两段各 2000 个类; 批 64 (fibo 段名额 80 >= 64)
    N, HALF, Din, E, B = 4000, 2000, 64, 32, 64
    proto = normalize(torch.randn(N, Din), dim=1)
    owner = torch.arange(N).repeat_interleave(10)
    x = proto[owner] + 0.3 * torch.randn(owner.numel(), Din)
    net = torch.nn.Linear(Din, E)
    m = NEW.PartialFC_V2(0, 1, MARGINS['adaface'](), E, N, sample_rate=0.4, num_subcenters=3, class_strata=strata)
    opt = torch.optim.SGD(list(net.parameters()) + list(m.parameters()), lr=lr, momentum=0.9)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, owner.numel(), (B,))
        loss = m(net(x[idx]) * 20.0, owner[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.detach().item())
    return losses[0], sum(losses[:20]) / 20, sum(losses[-20:]) / 20


def test_learning(NEW):
    out = {}
    for tag, strata in (('uniform 0.4', None), ('strata 0.4/0.04', [{'max_label': 2000, 'sample_rate': 0.4},
                                                                   {'sample_rate': 0.04}])):
        step0, first, last = learn(NEW, strata)
        out[tag] = (step0, first, last)
        print('[5] %s: loss step 0 %.3f, mean of steps 0-19 %.3f, mean of the last 20 steps %.3f' % (
            tag, step0, first, last))
        assert last < first - 1.0 and last > 0.0, (tag, first, last)
    assert out['strata 0.4/0.04'][0] < out['uniform 0.4'][0]      # 负类少了, 起始 loss 更低


# ---------------------------------------------------------------- 3/4 两卡
def one_step(m, rank, B, emb, lab):
    e = emb[rank * B:(rank + 1) * B].clone().requires_grad_(True)
    l = lab[rank * B:(rank + 1) * B].clone()                    # forward 会原地改写传进去的标签
    torch.manual_seed(4242)                                      # 两个模块从同一个随机数状态出发抽负类
    loss = m(e, l)
    loss.backward()
    return dict(loss=loss.detach(), index=m.weight_index.clone(), sub=m.subcenter_weight_index.clone(),
                wgrad=m.weight.grad.detach().clone(), egrad=e.grad.detach().clone())


def reference(margin, ws, B, emb, lab, parts, bm0, bs0):
    """独立写法: 把各卡抽到的类并成一张完整的 logits (每卡抽的类各自取出自己的 K 个子中心, 类 logit = K 个里最大),
    按"样本的类在哪张卡"分块过 margin (与分卡实现同一个约定: 难负类只在本卡的列里找), 最后对全体样本做一次交叉熵."""
    ids = torch.from_numpy(np.concatenate([p['ids'] for p in parts]))
    W = torch.from_numpy(np.concatenate([p['W'] for p in parts])).requires_grad_(True)
    eg = emb.clone().requires_grad_(True)
    K = parts[0]['K']
    logits = (normalize(eg) @ normalize(W).T).view(ws * B, -1, K).amax(dim=2)
    col = torch.searchsorted(ids, lab)
    norms = eg.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
    margined, off = logits.clone(), 0
    for r in range(ws):
        n_r = len(parts[r]['ids'])
        owned = (lab >= parts[r]['start']) & (lab < parts[r]['end'])
        lg = logits.clone()
        lg[:, :off], lg[:, off + n_r:] = -2.0, -2.0              # 别的卡的列不参与这一块的难负类
        lab_r = torch.where(owned, col, torch.full_like(col, -1))
        out_r, _, _ = copy.deepcopy(margin)(logits=lg, labels=lab_r.view(-1, 1), norms=norms,
                                            batch_mean=bm0, batch_std=bs0)
        margined[:, off:off + n_r] = out_r[:, off:off + n_r]
        off += n_r
    # 与模块同一个下限 (改前代码就有): 每个样本的概率不低于 1e-30
    z = margined.float()
    nll = (torch.logsumexp(z, dim=1) - z.gather(1, col.view(-1, 1)).view(-1)).clamp(max=-math.log(1e-30))
    loss = nll.sum() / (ws * B)
    ge, gW = torch.autograd.grad(loss, [eg, W])
    return loss, ge, gW


def same(name, a, b):
    ok = torch.equal(a, b)
    if not ok:
        print('   DIFFERENT: %s, max abs %.4g' % (name, (a.float() - b.float()).abs().max().item()))
    return ok


def close(name, a, b, rtol=3e-4, atol=1e-6):
    ok = bool(torch.allclose(a.float(), b.float(), rtol=rtol, atol=atol))
    scale = max(b.float().abs().max().item(), 1e-12)
    print('   %-34s max abs diff %.3g (largest value %.3g)' % (name, (a.float() - b.float()).abs().max().item(), scale))
    return ok


def worker_two_ranks(rank, ws, port, new_path, orig_path):
    init_pg(rank, ws, port)
    NEW, OLD = load_module(new_path), load_module(orig_path)
    B, N, E, K = 64, 5000, 32, 3

    # ---- 3 不分层 / 一段覆盖全部类: 与改前逐位一致
    for margin_name in ('adaface', 'funface'):
        for tag, strata in (('strata off', None), ('one stratum over all classes at 0.4', [{'sample_rate': 0.4}])):
            torch.manual_seed(0)
            m_new = NEW.PartialFC_V2(rank, ws, MARGINS[margin_name](), E, N, sample_rate=0.4, num_subcenters=K,
                                     class_strata=strata)
            m_old = OLD.PartialFC_V2(rank, ws, MARGINS[margin_name](), E, N, sample_rate=0.4, num_subcenters=K)
            m_old.load_state_dict(m_new.state_dict())
            o_new, o_old = torch.optim.SGD(m_new.parameters(), lr=0.05), torch.optim.SGD(m_old.parameters(), lr=0.05)
            n_neg = 0
            for step in range(6):
                emb, lab = batch(100 + step, ws, B, N, E)
                a, b = one_step(m_new, rank, B, emb, lab), one_step(m_old, rank, B, emb, lab)
                n_neg += int((lab[rank * B:(rank + 1) * B] // 2500 != rank).sum())
                assert same('sampled classes', a['index'], b['index']) and same('sub-center rows', a['sub'], b['sub'])
                assert same('loss', a['loss'], b['loss']) and same('weight grad', a['wgrad'], b['wgrad'])
                assert same('embedding grad', a['egrad'], b['egrad']) and a['loss'].isfinite()
                assert float(a['loss']) > 0 and a['wgrad'].abs().max() > 0 and a['egrad'].abs().max() > 0
                o_new.step()
                o_old.step()
                o_new.zero_grad()
                o_old.zero_grad()
                assert same('weights after the step', m_new.weight.data, m_old.weight.data)
            assert n_neg > 0            # 这组比较确实带着多卡的 -1 标签
            if rank == 0:
                print('[3] %-8s %-36s bit-identical to the pre-change code over 6 steps '
                      '(sampled classes, loss, weight grad, embedding grad, weights after each step); '
                      'label -1 samples on rank 0: %d' % (margin_name, tag, n_neg))
    # 真分层 (段界 2800 落在第 2 张卡的类号中间): 抽到的类与不分层不同, 否则上面的"一致"没有分辨力
    torch.manual_seed(0)
    m_str = NEW.PartialFC_V2(rank, ws, MARGINS['adaface'](), E, N, sample_rate=0.4, num_subcenters=K,
                             class_strata=[{'max_label': 2800, 'sample_rate': 0.4}, {'sample_rate': 0.04}])
    m_uni = NEW.PartialFC_V2(rank, ws, MARGINS['adaface'](), E, N, sample_rate=0.4, num_subcenters=K)
    emb, lab = batch(100, ws, B, N, E)
    a, b = one_step(m_str, rank, B, emb, lab), one_step(m_uni, rank, B, emb, lab)
    if rank == 0:    # 这张卡上只有 34t+glint 一段 (0.4): 抽到的类与不分层完全相同
        assert torch.equal(a['index'], b['index']) and a['index'].numel() == 1000
    else:            # 这张卡上两段都有: 300 个类按 0.4 抽 120, 2200 个类按 0.04 抽 88, 不同于不分层的 1000 个
        assert plan3(m_str) == [(0, 300, 120), (300, 2500, 88)]
        assert a['index'].numel() == 208 and b['index'].numel() == 1000 and not torch.equal(a['index'], b['index'])
    if rank == 0:
        print('[3] real strata (0.4 / 0.04), 5000 classes on 2 ranks, boundary at class 2800: rank 0 samples 1000 classes '
              '(same index as uniform), rank 1 samples 120 + 88 (uniform 1000) - the comparison can tell a changed index apart')

    # ---- 4 端到端: 模块结果 = 两卡抽到的类并起来的独立写法 (第 2 张卡上两段都有类)
    # 分类器权重 = 各类的类中心 (K 个子中心相同), 特征 = 自己的类中心 + 噪声: 真类概率在 1e-2 ~ 1e-6.
    # (不用纯随机数据: 随机分类器下真类概率会掉到 1e-30 以下, 模块把 loss 封底但反向照旧传梯度, 独立写法会对不上;
    #  那是改前代码就有的行为, 与分层无关, 第 3 项的逐位一致已经覆盖.)
    g = torch.Generator().manual_seed(9)
    proto = normalize(torch.randn(N, E, generator=g), dim=1)
    for margin_name in ('adaface', 'funface'):
        torch.manual_seed(1)
        m = NEW.PartialFC_V2(rank, ws, MARGINS[margin_name](), E, N, sample_rate=0.4, num_subcenters=K,
                             class_strata=[{'max_label': 2800, 'sample_rate': 0.4}, {'sample_rate': 0.04}])
        with torch.no_grad():
            m.weight.data.view(m.num_local, K, E).copy_(proto[m.class_start:m.class_start + m.num_local, None, :])
        opt = torch.optim.SGD(m.parameters(), lr=0.05)
        for step in range(4):
            emb, lab = batch(200 + step, ws, B, N, E, proto)
            margin_before = copy.deepcopy(m.margin_softmax)        # CR 的滑动平均状态: 取这一步之前的
            bm0, bs0 = m.batch_mean.clone(), m.batch_std.clone()
            a = one_step(m, rank, B, emb, lab)
            local = {'ids': (m.weight_index + m.class_start).numpy(),
                     'W': m.weight.data[m.subcenter_weight_index].detach().numpy(), 'K': K,
                     'start': m.class_start, 'end': m.class_start + m.num_local}
            parts = [None] * ws
            dist.all_gather_object(parts, local)
            loss, ge, gW = reference(margin_before, ws, B, emb, lab, parts, bm0, bs0)
            rows = slice(rank * B, (rank + 1) * B)
            off = K * sum(len(p['ids']) for p in parts[:rank])       # 每个类 K 行 (K 个子中心)
            gw = gW[off:off + m.subcenter_weight_index.numel()]
            untouched = torch.ones(m.weight.size(0), dtype=torch.bool)
            untouched[m.subcenter_weight_index] = False
            # 特征梯度: AllGather 的反向乘了卡数 (改前代码就这样, 两条路径相同), 所以对照的是 卡数 x 独立写法
            ratio = (a['egrad'].abs().max() / ge[rows].abs().max()).item()
            ok = (close('loss', a['loss'], loss) and close('weight grad (sampled)', a['wgrad'][m.subcenter_weight_index], gw)
                  and close('embedding grad / %d x reference' % ws, a['egrad'], ws * ge[rows], atol=1e-5)
                  and bool((a['wgrad'][untouched] == 0).all()) and torch.equal(a['index'], m.weight_index))
            if rank == 0:
                print('[4] %-8s step %d: %s (loss %.6f; largest embedding grad = %.3f x the reference\'s)' % (
                    margin_name, step, 'module = independent reference' if ok else 'MISMATCH', loss.item(), ratio))
            assert ok
            opt.step()
            opt.zero_grad()
    dist.destroy_process_group()


# ---------------------------------------------------------------- 7 两张卡 NCCL
def worker_nccl(rank, ws, port, new_path):
    """NCCL 下按真实布局走 3 步 (段界 12000 落在第 2 张卡的类号中间: 一张卡一段、一张卡两段), 每一步都做日志行里的
    核对. 进程组超时设成 2 分钟: 卡间集合通信若不返回 (2026-12-07 冒烟出过: 各卡张量形状不一致的 all_reduce),
    这里 2 分钟内报错, 而不是像默认那样挂 10 分钟."""
    os.environ['PFC_STRATA_LOG_EVERY'] = '1'
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method='tcp://127.0.0.1:%d' % port, rank=rank, world_size=ws,
                            timeout=datetime.timedelta(seconds=120))
    NEW = load_module(new_path)
    N, E, K, B = 20000, 32, 3, 64
    m = NEW.PartialFC_V2(rank, ws, MARGINS['funface'](), E, N, sample_rate=0.4, num_subcenters=K,
                         class_strata=[{'max_label': 12000, 'sample_rate': 0.4}, {'sample_rate': 0.04}]).cuda()
    assert m.strata_slots == ([0] if rank == 0 else [0, 1]) and m.strata_all_ranks == [4800, 320]
    for step in range(3):
        emb, lab = batch(300 + step, ws, B, N, E)
        e = emb[rank * B:(rank + 1) * B].cuda().requires_grad_(True)
        loss = m(e, lab[rank * B:(rank + 1) * B].cuda())
        loss.backward()
        assert loss.isfinite() and float(loss) > 0 and m.weight_index.numel() == m.num_sample
        assert m.weight.grad.abs().max() > 0 and e.grad.abs().max() > 0
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig', required=True, help='改前的 classifiers/partial_fc/partial_fc.py')
    ap.add_argument('--nccl', type=int, default=0,
                    help='用几张显卡做一次短的 NCCL 检查 (每一步都做日志行里的核对); 0 = 跳过')
    a = ap.parse_args()
    new_path = os.path.join(WS, 'classifiers', 'partial_fc', 'partial_fc.py')
    print('new %s md5 %s' % (new_path, md5(new_path)))
    print('orig %s md5 %s' % (a.orig, md5(a.orig)))
    assert md5(new_path) != md5(a.orig)

    mp.spawn(worker_plan, args=(8, free_port(), new_path), nprocs=8, join=True)

    init_pg(0, 1, free_port())
    NEW = load_module(new_path)
    test_sampling(NEW)
    test_wiring(NEW)
    test_learning(NEW)
    dist.destroy_process_group()

    mp.spawn(worker_two_ranks, args=(2, free_port(), new_path, a.orig), nprocs=2, join=True)
    if a.nccl:
        mp.spawn(worker_nccl, args=(a.nccl, free_port(), new_path), nprocs=a.nccl, join=True)
        print('[7] nccl on %d GPUs: 3 steps with the check of the log line in every step, the stratum boundary inside '
              'rank 1 (one stratum on rank 0, two on rank 1) - ok' % a.nccl)
    print('ALL PASS')


if __name__ == '__main__':
    main()
