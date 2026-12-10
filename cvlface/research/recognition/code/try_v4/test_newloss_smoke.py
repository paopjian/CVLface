"""FunFace/SlackedFace 损失冒烟测试 (单进程 CPU, 不依赖训练管线/fabric)。

用法:
    cd <workdir> && python test_newloss_smoke.py [官方FunFace仓库src目录]

测试项:
  1. 两损失 forward 基本性质: 形状/无NaN/EMA 更新/正则有限
  2. 回归: FunFaceLoss(mixing_factor=0) 输出与 AdaFaceLoss 逐位一致
  3. 公式独立复算: margin target logit 与手算公式对拍
  4. 空正样本守卫 (PFC 分片下 label 全 -1 的 rank) 不崩
  5. (可选) 与官方 FunFace 实现 (LSIbabnikz/FunFace src/loss/funface.py) 数值对拍

退出码 0 = 全部通过。
"""
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, '.')

from losses.adaface import AdaFaceLoss
from losses.funface import FunFaceLoss
from losses.slackedface import SlackedFaceLoss
from losses import get_margin_loss

PASS = 0


def ok(name, cond, detail=''):
    global PASS
    if not cond:
        print(f"FAIL {name} {detail}")
        sys.exit(1)
    PASS += 1
    print(f"ok   {name} {detail}")


def make_inputs(B=256, C=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(B, 512, generator=g) * 3.0
    labels = torch.randint(0, C, (B,), generator=g)
    w = torch.randn(C, 512, generator=g)
    w = w / w.norm(dim=1, keepdim=True)
    emb_n = emb / emb.norm(dim=1, keepdim=True)
    logits = (emb_n @ w.t()).clamp(-0.999, 0.999)   # (B,C) 余弦
    norms = emb.norm(p=2, dim=1, keepdim=True)
    return logits, labels, norms


def test_funface():
    logits, labels, norms = make_inputs()
    loss = FunFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01, mixing_factor=0.1)
    out, bm, bs = loss(logits=logits.clone(), labels=labels.clone(), norms=norms.clone(),
                       batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    ok("funface.shape", out.shape == (256, 2000))
    ok("funface.finite", torch.isfinite(out).all().item())
    ok("funface.ema_moved", abs(loss.cr_mean.item() - 2.0) > 1e-6 and abs(bm.item() - 20.0) > 1e-6,
       f"cr_mean={loss.cr_mean.item():.4f} norm_mean={bm.item():.4f}")

    # 回归: mixing_factor=0 必须与 AdaFaceLoss 完全一致 (κ 退化为纯范数)
    logits, labels, norms = make_inputs(seed=7)
    bm0, bs0 = torch.tensor(18.0), torch.tensor(9.0)
    l_ada = AdaFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01)
    l_fun0 = FunFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01, mixing_factor=0.0)
    o_ada, _, _ = l_ada(logits=logits.clone(), labels=labels, norms=norms,
                        batch_mean=bm0.clone(), batch_std=bs0.clone())
    o_fun0, _, _ = l_fun0(logits=logits.clone(), labels=labels, norms=norms,
                          batch_mean=bm0.clone(), batch_std=bs0.clone())
    ok("funface.eq_adaface_mix0", torch.equal(o_ada, o_fun0),
       f"maxdiff={(o_ada - o_fun0).abs().max().item():.2e}")

    # 公式独立复算: 同一 forward 的输出 vs 手算 κ/margin (用返回的更新后 EMA 状态)
    logits, labels, norms = make_inputs(seed=11)
    l_fun = FunFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01, mixing_factor=0.1)
    out, bm_new, bs_new = l_fun(logits=logits.clone(), labels=labels.clone(), norms=norms.clone(),
                                batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    idx = torch.arange(logits.size(0))
    m, h, mix, eps = 0.4, 0.333, 0.1, 1e-5
    t = logits[idx, labels]
    pos = t.clamp(0, 1)
    neg = logits.clone()
    neg[idx, labels] = -eps
    nccc = neg.max(dim=1).values.clamp(0, 1)
    cr = pos / (nccc + eps)
    cr_scaler = ((cr - l_fun.cr_mean) / (l_fun.cr_std + eps) * h).clamp(-1, 1)
    ns = norms.clamp(0.001, 100).view(-1)
    norm_scaler = ((ns - bm_new) / (bs_new + 1e-3) * h).clamp(-1, 1)
    joint = mix * cr_scaler + (1 - mix) * norm_scaler
    expected = (torch.acos(t.clamp(-1 + 1e-7, 1 - 1e-7)) - m * joint).cos() - (m + m * joint)
    got = out[idx, labels] / 64.0
    ok("funface.formula", (expected - got).abs().max().item() < 1e-5,
       f"maxdiff={(expected - got).abs().max().item():.2e}")

    # 空正样本守卫
    labels_neg = torch.full((logits.size(0),), -1, dtype=torch.long)
    out, _, _ = l_fun(logits=logits.clone(), labels=labels_neg, norms=norms,
                      batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    ok("funface.all_neg_guard", torch.isfinite(out).all().item())


def test_slackedface():
    logits, labels, norms = make_inputs()
    loss = SlackedFaceLoss(64, m=0.5, h=0.333, t_alpha=0.01, eta=0.1, tau=100.0, slope=6.0, reg_weight=0.1)
    out, bm, bs = loss(logits=logits.clone(), labels=labels.clone(), norms=norms.clone(),
                       batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    ok("slack.shape", out.shape == (256, 2000))
    ok("slack.finite", torch.isfinite(out).all().item())
    ok("slack.reg", loss.last_reg_loss is not None and torch.isfinite(loss.last_reg_loss).item()
       and loss.last_reg_loss.item() > 0, f"reg={loss.last_reg_loss.item():.4f}")
    loss.last_reg_loss = None  # 模拟 PartialFC 消费后置空
    ok("slack.ema_moved", abs(loss.r_mean.item() - 0.5) > 1e-6, f"r_mean={loss.r_mean.item():.4f}")

    # 公式独立复算
    logits, labels, norms = make_inputs(seed=23)
    l_s = SlackedFaceLoss(64, m=0.5, h=0.333, t_alpha=0.01, eta=0.1, tau=100.0, slope=6.0, reg_weight=0.0)
    out, _, _ = l_s(logits=logits.clone(), labels=labels.clone(), norms=norms.clone(),
                    batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    idx = torch.arange(logits.size(0))
    t = logits[idx, labels]
    neg = logits.clone()
    neg[idx, labels] = -2.0
    max_neg = neg.max(dim=1).values
    rho = torch.sigmoid(6.0 * (t * (t - max_neg)))
    sigma = (norms.view(-1) / 100.0).clamp(max=1.0).clamp_min(1e-6)
    R = sigma.pow(1.0 - rho)
    r_hat = ((R - l_s.r_mean) / (l_s.r_std + 1e-3)).clamp(-1, 1)
    expected = torch.acos(t.clamp(-1 + 1e-7, 1 - 1e-7)).add(0.5 + 0.1 * r_hat).cos()
    got = out[idx, labels] / 64.0
    ok("slack.formula", (expected - got).abs().max().item() < 1e-5,
       f"maxdiff={(expected - got).abs().max().item():.2e}")

    # margin 单调性: 拉高某样本范数 (R↑→r_hat↑→δ↑→target logit 更小)
    l_s2 = SlackedFaceLoss(64, m=0.5, h=0.333, t_alpha=0.01, eta=0.1, tau=100.0, slope=6.0, reg_weight=0.0)
    lg, lb, nm = make_inputs(seed=31)
    nm_hi = nm.clone()
    nm_hi[0] = nm.max() * 3
    out_lo, _, _ = l_s2(logits=lg.clone(), labels=lb, norms=nm,
                        batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    out_hi, _, _ = l_s2(logits=lg.clone(), labels=lb, norms=nm_hi,
                        batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    ok("slack.norm_margin_mono", out_hi[0, lb[0]].item() < out_lo[0, lb[0]].item(),
       f"hi={out_hi[0, lb[0]].item():.4f} lo={out_lo[0, lb[0]].item():.4f}")

    # 空正样本守卫
    labels_neg = torch.full((logits.size(0),), -1, dtype=torch.long)
    out, _, _ = l_s(logits=logits.clone(), labels=labels_neg, norms=norms,
                    batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    ok("slack.all_neg_guard", torch.isfinite(out).all().item() and l_s.last_reg_loss is None)


def test_factory():
    cfg_f = SimpleNamespace(margin_loss_name='funface', m=0.4, h=0.333, t_alpha=0.01,
                            interclass_filtering_threshold=0, mixing_factor=0.1, cr_eps=1e-5)
    cfg_s = SimpleNamespace(margin_loss_name='slackedface', m=0.5, h=0.333, t_alpha=0.01,
                            interclass_filtering_threshold=0, eta=0.1, tau=100.0, slope=6.0, reg_weight=0.1)
    lf = get_margin_loss(cfg_f)
    ls = get_margin_loss(cfg_s)
    ok("factory.types", isinstance(lf, FunFaceLoss) and isinstance(ls, SlackedFaceLoss))
    # 两者都必须是 AdaFaceLoss 子类 (PartialFC_V2.forward 的 isinstance 分发依赖)
    ok("factory.isinstance_adaface", isinstance(lf, AdaFaceLoss) and isinstance(ls, AdaFaceLoss))


def test_official(src_dir):
    """与官方 FunFace (LSIbabnikz/FunFace) 数值对拍。

    双方 EMA 初始化完全一致 (norm 20/100, cr 2/10), 各自做一次 forward 即
    单次 EMA 更新, 状态天然对齐; 差异只剩 norm-path eps (1e-3 vs 1e-5)。
    """
    sys.path.insert(0, src_dir)
    from loss.funface import FunFace as OffFunFace   # 官方 src/loss/funface.py
    B, C = 256, 2000
    g = torch.Generator().manual_seed(42)
    emb = torch.randn(B, 512, generator=g) * 3.0
    labels = torch.randint(0, C, (B,), generator=g)
    off = OffFunFace(embedding_size=512, classnum=C, m=0.4, h=0.333, s=64., t_alpha=0.01, mixing_factor=0.1)
    emb_n = emb / emb.norm(dim=1, keepdim=True)
    k_n = off.kernel.data / off.kernel.data.norm(dim=0, keepdim=True)
    logits = (emb_n @ k_n).clamp(-0.999, 0.999)
    norms = emb.norm(dim=1, keepdim=True)

    off_out = off(emb, labels)[0]

    ours = FunFaceLoss(64, m=0.4, h=0.333, t_alpha=0.01, mixing_factor=0.1)
    out, _, _ = ours(logits=logits.clone(), labels=labels.clone(), norms=norms.clone(),
                     batch_mean=torch.tensor(20.0), batch_std=torch.tensor(100.0))
    idx = torch.arange(B)
    d = (out[idx, labels] - off_out[idx, labels]).abs().max().item()
    ok("official.compare", d < 0.05, f"target-logit maxabsdiff={d:.2e} (s=64; 未除 s)")


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    test_funface()
    test_slackedface()
    test_factory()
    if len(sys.argv) > 1:
        test_official(sys.argv[1])
        print(f"\n全部 {PASS} 项通过 (含官方对拍)")
    else:
        print(f"\n全部 {PASS} 项通过 (未做官方对拍: 传官方仓库 src 目录作为参数)")
