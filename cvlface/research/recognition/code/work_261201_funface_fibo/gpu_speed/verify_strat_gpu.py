"""Stratified PFC check on one GPU at the real per-rank sizes of the v4 run (card8_2, work_261201_funface_fibo).

The pre-change classifier is the copy in _orig_261207/.  With the FunFace margin, bf16 autocast, K=3, 512-d, 186,282
classes on the rank (as on every rank of the 8-GPU run) and the multi-rank label pattern (only 1/8 of the samples have
their class on this rank), it checks, for the s1 shape (global batch 4096, frozen backbone) and the s4 shape (1024,
backbone trained):
  A. strata off (the old yaml), and one stratum covering every class at 0.4: sampled classes, loss, weight gradient,
     embedding gradient and the weights after each of three SGD steps are bit-identical to the pre-change code;
  B. strata on for this kind of rank: every step samples exactly the planned number of classes in each stratum and holds
     every positive class; step time and peak memory next to the pre-change code.
Kinds of rank (--kind): real = ranks 0-2 (all classes are 34t+glint, 0.4), mixed = rank 3 (64,166 + 1,034 classes),
fibo = ranks 4-7 (all classes are fibo, 0.04).
  CUDA_VISIBLE_DEVICES=0 python gpu_speed/verify_strat_gpu.py --kind real
"""
import argparse
import gc
import importlib.util
import os
import socket
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(WS)
sys.path.insert(0, WS)
sys.path.append(WS.split('/research/')[0])

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import classifiers.partial_fc.partial_fc as NEW  # noqa: E402
from losses import get_margin_loss  # noqa: E402

OLD_PATH = os.path.join(WS, '_orig_261207', 'classifiers', 'partial_fc', 'partial_fc.py')
_spec = importlib.util.spec_from_file_location('partial_fc_prechange', OLD_PATH)
OLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OLD)

KINDS = {          # (upper bound of the local class id, sample rate) per stratum as it falls on this rank
    'real':  [(186282, 0.4)],
    'mixed': [(160416, 0.4), (186282, 0.04)],
    'fibo':  [(186282, 0.04)],
}
SHAPES = {'s1': (4096, 0), 's4': (1024, 1)}     # global batch of the stage, 1 = embeddings need grad


def build(mod, strata):
    torch.manual_seed(0)
    margin = get_margin_loss(OmegaConf.create(yaml.safe_load(open(os.path.join(WS, 'losses', 'configs', 'funface.yaml')))))
    kw = {} if strata is None else {'class_strata': [{'max_label': hi, 'sample_rate': r} for hi, r in strata]}
    return mod.PartialFC_V2(rank=0, world_size=1, margin_loss=margin, embedding_size=512, num_classes=186282,
                            sample_rate=0.4, pad_classes=True, num_subcenters=3, **kw).cuda()


def run(m, rows, emb_grad, keep, steps, warm, collect=True):
    """Fresh random samples each step (the same ones for every module).  collect=True keeps the loss, both gradients and
    the sampled classes of every step on the CPU (for the bit comparisons); collect=False only times the steps (forward,
    backward, optimiser step) and checks the sampling afterwards.  Returns the per-step results, the per-step sampling
    checks, seconds per timed step, the peak memory of the timed steps and the stratum plan."""
    g = torch.Generator(device='cuda').manual_seed(7)
    opt = torch.optim.SGD(m.parameters(), lr=0.008, momentum=0.9, weight_decay=1e-4)
    out, pending, checks = [], [], []
    stratified = getattr(m, 'strata_local', None) is not None
    for step in range(warm + steps):
        emb = torch.randn(rows, 512, device='cuda', generator=g).requires_grad_(bool(emb_grad))
        labels = torch.randint(0, m.num_local, (rows,), device='cuda', generator=g)
        if keep > 1:
            labels[labels % keep != 0] = -1                 # multi-rank pattern: 1/keep of the samples are valid on this rank
        torch.cuda.manual_seed_all(1234 + step)             # the same sampled classes in every run
        if step == warm:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss = m(emb, labels)
        loss.backward()
        if stratified:
            pending.append((m.weight_index, torch.unique(labels[labels >= 0])))
        if collect:
            out.append((float(loss), m.weight.grad.detach().cpu(),
                        emb.grad.detach().cpu() if emb_grad else None, m.weight_index.cpu()))
        else:
            out.append((float(loss),))
        opt.step()
        opt.zero_grad(set_to_none=True)
        del emb, loss
    torch.cuda.synchronize()
    secs, peak = (time.perf_counter() - t0) / steps, torch.cuda.max_memory_allocated() / 2 ** 30
    for index, pos in pending:                             # after the timing: nothing synchronises inside the timed steps
        n = [int(((index >= lo) & (index < hi)).sum().item()) for lo, hi, _, _ in m.strata_local]
        checks.append(bool((index[1:] > index[:-1]).all()) and torch.equal(index[torch.searchsorted(index, pos)], pos)
                     and n == [s[2] for s in m.strata_local])
    out.append(m.weight.detach().cpu())
    plan = [(s[2], s[3]) for s in m.strata_local] if stratified else None
    del m, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out, checks, secs, peak, plan


def compare(name, a, b):
    """a, b = outputs of run() for two modules over the same steps (the last entry is the weight after the steps)."""
    steps = len(a[0]) - 1
    same = all(x[0] == y[0] and torch.equal(x[3], y[3]) for x, y in zip(a[0][:-1], b[0][:-1]))
    wg = max((x[1].float() - y[1].float()).abs().max().item() for x, y in zip(a[0][:-1], b[0][:-1]))
    eg = max(((x[2].float() - y[2].float()).abs().max().item() if x[2] is not None else 0.0)
             for x, y in zip(a[0][:-1], b[0][:-1]))
    dw = (a[0][-1].float() - b[0][-1].float()).abs().max().item()
    ok = (same and wg == 0 and eg == 0 and dw == 0 and a[0][0][1].abs().max().item() > 0 and a[0][0][0] > 0
          and (a[0][0][2] is None or a[0][0][2].abs().max().item() > 0))
    print('  A %-40s %d steps: loss and sampled classes identical in every step: %s | max abs diff: weight grad %.3g, '
          'embedding grad %.3g, weight after the steps %.3g | loss %.4f -> %.4f | %s' % (
              name, steps, same, wg, eg, dw, a[0][0][0], a[0][steps - 1][0], 'PASS' if ok else 'DIFFERENT'))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=list(KINDS), required=True)
    ap.add_argument('--shapes', default='s1,s4')
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    dist.init_process_group(backend='nccl', init_method='tcp://127.0.0.1:%d' % port, world_size=1, rank=0)
    torch.cuda.set_device(0)
    print('host=%s gpu=%s kind=%s strata=%s pre-change code=%s fast sub-centre max: %s' % (
        os.popen('hostname').read().strip(), torch.cuda.get_device_name(0), a.kind, KINDS[a.kind],
        OLD_PATH, NEW.FAST_SUBCENTER_MAX))
    all_ok = True
    for shape in a.shapes.split(','):
        rows, emb_grad = SHAPES[shape]
        print('[shape %s: global batch %d, %s]' % (shape, rows, 'backbone trained' if emb_grad else 'frozen backbone'))
        for name, strata in (('strata off (the old yaml)', None), ('one stratum, all classes at 0.4', [(186282, 0.4)])):
            ref = run(build(OLD, None), rows, emb_grad, 8, 3, warm=2)
            all_ok &= compare(name, run(build(NEW, strata), rows, emb_grad, 8, 3, warm=2), ref)
            del ref
        old = run(build(OLD, None), rows, emb_grad, 8, 10, warm=3, collect=False)
        new = run(build(NEW, KINDS[a.kind]), rows, emb_grad, 8, 10, warm=3, collect=False)
        per_step = ' + '.join('rate %g: %d' % (r, q) for q, r in new[4])
        ok_b = all(new[1]) and len(new[1]) == 13 and all(x[0] == x[0] and x[0] > 0 for x in new[0][:-1])
        all_ok &= ok_b
        print('  B strata on, 13 steps (3 warm-up + 10 timed): every step samples the planned number of classes per '
              'stratum and holds every positive class: %s | classes sampled per step on this rank: %s (pre-change: %d) | '
              'classifier step (forward + backward + SGD) %.1f ms -> %.1f ms, peak memory %.2f GiB -> %.2f GiB | '
              'loss (random data, first -> last timed step) %.1f -> %.1f | %s' % (
                  all(new[1]), per_step, int(0.4 * 186282), old[2] * 1e3, new[2] * 1e3, old[3], new[3],
                  new[0][3][0], new[0][12][0], 'PASS' if ok_b else 'FAILED'))
        del old, new
    print('RESULT %s %s: %s' % (a.kind, a.shapes, 'PASS' if all_ok else 'DIFFERENT'))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
