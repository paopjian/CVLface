#!/usr/bin/env python3
"""Unit test of the GIF classifier and loss on small random tables (no data, a few seconds).

Checks: the loss equals a hand-written reference; gradients reach the features and every head
parameter but never the fixed tables; with a frozen backbone the loss is the code term only and
carries no gradient; the checkpoint holds the heads and nothing of the tables; it loads back
strictly; the config guards reject mismatched tables.

    cd <try_GIF> && PYTHONPATH=<repo root> python scripts/debug/test_gif_loss.py
"""
import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from classifiers import get_classifier
from losses import get_margin_loss

M, D, V, L, N = 50, 16, 7, 3, 12


def reference(classifier, feats, labels, codes, targets):
    """The two loss terms written out directly from the paper's description."""
    z = F.normalize(feats, dim=1)
    code = 0
    for j, head in enumerate(classifier.heads):
        h = F.normalize(head.mlp(z), dim=1)
        logits = F.linear(h, F.normalize(head.weight, dim=1)) * head.scale
        code = code + F.cross_entropy(logits, torch.from_numpy(codes[labels.numpy(), j].astype(np.int64)))
    cos = (z * torch.from_numpy(targets[labels.numpy()])).sum(1)
    return code, 0.5 * (cos - 1).pow(2).mean()


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    targets = F.normalize(torch.randn(M, D, dtype=torch.float64), dim=1).numpy().astype(np.float32)
    targets = (targets / np.linalg.norm(targets, axis=1, keepdims=True)).astype(np.float32)
    codes = rng.integers(0, V, (M, L)).astype(np.int16)
    np.save(os.path.join(tmp, 'targets.npy'), targets)
    np.save(os.path.join(tmp, 'codes.npy'), codes)
    marker = get_margin_loss(OmegaConf.create({'margin_loss_name': 'gif'}))
    model_cfg = OmegaConf.create({'output_dim': D})

    def make(**over):
        cfg = dict(name='gif', start_from='', freeze=False, targets=os.path.join(tmp, 'targets.npy'),
                   codes=os.path.join(tmp, 'codes.npy'), num_digits=L, num_values=V, hidden_dim=16,
                   scale=4.0, w_code=1.0, w_regress=1.0)
        cfg.update(over)
        return get_classifier(OmegaConf.create(cfg), marker, model_cfg, M, rank=0, world_size=1)

    clf = make()
    feats = (torch.randn(N, D) * 7).requires_grad_(True)            # backbone features are not unit norm
    labels = torch.tensor([3, 17, 49, 0, 25, 8, 8, 31, 2, 44, 19, 7])
    loss = clf(feats, labels)
    ref_code, ref_reg = reference(clf, feats, labels, codes, targets)
    assert torch.allclose(loss, ref_code + ref_reg, atol=1e-5), (loss, ref_code + ref_reg)
    assert abs(float(ref_code.detach()) - L * np.log(V)) < 1.5, ('random heads should start near ln(V) per digit', float(ref_code.detach()))
    loss.backward()
    assert feats.grad is not None and float(feats.grad.abs().sum()) > 0
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in clf.heads.parameters())
    assert clf.loss.targets.grad is None and clf.loss.codes.grad is None
    assert {'loss_code', 'loss_regress', 'target_cos', 'digit_acc', 'feat_norm'} <= set(clf.last)
    assert float(clf.last['g_feat_code']) > 0 and float(clf.last['g_feat_regress']) > 0    # the first call probes
    assert abs(float(clf.last['g_feat_code_over_reg']) - float(clf.last['g_feat_code']) / float(clf.last['g_feat_regress'])) < 1e-4

    frozen = torch.randn(N, D)                                                    # no gradient to the backbone
    loss_frozen = clf(frozen, labels)
    ref_code_frozen, _ = reference(clf, frozen, labels, codes, targets)
    loss_frozen.backward()
    assert torch.allclose(loss_frozen, ref_code_frozen, atol=1e-5), (loss_frozen, ref_code_frozen)
    assert frozen.grad is None                                                    # only the heads are trained
    assert float(clf.last['loss_regress']) == 0.0
    print('loss, gradients, frozen-backbone behaviour: ok  (code loss %.4f, regression %.4f, digit acc %.2f)'
          % (float(ref_code.detach()), float(ref_reg.detach()), float(clf.last['digit_acc'])))

    clf.save_pretrained(os.path.join(tmp, 'ckpt'), name='classifier.pt', rank=0)
    keys = list(clf.state_dict())
    assert keys and not any('targets' in k or 'codes' in k for k in keys), keys
    again = make()
    again.load_state_dict_from_path(os.path.join(tmp, 'ckpt'))
    assert all(torch.equal(a, b) for a, b in zip(clf.state_dict().values(), again.state_dict().values()))
    assert torch.allclose(again(feats, labels), loss.detach(), atol=1e-6)
    print('checkpoint round trip (heads only, strict load): ok  (%d tensors, %.1f thousand parameters)'
          % (len(keys), sum(p.numel() for p in clf.parameters()) / 1000))

    for bad in ({'num_digits': L + 1}, {'num_values': 3}):
        try:
            make(**bad)
        except AssertionError:
            pass
        else:
            raise AssertionError('mismatched config was accepted: %s' % bad)
    print('config guards (digit count, value range): ok')
    print('ALL GIF CLASSIFIER CHECKS PASSED')


if __name__ == '__main__':
    main()
