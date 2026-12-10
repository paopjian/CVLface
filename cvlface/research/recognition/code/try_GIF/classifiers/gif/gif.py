import os
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from classifiers.base import BaseClassifier
from classifiers.base.utils import load_state_dict_from_path
from general_utils.os_utils import natural_sort
from losses.gif import GIFLoss


class DigitHead(nn.Module):
    """One "which digit is it" head of GIF (paper Eq. 7): a small MLP on the normalised feature
    (two hidden layers of the feature width, ReLU) followed by a v-way cosine classifier. Returns
    cosine logits scaled by `scale`; the cross-entropy is applied by GIFLoss."""

    def __init__(self, dim, values, hidden, scale):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.weight = nn.Parameter(torch.empty(values, dim))
        nn.init.normal_(self.weight, std=0.01)
        self.scale = scale

    def forward(self, z):
        h = F.normalize(self.mlp(z), dim=1)
        return F.linear(h, F.normalize(self.weight, dim=1)) * self.scale


class GIFClassifier(BaseClassifier):
    """GIF's replacement for the (Partial FC) classifier: the digit heads plus the fixed tables
    of code vectors and address codes. forward(feats, labels) returns the training loss. The heads
    are replicated on every rank (a few million parameters), so unlike Partial FC this classifier is
    trained with plain DDP; the fixed tables are buffers that are not part of the checkpoint."""

    def __init__(self, heads, loss, config, rank, world_size):
        super(GIFClassifier, self).__init__(config)
        self.heads = nn.ModuleList(heads)
        self.loss = loss
        self.rank = rank
        self.world_size = world_size
        self.apply_ddp = True
        self.clip_grads = True

    @classmethod
    def from_config(cls, classifier_cfg, margin_loss_fn, model_cfg, num_classes, rank, world_size):
        targets = torch.from_numpy(np.load(classifier_cfg.targets)).float()
        codes = torch.from_numpy(np.ascontiguousarray(np.load(classifier_cfg.codes))).long()
        assert targets.ndim == 2 and codes.ndim == 2, 'targets must be (identities, dim), codes (identities, digits)'
        assert targets.shape[0] == num_classes and codes.shape[0] == num_classes, \
            'tables hold %d / %d identities, the dataset has %d' % (targets.shape[0], codes.shape[0], num_classes)
        assert codes.shape[1] == classifier_cfg.num_digits and int(codes.max()) < classifier_cfg.num_values \
            and int(codes.min()) >= 0, 'codes do not match num_digits / num_values'
        assert targets.shape[1] == model_cfg.output_dim, 'code vectors must have the feature dimension'
        if rank == 0:
            print('GIF classifier: %d identities, %d digits x %d values, tables %s %s' % (
                num_classes, codes.shape[1], classifier_cfg.num_values, tuple(targets.shape), tuple(codes.shape)))
        heads = [DigitHead(model_cfg.output_dim, classifier_cfg.num_values, classifier_cfg.hidden_dim,
                           classifier_cfg.scale) for _ in range(classifier_cfg.num_digits)]
        loss = GIFLoss(targets, codes, classifier_cfg.scale, classifier_cfg.w_code, classifier_cfg.w_regress)
        return cls(heads, loss, classifier_cfg, rank, world_size)

    def forward(self, feats, labels):
        loss = self.loss(feats, labels, self.heads, train_backbone=feats.requires_grad)
        self.last = self.loss.stats
        return loss

    def load_state_dict_from_path(self, pretrained_model_path):
        """The heads are the same on every rank, so any rank's checkpoint file fits any world size."""
        files = natural_sort([name for name in os.listdir(pretrained_model_path)
                              if name.startswith('classifier_rank') and name.endswith('.pt')])
        assert files, 'no classifier checkpoint in %s' % pretrained_model_path
        state_dict = load_state_dict_from_path(os.path.join(pretrained_model_path, files[0]))
        result = self.load_state_dict(state_dict, strict=True)
        print('loaded GIF heads from %s (%s):' % (pretrained_model_path, files[0]), result)
