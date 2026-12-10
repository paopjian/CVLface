import torch
import torch.nn as nn
import torch.nn.functional as F


class GIFLoss(nn.Module):
    """GIF training objective (arXiv 2505.03012, Eq. 7, 8 and 10).

    The backbone feature is L2-normalised and then supervised two ways at once:
      * code prediction: every head answers one "which digit" question about the identity's
        address code with a v-way softmax over cosine logits; plain cross-entropy, no margin;
      * regression: the feature is pulled onto the identity's fixed code vector,
        0.5 * (cosine - 1)^2, no pushing between identities because the targets are fixed and
        already spread out.
    total = w_code * sum_j CE_j + w_regress * regression.
    The paper uses equal weights but does not give the cosine scale of the heads, and the two
    terms are not comparable by their loss values: with scale 16 and five digits the code term
    pushed the backbone about 40-137 times harder than the regression term (first try_GIF run,
    2026-11-27), which collapsed different identities together. So the weights are set from a
    measured gradient ratio, and every `probe_every` calls the loss measures for the log how hard
    each weighted term alone pushes the normalised feature: the norm of its gradient with respect
    to that feature (a probe through the heads only, it does not touch the backbone graph).
    The code vectors and address codes are fixed tables: buffers that are not saved with the
    checkpoint (they are loaded from the paths in the classifier config every time).
    """

    def __init__(self, targets, codes, scale, w_code, w_regress, probe_every=200):
        super().__init__()
        assert targets.shape[0] == codes.shape[0] and targets.dtype == torch.float32
        self.register_buffer('targets', targets, persistent=False)   # (m, d) unit norm
        self.register_buffer('codes', codes, persistent=False)       # (m, l) int64, values in [0, v)
        self.scale = scale
        self.w_code = w_code
        self.w_regress = w_regress
        self.probe_every = probe_every
        self.calls = 0
        self.stats = {}

    def forward(self, feats, labels, heads, train_backbone):
        """feats: (n, d) backbone features (any norm, any float dtype); labels: (n,) identity ids;
        heads: modules mapping the normalised feature to (n, v) logits; train_backbone: whether a
        gradient can reach the backbone (the regression term only acts on the backbone, so it is
        left out of the loss while the backbone is frozen)."""
        z = F.normalize(feats.float(), dim=1)
        code = self.codes[labels]

        def code_loss(zz):
            return sum(F.cross_entropy(head(zz), code[:, j]) for j, head in enumerate(heads))   # sum, lambda_j = 1

        def regress_loss(zz):
            return 0.5 * ((zz * self.targets[labels]).sum(1) - 1).pow(2).mean()

        loss_code = code_loss(z)
        loss_reg = regress_loss(z)
        loss = self.w_code * loss_code
        if train_backbone:
            loss = loss + self.w_regress * loss_reg
        self.calls += 1
        with torch.no_grad():
            hit = sum((head(z).argmax(1) == code[:, j]).float() for j, head in enumerate(heads))
            self.stats = {'loss_code': loss_code.detach() * self.w_code,
                          'loss_regress': loss_reg.detach() * self.w_regress if train_backbone else z.new_zeros(()),
                          'target_cos': (z * self.targets[labels]).sum(1).mean(),
                          'digit_acc': hit.mean() / len(heads),
                          'feat_norm': feats.detach().float().norm(dim=1).mean()}
        if self.calls % self.probe_every == 1:
            with torch.enable_grad():
                probe = z.detach().requires_grad_(True)
                g_code = torch.autograd.grad(self.w_code * code_loss(probe), probe)[0].norm()
                g_reg = torch.autograd.grad(self.w_regress * regress_loss(probe), probe)[0].norm()
            self.stats.update(g_feat_code=g_code.detach(), g_feat_regress=g_reg.detach(),
                              g_feat_code_over_reg=g_code.detach() / g_reg.detach().clamp_min(1e-12))
        return loss
