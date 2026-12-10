import torch
import torch.distributed as dist

from .adaface import AdaFaceLoss


class DQMFaceLoss(AdaFaceLoss):
    """DQM-Face (arXiv 2609.02644) dual quality margin loss, adapted to the
    PartialFC logit-postprocessor API of this workspace.

    Structure (paper Eq.2/3/7/8/9):
      q      = alpha * q_sem + (1 - alpha) * q_mag          (dual quality)
      q_sem  = refiner(x * gate(x))  squeeze-and-excitation semantic branch
      q_mag  = (clamp(||x||, l_a, u_a) - l_a) / (u_a - l_a)  magnitude branch
      m1     = (u_m - l_m) * q + l_m                          (attraction margin)
      target logit     = cos(theta + m1)
      non-target logit = cos(theta - m2)                      (repulsion margin)
      loss   = CE + lambda_g * mean(1/||x|| + ||x||/u_a)      (magnitude reg)

    Deviations from the official release, each with a reason:
      * refiner uses LayerNorm instead of BatchNorm1d — the PFC classifier runs
        outside DDP (weights are sharded), BN running stats would silently
        diverge across ranks;
      * quality-module parameters are gradient-synced manually via
        register_post_accumulate_grad_hook + all_reduce — the official code
        never syncs them, training 8 divergent replicas;
      * the magnitude regularization keeps its gradient (the official code
        computes it on detached norms, making lambda_g inert);
      * default lambda_g=0.0 and l_a/u_a calibrated to the measured norm band
        of adaface_ir101_webface12m on train_rec_v2 (mean 23.5, p5 20.4,
        p95 26.8). The paper's 1/||x||+||x||/u_a optimum sits at sqrt(u_a)~10.5,
        which would deflate the pretrained norm semantics of a finetune start.
        l_a=20/u_a=27 make q_mag actually span [0,1] over the observed band.
    """

    def __init__(self, s, m, h, t_alpha,
                 alpha=0.5, l_m=0.35, u_m=0.8, m2=0.05,
                 l_a=20.0, u_a=27.0, lambda_g=0.0, embed_dim=512,
                 interclass_filtering_threshold=0):
        super().__init__(s, m, h, t_alpha,
                         quality_scale=0,
                         interclass_filtering_threshold=interclass_filtering_threshold)
        self.alpha = alpha
        self.l_m = l_m
        self.u_m = u_m
        self.m2 = m2
        self.l_a = l_a
        self.u_a = u_a
        self.lambda_g = lambda_g

        # Branch 1: SE-style gate over the embedding (semantic attention)
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, embed_dim // 16),
            torch.nn.GELU(),
            torch.nn.Linear(embed_dim // 16, embed_dim),
            torch.nn.Sigmoid(),
        )
        # Branch 2: semantic quality regressor -> [0,1]
        self.refiner = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, 128),
            torch.nn.LayerNorm(128),
            torch.nn.GELU(),
            torch.nn.Linear(128, 1),
            torch.nn.Sigmoid(),
        )
        self._hooks_installed = False
        self.last_q_mean = 0.0

    # ---- cross-rank gradient sync (classifier is NOT DDP-wrapped) ----
    def _install_grad_sync(self):
        if self._hooks_installed:
            return
        self._hooks_installed = True
        if not (dist.is_available() and dist.is_initialized()):
            return
        world = dist.get_world_size()
        if world <= 1:
            return

        def _sync_grad(param):
            if param.grad is None:
                return
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world)

        for p in self.gate.parameters():
            p.register_post_accumulate_grad_hook(_sync_grad)
        for p in self.refiner.parameters():
            p.register_post_accumulate_grad_hook(_sync_grad)

    def forward(self, logits, labels, norms, batch_mean, batch_std, embeddings=None):
        assert embeddings is not None, "DQMFaceLoss requires the (gathered) embeddings"
        self._install_grad_sync()
        index_positive = torch.where(labels != -1)[0]

        # ---- dual quality score, fp32, gradient flows into gate/refiner ----
        # embeddings are detached: quality steers the margin but must not shape
        # the backbone directly (official DQM choice); backbone norm learning
        # comes from the CE/regularization terms only.
        with torch.autocast(device_type="cuda", enabled=False):
            x = embeddings.detach().float()
            q_mag = (x.norm(p=2, dim=1, keepdim=True).clamp(self.l_a, self.u_a) - self.l_a) \
                / (self.u_a - self.l_a)
            q_sem = self.refiner(x * self.gate(x))
            q = self.alpha * q_sem + (1.0 - self.alpha) * q_mag
            m1 = (self.u_m - self.l_m) * q + self.l_m

            # ---- repulsion margin on all logits (no grad: m2 is constant) ----
            theta = torch.acos(logits.float().clamp(-1 + 1e-7, 1 - 1e-7))
            new_logits = torch.cos(theta - self.m2)

            # ---- attraction margin on target logits (grad -> quality module) ----
            t_theta = theta[index_positive, labels[index_positive]]
            target_new = torch.cos(t_theta + m1[index_positive].view(-1))
            new_logits = new_logits.index_put(
                (index_positive, labels[index_positive]), target_new)

            logits = (new_logits * self.s).to(logits.dtype)

        self.last_q_mean = float(q.mean().item())

        # ---- magnitude regularization (gradient kept, paper intent) ----
        extra_reg = None
        if self.lambda_g > 0:
            n = norms.float()
            extra_reg = self.lambda_g * torch.mean(1.0 / (n + 1e-4) + n / self.u_a)

        return logits, batch_mean, batch_std, extra_reg
