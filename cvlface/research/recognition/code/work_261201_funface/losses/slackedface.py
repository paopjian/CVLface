import torch

from .adaface import AdaFaceLoss


class SlackedFaceLoss(AdaFaceLoss):
    """SlackedFace (BMVC 2023 oral): P-Norm 驱动的松弛角 margin。

    官方仓库 (github.com/chengyawlow/SlackedFace) 未发布任何代码, 本文件按论文实现:
        rho    = sigmoid(slope * cos_pos * (cos_pos - max_neg_cos))   # 嵌入接近度, slope=6
                 (易样本 x>0 -> rho~1; 撞界样本 pos~max_neg -> rho~0.5;
                  被负类压住的样本 x<0 -> rho~0)
        sigma  = clamp(||z|| / tau, max=1)                           # tau=100
        R      = sigma ** (1 - rho)                                  # P-Norm, in (0,1]
        R_hat  = clip((R - r_mean) / (r_std + eps), -1, 1)           # batch EMA 归一 (论文 Eq.6, 无 h)
        margin = cos(theta + m + eta * R_hat)                        # 纯角 margin (ArcFace 式)
                 R_hat=+1(可识别) -> m+eta(强调); R_hat=-1(不可识别) -> m-eta(降权防学噪声)
        reg    = reg_weight * mean(-log R)                           # 论文 Eq.9 正则 (lambda=0.1),
                                                                     # 经 last_reg_loss 由
                                                                     # PartialFC_V2.forward 加进总损失

    与论文的已知偏差 (详见 docs/try_261119.md):
      - s=64 (本栈 get_margin_loss 硬编码; 论文 60), 论文 m=0.5 保留;
      - max_neg 在 PFC 采样负类子集上取 (论文全类);
      - cos/rho 作用在 subcenter K=3 amax 折叠后的 logit 上 (天然"最难子中心"口径);
      - 不做 fast-HC (s1 冻结阶段已承担预训练+随机模块的校准角色);
      - tau=100 为论文对 CNN backbone 的通用默认, 未按 webface12m 范数分布重标。
    """

    def __init__(self, s, m, h, t_alpha, eta=0.1, tau=100.0, slope=6.0, reg_weight=0.1,
                 quality_scale=0, interclass_filtering_threshold=0):
        super().__init__(s, m, h, t_alpha,
                         quality_scale=quality_scale,
                         interclass_filtering_threshold=interclass_filtering_threshold)
        self.eta = eta
        self.tau = tau
        self.slope = slope
        self.reg_weight = reg_weight
        # R 的 batch EMA (论文 beta=0.99 => t_alpha=0.01); R in (0,1], 宽初值
        self.register_buffer('r_mean', torch.ones(1) * 0.5)
        self.register_buffer('r_std', torch.ones(1) * 0.5)
        self.last_reg_loss = None

    def forward(self, logits, labels, norms, batch_mean, batch_std):
        index_positive = torch.where(labels != -1)[0]

        if self.interclass_filtering_threshold > 0:
            with torch.no_grad():
                dirty = logits > self.interclass_filtering_threshold
                dirty = dirty.float()
                mask = torch.ones([index_positive.size(0), logits.size(1)], device=logits.device)
                mask.scatter_(1, labels[index_positive], 0)
                dirty[index_positive] *= mask
                tensor_mul = 1 - dirty
            logits = tensor_mul * logits

        safe_norms = torch.clip(norms, min=0.001, max=100)  # for stability
        safe_norms = safe_norms.clone().detach()

        # norm EMA 与 AdaFace 完全一致 (log/train/adaface_batch_* 与基线可对照)
        with torch.no_grad():
            mean = safe_norms.mean().detach()
            std = safe_norms.std().detach()
            batch_mean = mean * self.t_alpha + (1 - self.t_alpha) * batch_mean
            batch_std = std * self.t_alpha + (1 - self.t_alpha) * batch_std

        reg = None
        with torch.no_grad():
            if index_positive.numel() > 0:
                pos_logit = logits[index_positive, labels[index_positive].view(-1)].detach().clone()
                neg_cloned = logits.detach().clone()
                neg_cloned[index_positive, labels[index_positive].view(-1)] = -2.0
                max_negative, _ = neg_cloned.max(dim=1)

                # P-Norm (论文 Eq.3/4/5)
                pos_c = pos_logit.float().clamp_(-1 + 1e-7, 1 - 1e-7)
                neg_c = max_negative[index_positive].float().clamp_(-1 + 1e-7, 1 - 1e-7)
                rho = torch.sigmoid(self.slope * (pos_c * (pos_c - neg_c)))
                sigma = (safe_norms[index_positive].view(-1).float() / self.tau).clamp(max=1.0).clamp_min(1e-6)
                R = sigma.pow(1.0 - rho)  # (N_pos, 1) in (0,1]

                if R.numel() >= 2:  # 单样本 std=nan, 只更新均值
                    self.r_mean.copy_(self.r_mean * (1 - self.t_alpha) + R.mean() * self.t_alpha)
                    self.r_std.copy_(self.r_std * (1 - self.t_alpha) + R.std() * self.t_alpha)
                else:
                    self.r_mean.copy_(self.r_mean * (1 - self.t_alpha) + R.mean() * self.t_alpha)

                # 论文 Eq.6: 单位高斯归一后截断 [-1,1] (无 h 因子)
                r_hat = (R - self.r_mean) / (self.r_std + self.eps)
                r_hat = torch.clip(r_hat, -1., 1.).view(-1)

                # 论文 Eq.8: 纯角松弛 margin (ArcFace 式, 无加性项)
                delta = self.m + self.eta * r_hat
                target_logit = logits[index_positive, labels[index_positive].view(-1)]
                target_logit = target_logit.float().clamp_(-1 + 1e-7, 1 - 1e-7)
                target_logit.arccos_()
                margin_final_logit = (target_logit + delta).cos()
                margin_final_logit = margin_final_logit.type(logits.dtype)
                logits[index_positive, labels[index_positive].view(-1)] = margin_final_logit

                # 论文 Eq.9 正则项, 由 PartialFC_V2.forward 取走并入总损失
                if self.reg_weight > 0:
                    reg = self.reg_weight * (-torch.log(R.clamp_min(1e-6))).mean()

        # scale
        logits = logits * self.s
        if self.quality_scale != 0:
            margin_scaler = (safe_norms - batch_mean) / (batch_std + self.eps)
            margin_scaler = torch.clip(margin_scaler * self.h, -1, 1).view(-1)
            quality_scaler = torch.sigmoid(
                (margin_scaler + 2 * (0.5 - self.quality_scale)) * self.s
            )
            logits = logits * quality_scaler.view(-1, 1).to(logits.dtype)

        self.last_reg_loss = reg
        return logits, batch_mean, batch_std
