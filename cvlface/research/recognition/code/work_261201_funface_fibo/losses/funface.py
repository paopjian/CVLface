import torch

from .adaface import AdaFaceLoss


class FunFaceLoss(AdaFaceLoss):
    """FunFace: 在 AdaFace 自适应 margin 的系数里混入 Certainty Ratio (CR) 信号。

    移植自官方实现 github.com/LSIbabnikz/FunFace (MIT License, src/loss/funface.py):
        kappa = mixing_factor * cr_scaler + (1 - mixing_factor) * norm_scaler
        cr    = clamp(cos_pos, 0, 1) / (clamp(max_neg_cos, 0, 1) + cr_eps)
        cr_scaler 与 norm_scaler 同构: EMA 归一 * h 后截断 [-1, 1]

    注意 (论文-代码矛盾): 论文 Eq.10 写 kappa = lam*norm + (1-lam)*CR (lam=0.1 即
    CR 占 90%), 与官方代码方向相反; 此处以官方代码为准 (mixing_factor = CR 权重,
    默认 0.1), 如需验证论文方向把 yaml 里 mixing_factor 改成 0.9 即可。

    与官方单卡版的差异 (适配本栈 PartialFC_V2):
      - margin/CR 只作用于正样本行 (label != -1); 官方版全行 scatter, 在 -1 标签
        下会误写最后一列 (PFC 分片下必现 -1, 不能照抄);
      - CR 的 max_neg 在本 rank 采样负类子集上取 (sample_rate<1), 官方为全类;
      - norm 路径 eps 沿用本栈 1e-3, CR 路径用官方 cr_eps=1e-5;
      - CR EMA 挂在本类 buffer (cr_mean/cr_std), 随 classifier ckpt 自动持久化
        (margin_softmax 是 PartialFC 子模块)。
    """

    def __init__(self, s, m, h, t_alpha, mixing_factor=0.1, cr_eps=1e-5,
                 quality_scale=0, interclass_filtering_threshold=0):
        super().__init__(s, m, h, t_alpha,
                         quality_scale=quality_scale,
                         interclass_filtering_threshold=interclass_filtering_threshold)
        self.mixing_factor = mixing_factor
        self.cr_eps = cr_eps
        # CR EMA 初始化与官方一致 (mean=2, std=10)
        self.register_buffer('cr_mean', torch.ones(1) * 2)
        self.register_buffer('cr_std', torch.ones(1) * 10)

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

        # update batchmean batchstd
        with torch.no_grad():
            mean = safe_norms.mean().detach()
            std = safe_norms.std().detach()
            batch_mean = mean * self.t_alpha + (1 - self.t_alpha) * batch_mean
            batch_std = std * self.t_alpha + (1 - self.t_alpha) * batch_std

        margin_scaler = (safe_norms - batch_mean) / (batch_std + self.eps)  # 66% between -1, 1
        margin_scaler = margin_scaler * self.h  # 68% between -0.333 ,0.333 when h:0.333
        margin_scaler = torch.clip(margin_scaler, -1, 1).view(-1)
        norm_scaler_pos = margin_scaler[index_positive]

        # ---- Certainty Ratio (官方 funface.py 移植, 仅正样本行) ----
        cr_scaler = None
        with torch.no_grad():
            if index_positive.numel() > 0:
                pos_logit = logits[index_positive, labels[index_positive].view(-1)].detach().clone()
                neg_cloned = logits.detach().clone()
                neg_cloned[index_positive, labels[index_positive].view(-1)] = -self.cr_eps
                max_negative, _ = neg_cloned.max(dim=1)

                nccc = torch.clip(max_negative[index_positive, None], 0., 1.)
                pcc = torch.clip(pos_logit[:, None], 0., 1.)
                cr = pcc / (nccc + self.cr_eps)

                if cr.numel() >= 2:  # 单样本 std=nan, 只更新均值
                    mean_cr = cr.mean().detach()
                    std_cr = cr.std().detach()
                    self.cr_mean.copy_(self.cr_mean * (1 - self.t_alpha) + mean_cr * self.t_alpha)
                    self.cr_std.copy_(self.cr_std * (1 - self.t_alpha) + std_cr * self.t_alpha)
                else:
                    self.cr_mean.copy_(self.cr_mean * (1 - self.t_alpha) + cr.mean() * self.t_alpha)

                cr_scaler = (cr - self.cr_mean) / (self.cr_std + self.cr_eps)
                cr_scaler = cr_scaler * self.h
                cr_scaler = torch.clip(cr_scaler, -1., 1.).view(-1)

        if cr_scaler is not None:
            # 官方语义: mixing_factor = CR 权重 (与论文 Eq.10 写法相反, 见类 docstring)
            joint = self.mixing_factor * cr_scaler + (1 - self.mixing_factor) * norm_scaler_pos
        else:
            joint = norm_scaler_pos  # 本 rank 无正样本 (PFC 分片偶发), 退化为纯范数

        target_logit = logits[index_positive, labels[index_positive].view(-1)]

        #########
        with torch.no_grad():
            # g_angular
            # cosine 在 bf16 下可舍入到 |x|>1 (K>1 子中心 amax 放大该风险),
            # 不夹回 arccos 定义域会出 NaN 并经 backward 扩散到全部梯度
            target_logit = target_logit.float().clamp_(-1 + 1e-7, 1 - 1e-7)
            target_logit.arccos_()
            margin_final_logit = target_logit + (self.m * joint * -1)
            margin_final_logit.cos_()
            # g_additive
            margin_final_logit = margin_final_logit - (
                self.m + (self.m * joint)
            )
            # make margin_final_logit as same dtype as logits
            margin_final_logit = margin_final_logit.type(logits.dtype)
            logits[index_positive, labels[index_positive].view(-1)] = margin_final_logit

        # scale
        logits = logits * self.s
        if self.quality_scale != 0:
            # QGFace 质量门控: 低质量样本压低分类 logit, 让梯度集中在难样本上
            quality_scaler = torch.sigmoid(
                (margin_scaler + 2 * (0.5 - self.quality_scale)) * self.s
            )
            logits = logits * quality_scaler.view(-1, 1).to(logits.dtype)

        return logits, batch_mean, batch_std
