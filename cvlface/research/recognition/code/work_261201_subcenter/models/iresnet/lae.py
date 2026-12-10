"""Local Anchor Embedding (LAE) 的自写实现 (2026-12-01).

论文: Nizam Ud Din et al., "Local Anchor Embedding for Robust Face Recognition via
Progressive Global-Local Fusion", ICPR 2026 (LNCS 16820, pp.128-143). 作者未开源.

接法: 挂在骨干 body 输出的特征图 (512 x 7 x 7) 上, 与原输出层 (BN-Dropout-Flatten-Linear-BN) 并联,
     最终特征 = (1 - lambda) * 原输出 + lambda * LAE 输出, 见 IResNetModel.forward.

计算 (四步):
  1. K 个可学的"锚"向量 (每个 512 维); 每个空间位置拿自己的特征和 K 个锚算内积, 再除以温度 tau;
  2. 每个位置在 K 个锚之间做 softmax —— 这个位置"属于"哪个锚 (论文式 3);
  3. 每个锚把全图 49 个位置的特征按该权重收拢成一个描述向量 (论文式 4);
  4. K 个描述向量按全局可学比例 (softmax, 不随图片变) 合成一个 512 维向量 (论文式 5).

熵正则 (论文 3.4): 鼓励每个位置对各锚的注意力均匀一些, 防止所有锚塌到同一块区域.
  训练损失里减去 gamma * 平均熵, gamma 由 train_opt.py 每轮开始时写入 IResNetModel.lae_gamma.

与论文写法的两处差别 (论文没说、按原理定的, 汇报结果时要注明):
  (1) 每个锚的收拢结果除以它的总注意力权重, 是"加权平均"而不是论文式 4 的"加权和" ——
      否则分到位置多的锚数值更大, 式 6 的 lambda 不是字面上的混合比例;
  (2) LAE 输出过一层无仿射的 BatchNorm1d, 让它和原输出 (末尾也是这种 BN) 的模长同量级.
"""
import torch
from torch import nn


class LocalAnchorEmbedding(nn.Module):

    def __init__(self, dim=512, num_anchors=12, tau=1.0, init_std=0.01):
        super().__init__()
        self.dim = int(dim)
        self.num_anchors = int(num_anchors)
        self.tau = float(tau)
        self.init_std = float(init_std)
        self.anchors = nn.Parameter(torch.empty(self.num_anchors, self.dim))
        # 合成比例的 logits, 全 0 = 初始各锚等权
        self.mix = nn.Parameter(torch.zeros(self.num_anchors))
        self.bn = nn.BatchNorm1d(self.dim, affine=False)
        self.reset_parameters()
        # 训练时最近一次前向的 (熵, 最大锚占比). 熵带梯度, 供损失和日志用
        self.last_stats = None

    @torch.no_grad()
    def reset_parameters(self):
        # 锚小随机初始化: 初始各位置的注意力接近均匀, LAE 输出接近"全图平均", 不会一接上就把原输出带偏
        self.anchors.normal_(0.0, self.init_std)
        self.mix.zero_()
        self.bn.reset_running_stats()

    def forward(self, x):
        # x: [B, C, H, W], 训练时是 bf16 (autocast). 这部分计算量很小, 一律用 fp32
        feat = x.float()
        anchors = self.anchors.float()
        score = torch.einsum('kc,bchw->bkhw', anchors, feat) / self.tau
        attn = torch.softmax(score, dim=1)                                # 每个位置在 K 个锚之间归一
        desc = torch.einsum('bkhw,bchw->bkc', attn, feat)                 # 每个锚的加权和
        mass = attn.sum(dim=(2, 3)).clamp_min(1e-6)                       # [B, K] 每个锚分到的总权重
        desc = desc / mass.unsqueeze(-1)                                  # 加权平均
        weight = torch.softmax(self.mix.float(), dim=0)                   # [K] 全局合成比例
        out = torch.einsum('k,bkc->bc', weight, desc)
        if self.training:
            entropy = -(attn * torch.log(attn.clamp_min(1e-8))).sum(dim=1).mean()
            max_share = (mass.max(dim=1)[0] / mass.sum(dim=1)).mean()
            self.last_stats = (entropy, max_share)
        # 进 BN 之前转成 BN 统计量的精度: 训练时是 fp32 (数值不变); 评估链路把整个模型转成 fp16 导出 ONNX 时,
        # BN 的统计量也是 fp16, 上面按 fp32 算出来的 out 必须转过去, 否则精度不一致报错
        return self.bn(out.to(self.bn.running_mean.dtype))

    def extra_repr(self):
        return 'dim=%d, num_anchors=%d, tau=%g' % (self.dim, self.num_anchors, self.tau)
