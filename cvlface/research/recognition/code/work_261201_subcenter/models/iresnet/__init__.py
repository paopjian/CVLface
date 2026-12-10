from ..base import BaseModel
from .model import IR_101, IR_50, IR_18
from .lae import LocalAnchorEmbedding
from torchvision import transforms
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


def _select(cfg, key, default=None):
    """模型配置里的可选键 (DictConfig 是 struct 模式, 缺键时 select 返回 None 而不报错)."""
    value = OmegaConf.select(cfg, key) if cfg is not None else None
    return default if value is None else value


class IResNetModel(BaseModel):

    """
    A class representing a model for IResNet architectures. It supports creating
    models with specific configurations such as IR_50 and IR_101.

    模型配置带 lae 段时 (configs/v1_ir101_lae.yaml), 在原输出层旁并联一个 Local Anchor Embedding
    分支 (models/iresnet/lae.py); 没有 lae 段的配置, 行为与改动前逐元素相同.

    Attributes:
        net (torch.nn.Module): The IResNet network (either IR_50 or IR_101).
        config (object): The configuration object with model specifications.
    """


    def __init__(self, net, config):
        super(IResNetModel, self).__init__(config)
        self.net = net
        self.config = config
        lae = _select(config, 'lae')
        self.lae = None
        if lae is not None and bool(_select(lae, 'enabled', True)):
            self.lae = LocalAnchorEmbedding(
                dim=int(config.output_dim),
                num_anchors=int(_select(lae, 'num_anchors', 12)),
                tau=float(_select(lae, 'tau', 1.0)),
                init_std=float(_select(lae, 'init_std', 0.01)),
            )
            # 当前混合比例 lambda 与熵正则系数 gamma. 存成 buffer, 随 checkpoint 落盘: 评估某一轮的
            # checkpoint 时, 用的就是那一轮训练时的 lambda. train_opt.py 每轮开始时按 lae 段的日程改写.
            self.register_buffer('lae_lambda', torch.tensor(float(_select(lae, 'lambda_start', 0.1))))
            self.register_buffer('lae_gamma', torch.zeros(()))
        # 训练时最近一次前向的统计量 (都已 detach), 仅供 train_opt.py 写日志
        self.last_lae_stats = None

    @classmethod
    def from_config(cls, config):
        if config.name == 'ir50':
            net = IR_50(input_size=(112,112), output_dim=config.output_dim)
        elif config.name == 'ir101':
            net = IR_101(input_size=(112,112), output_dim=config.output_dim)
        elif config.name == 'ir18':
            net = IR_18(input_size=(112,112), output_dim=config.output_dim)
        else:
            raise NotImplementedError

        model = cls(net, config)
        model.eval()
        return model

    def forward(self, x):
        if self.input_color_flip:
            x = x.flip(1)
        if self.lae is None:
            return self.net(x)
        # LAE: 原输出层与 LAE 并联. input_layer / body / output_layer 的 forward 已被
        # compile_backbone 换成分段编译版, 这里照常调用, 编译区与不加 LAE 时完全相同.
        net = self.net
        if net.flip:
            x = x.flip(1)
        feat = net.body(net.input_layer(x))
        main = net.output_layer(feat)
        lae_out = self.lae(feat)
        lam = self.lae_lambda.to(main.dtype)
        out = (1 - lam) * main + lam * lae_out.to(main.dtype)
        if self.training:
            self.last_lae_stats = self._lae_stats(main, lae_out, out)
        return out

    @torch.no_grad()
    def _lae_stats(self, main, lae_out, out):
        if self.lae.last_stats is None:
            return None
        entropy, max_share = self.lae.last_stats
        m = main.detach().float()
        l = lae_out.detach().float()
        o = out.detach().float()
        return {
            'entropy': entropy.detach(),
            'max_anchor_share': max_share.detach(),
            'cos_main_lae': F.cosine_similarity(m, l, dim=1).mean(),
            'norm_main': m.norm(dim=1).mean(),
            'norm_lae': l.norm(dim=1).mean(),
            'norm_fused': o.norm(dim=1).mean(),
        }

    def lae_set_epoch(self, epoch):
        """按 lae 段的日程设置本轮的 lambda 与 gamma. train_opt.py 每轮开始时在各 rank 上各调一次,
        算出的值相同. lambda 从 lambda_start 线性升到 lambda_end (第 ramp_epochs 轮到顶, 之后不变);
        gamma 同步从 0 线性升到 gamma_max."""
        if self.lae is None:
            return
        lae = self.config.lae
        start = float(_select(lae, 'lambda_start', 0.1))
        end = float(_select(lae, 'lambda_end', 0.5))
        ramp = max(int(_select(lae, 'ramp_epochs', 1)), 1)
        gamma_max = float(_select(lae, 'gamma_max', 0.01))
        progress = min(int(epoch), ramp) / ramp
        self.lae_lambda.fill_(start + (end - start) * progress)
        self.lae_gamma.fill_(gamma_max * progress)

    def lae_entropy(self):
        """最近一次训练前向的注意力熵 (带梯度). 没有时返回 None."""
        if self.lae is None or self.lae.last_stats is None:
            return None
        return self.lae.last_stats[0]

    def lae_clear(self):
        """丢掉上一批的统计量 (外部评估前腾显存用)."""
        self.last_lae_stats = None
        if self.lae is not None:
            self.lae.last_stats = None

    def make_train_transform(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        return transform

    def make_test_transform(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        return transform

def load_model(model_config):
    model = IResNetModel.from_config(model_config)
    return model
