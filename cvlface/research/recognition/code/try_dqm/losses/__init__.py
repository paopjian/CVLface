from .margin_loss import CombinedMarginLoss
from .adaface import AdaFaceLoss
from .qgface import QGFaceLoss
from .dqmface import DQMFaceLoss

def get_margin_loss(loss_config):
    if loss_config.margin_loss_name == 'margin':
        margin_loss = CombinedMarginLoss(
            64,
            loss_config.margin_list[0],
            loss_config.margin_list[1],
            loss_config.margin_list[2],
            loss_config.interclass_filtering_threshold
        )
    elif loss_config.margin_loss_name == 'adaface':
        margin_loss = AdaFaceLoss(
            64,
            m=loss_config.m,
            h=loss_config.h,
            t_alpha=loss_config.t_alpha,
            quality_scale=getattr(loss_config, 'quality_scale', 0),
            interclass_filtering_threshold=loss_config.interclass_filtering_threshold
        )
    elif loss_config.margin_loss_name == 'dqmface':
        margin_loss = DQMFaceLoss(
            64,
            m=loss_config.m,
            h=loss_config.h,
            t_alpha=loss_config.t_alpha,
            alpha=getattr(loss_config, 'alpha', 0.5),
            l_m=getattr(loss_config, 'l_m', 0.35),
            u_m=getattr(loss_config, 'u_m', 0.8),
            m2=getattr(loss_config, 'm2', 0.05),
            l_a=getattr(loss_config, 'l_a', 20.0),
            u_a=getattr(loss_config, 'u_a', 27.0),
            lambda_g=getattr(loss_config, 'lambda_g', 0.0),
            embed_dim=getattr(loss_config, 'embed_dim', 512),
            interclass_filtering_threshold=loss_config.interclass_filtering_threshold
        )
    elif loss_config.margin_loss_name == 'none':
        margin_loss = None
    else:
        raise ValueError("Not implemented loss margin_loss_name")
    return margin_loss

