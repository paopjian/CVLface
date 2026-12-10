from .margin_loss import CombinedMarginLoss
from .adaface import AdaFaceLoss
from .funface import FunFaceLoss
from .slackedface import SlackedFaceLoss
from .qgface import QGFaceLoss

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
    elif loss_config.margin_loss_name == 'funface':
        margin_loss = FunFaceLoss(
            64,
            m=loss_config.m,
            h=loss_config.h,
            t_alpha=loss_config.t_alpha,
            mixing_factor=getattr(loss_config, 'mixing_factor', 0.1),
            cr_eps=getattr(loss_config, 'cr_eps', 1e-5),
            quality_scale=getattr(loss_config, 'quality_scale', 0),
            interclass_filtering_threshold=loss_config.interclass_filtering_threshold
        )
    elif loss_config.margin_loss_name == 'slackedface':
        margin_loss = SlackedFaceLoss(
            64,
            m=loss_config.m,
            h=loss_config.h,
            t_alpha=loss_config.t_alpha,
            eta=getattr(loss_config, 'eta', 0.1),
            tau=getattr(loss_config, 'tau', 100.0),
            slope=getattr(loss_config, 'slope', 6.0),
            reg_weight=getattr(loss_config, 'reg_weight', 0.1),
            quality_scale=getattr(loss_config, 'quality_scale', 0),
            interclass_filtering_threshold=loss_config.interclass_filtering_threshold
        )
    elif loss_config.margin_loss_name == 'none':
        margin_loss = None
    else:
        raise ValueError("Not implemented loss margin_loss_name")
    return margin_loss

