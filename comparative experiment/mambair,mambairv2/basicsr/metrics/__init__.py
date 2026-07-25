from copy import deepcopy

from basicsr.utils.registry import METRIC_REGISTRY
# [修改] 引入 calculate_rmse
from .psnr_ssim import calculate_psnr, calculate_ssim, calculate_rmse
# [修改] 添加 calculate_lpips
from .psnr_ssim import calculate_lpips
# [修改] 添加到 __all__
__all__ = ['calculate_psnr', 'calculate_ssim', 'calculate_rmse', 'calculate_lpips']


def calculate_metric(data, opt):
    """Calculate metric from data and options.

    Args:
        opt (dict): Configuration. It must contain:
            type (str): Model type.
    """
    opt = deepcopy(opt)
    metric_type = opt.pop('type')
    metric = METRIC_REGISTRY.get(metric_type)(**data, **opt)
    return metric