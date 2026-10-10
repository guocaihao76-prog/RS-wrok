import torch


def reduce_loss(loss, reduction):
    """Reduce element-wise loss."""
    if reduction == 'none':
        return loss
    if reduction == 'mean':
        return loss.mean()
    if reduction == 'sum':
        return loss.sum()
    raise ValueError(f'Unsupported reduction mode: {reduction}.')


def weight_reduce_loss(loss, weight=None, reduction='mean'):
    """Apply element-wise weight and reduce loss."""
    if weight is not None:
        loss = loss * weight
    return reduce_loss(loss, reduction)


def weighted_loss(loss_func):
    """Decorator for element-wise loss functions."""

    def wrapper(pred, target, weight=None, reduction='mean', **kwargs):
        loss = loss_func(pred, target, **kwargs)
        return weight_reduce_loss(loss, weight, reduction)

    return wrapper