import importlib
import warnings
from copy import deepcopy
from os import path as osp

from basicsr.utils import get_root_logger, scandir
from basicsr.utils.registry import ARCH_REGISTRY

__all__ = ['build_network']

# automatically scan and import arch modules for registry
# scan all the files under the 'archs' folder and collect files ending with
# '_arch.py'
arch_folder = osp.dirname(osp.abspath(__file__))
arch_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(arch_folder) if v.endswith('_arch.py')]
# Import every architecture whose dependencies are available.  The repository
# contains both Mamba and standard-operator CNN models; a missing optional
# Mamba kernel must not prevent the CNN models from being constructed.
ARCH_IMPORT_ERRORS = {}
_arch_modules = []
for file_name in arch_filenames:
    try:
        _arch_modules.append(importlib.import_module(f'basicsr.archs.{file_name}'))
    except ModuleNotFoundError as error:
        missing_root = (error.name or '').split('.')[0]
        if missing_root != 'mamba_ssm':
            raise
        ARCH_IMPORT_ERRORS[file_name] = str(error)
        warnings.warn(
            f'Skipping basicsr.archs.{file_name}: optional dependency '
            f'{error.name!r} is unavailable.',
            RuntimeWarning,
            stacklevel=2)


def build_network(opt):
    opt = deepcopy(opt)
    network_type = opt.pop('type')
    net = ARCH_REGISTRY.get(network_type)(**opt)
    logger = get_root_logger()
    logger.info(f'Network [{net.__class__.__name__}] is created.')
    return net
