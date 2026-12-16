"""Text-only CPP refiner selection and the SDXL to SD1 RGB bridge."""
from dataclasses import dataclass, replace
from pathlib import Path
import math
import tempfile

import numpy as np

from modules.sd_cpp import BackendError


class Bridge:
    """Bound retained RGB buffers across the two phases of a refiner order."""

    def __init__(self, budget=128 * 1024**2):
        self.remaining = budget
        self.images = {}
        self.spill = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.images.clear()
        if self.spill is not None:
            self.spill.close()

    def __setitem__(self, index, image):
        if image.nbytes <= self.remaining:
            self.images[index] = image
            self.remaining -= image.nbytes
            return
        if self.spill is None:
            self.spill = tempfile.TemporaryFile()
        self.images[index] = self.spill.tell()
        np.save(self.spill, image, allow_pickle=False)

    def pop(self, index):
        image = self.images.pop(index, None)
        if isinstance(image, int):
            self.spill.seek(image)
            return np.load(self.spill, allow_pickle=False)
        return image


@dataclass(frozen=True)
class Refiner:
    path: Path
    sd1: bool


def checkpoints(job, folders, compare):
    from modules.sd_cpp import local_checkpoint

    model, sd1 = local_checkpoint(job.base_model_name, folders)
    refine = job.refiner_model_name != 'None'
    if not sd1 and not refine:
        return model, False, None
    if sd1 and refine:
        raise BackendError('Use an SDXL base with an SD 1.5 refiner, or an SD 1.5 base without a refiner.')
    if not refine:
        if compare:
            raise BackendError('Compare requires an SDXL checkpoint.')
        return model, True, None
    if compare or job.input_image_checkbox or job.enhance_checkbox:
        raise BackendError('CPP refiners require text to image without Compare, Input Image or Enhance.')
    refiner, is_sd1 = local_checkpoint(job.refiner_model_name, folders, encoder=True)
    if job.cpp_ucache:
        raise BackendError('Disable UCache when using a CPP refiner.')
    if model == refiner:
        raise BackendError('Select a different checkpoint for the refiner or set it to None.')
    return model, False, Refiner(refiner, is_sd1)


def split_schedule(request, switch):
    """Match Classic's forced final base step and 1.4x remaining noise levels."""
    if not 1 <= switch < request.steps:
        raise BackendError('Move Refiner Switch At earlier. Both models need at least one step.')
    count = request.steps + int(request.sampler == 'dpm_2')
    betas = np.linspace(math.sqrt(.00085), math.sqrt(.012), 1000) ** 2
    alphas = np.cumprod(1. - betas)
    sigmas = np.sqrt((1. - alphas) / alphas)
    high, low = sigmas[-1], sigmas[0]
    if request.scheduler == 'karras':
        levels = np.linspace(high ** (1 / 7), low ** (1 / 7), count) ** 7
    elif request.scheduler == 'exponential':
        levels = np.geomspace(high, low, count)
    elif request.scheduler in ('normal', 'sgm_uniform'):
        positions = np.linspace(999, 0, count, endpoint=request.scheduler == 'normal')
        levels = np.exp(np.interp(positions, np.arange(1000), np.log(sigmas)))
    else:
        raise BackendError('For an SD 1.5 refiner use Karras, normal, sgm_uniform or exponential.')
    return (tuple(map(float, levels[:switch])) + (0.,),
            tuple(map(float, 1.4 * levels[switch:request.steps])) + (0.,))


def split(request, refiner, switch, refiner_loras=()):
    base, tail = split_schedule(request, switch)
    first = replace(request, steps=switch, split_sigmas=base)
    # SDXL adapters and its optional external VAE belong exclusively to the base.
    # The caller supplies the in-memory RGB bridge only after the first pass.
    second = replace(request, checkpoint=refiner, sd1=True, loras=refiner_loras, vae=None,
                     steps=request.steps - switch, split_sigmas=tail,
                     seed=(request.seed + 1) % (1 << 63))
    return first, second
