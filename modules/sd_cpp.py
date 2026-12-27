"""Optional, local stable-diffusion.cpp renderer. Never load a CLI from a UI value."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.sd_cpp_finish import HighRes
    from modules.sd_cpp_inpaint import Inpaint
    from modules.sd_cpp_ip import ImagePrompts

import numpy as np
from PIL import Image
from modules.flags import MAX_SAMPLING_STEPS
from modules.sd_cpp_session import library_for, session
from modules.sd_cpp_helper import CPP_VERSION, WORKFLOW_COMMITS


NATIVE = 'Fooocus'
ADVANCED = 'Fooocus Advanced 0.9.4'
SD_CPP = 'stable-diffusion.cpp'
Z_IMAGE = 'Z-Image Turbo (CPP)'
FLUX_KLEIN = 'FLUX.2 Klein 4B (CPP)'
FLUX3_KLEIN = 'FLUX.3 Image Klein (CPP)'
KREA_TURBO = 'Krea 2 Turbo (CPP)'
FLUX_BACKENDS = (FLUX_KLEIN, FLUX3_KLEIN)
REFERENCE_BACKENDS = (*FLUX_BACKENDS, KREA_TURBO)
MASK_REFERENCE_BACKENDS = (*REFERENCE_BACKENDS, Z_IMAGE)
# Model-specific defaults. The flux2 scheduler is not an SDXL scheduler.
SPLIT_BACKENDS = {Z_IMAGE: (8, 'normal'), FLUX_KLEIN: (4, 'flux2'), FLUX3_KLEIN: (16, 'normal'),
                  KREA_TURBO: (8, 'normal')}
COMPARE = 'Compare SDXL (one pair)'

# Shared by the CLI and C API. Use conservative UCache settings on SDXL.
UCACHE_THRESHOLD, UCACHE_START, UCACHE_END = .25, .2, .8
VAE_TILE_SIZE, VAE_TILE_OVERLAP = 640, .125

SAMPLERS = {
    'euler': 'euler', 'euler_ancestral': 'euler_a', 'heun': 'heun',
    'dpm_2': 'dpm2', 'dpmpp_2s_ancestral': 'dpm++2s_a',
    'dpmpp_2m': 'dpm++2m', 'dpmpp_2m_sde': 'dpm++2m_sde',
    'dpmpp_2m_sde_gpu': 'dpm++2m_sde_bt', 'lms': 'lms', 'lcm': 'lcm', 'tcd': 'tcd',
    # Fooocus sampler_object("ddim") uses Euler with a separate inpaint noise rule.
    'ddim': 'euler',
    'dpmpp_2m_v2': 'dpm++2mv2',
    'ipndm': 'ipndm', 'ipndm_v': 'ipndm_v', 'ddim_trailing': 'ddim_trailing',
    'res_multistep': 'res_multistep', 'res_2s': 'res_2s', 'er_sde': 'er_sde',
    'euler_cfg_pp': 'euler_cfg_pp', 'euler_a_cfg_pp': 'euler_a_cfg_pp', 'euler_ge': 'euler_ge',
}
SCHEDULERS = {
    'normal': 'discrete', 'karras': 'karras', 'exponential': 'exponential',
    'sgm_uniform': 'sgm_uniform', 'simple': 'simple', 'align_your_steps': 'ays', 'lcm': 'lcm',
    'ddim_uniform': None, 'turbo': None, 'tcd': None,
}


class BackendError(Exception):
    pass


class Cancelled(Exception):
    pass


# Human-readable labels for every speed mode that keeps full CFG guidance.
# cfg60 reports through cfg_cutoff instead and needs no label here.
SPEED_LABELS = {
    'int8': 'INT8',
    'sage': 'SageAttention',
    'spectrum': 'Spectrum Light',
    'int8-spectrum': 'INT8 + Spectrum Light',
    'sage-spectrum': 'SageAttention + Spectrum Light',
}
SPEED_MODES = frozenset(('cfg60', *SPEED_LABELS))


def validate_speed_environment():
    """Reject typos instead of silently benchmarking the regular path."""
    if os.environ.get('FOOOCUS_CPP_DEVICE') != 'cuda':
        return
    mode = os.environ.get('FOOOCUS_CPP_SPEED')
    if mode and mode != 'none' and mode not in SPEED_MODES:
        raise BackendError('Invalid FOOOCUS_CPP_SPEED=' + mode + '. Expected none, cfg60, sage, int8, '
                           'spectrum, int8-spectrum or sage-spectrum.')


def variation_only(job):
    """Only these Enhance stages prepare pixels without a detector or an upscaler."""
    from modules.flags import strong_variation, subtle_variation
    return (job.enhance_checkbox and not job.enhance_ctrls
            and job.enhance_uov_method.casefold() in (strong_variation.casefold(), subtle_variation.casefold()))


def compare_diagnostics():
    # The portable CUDA launcher pins a CLI with the required debug format.
    enabled = os.environ.get('FOOOCUS_CPP_PROFILE')
    return enabled == '1' or (enabled is None and os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda')


def custom_sigmas(scheduler, steps, sampler):
    """Fooocus SDXL schedules missing from the CLI's named schedulers."""
    # The native Karras/exponential ramp divides by (schedule_steps - 1).
    # Explicit SD 1.5 refiner sigmas bypass this function and can be one step.
    if steps == 1 and scheduler in ('karras', 'exponential'):
        raise BackendError('Karras and exponential need at least 2 schedule steps in CPP. '
                           'Increase Steps or choose the normal scheduler.')
    if SCHEDULERS[scheduler] is not None:
        return None
    count = steps + int(sampler == 'dpm_2')
    if scheduler == 'turbo' and count > 10:
        raise BackendError('Turbo needs at most 10 schedule steps including denoising and the extra DPM2 step.')
    if count > 999:
        raise BackendError('Increase denoising strength or use a built-in sd-cli schedule such as Karras.')
    betas = np.linspace(math.sqrt(.00085), math.sqrt(.012), 1000) ** 2
    alphas = np.cumprod(1. - betas)
    sigmas = np.sqrt((1. - alphas) / alphas)
    if scheduler == 'turbo':
        values = sigmas[999::-100]
    elif scheduler == 'ddim_uniform':
        # Preserve Forward's established CPP schedule: floor stride, reverse,
        # then truncate to the requested steps. Classic's while-loop can emit
        # one extra sigma for non-divisors; aligning them is a separate product
        # decision because it changes existing CPP images.
        values = sigmas[1::1000 // count][::-1]
    else:
        # ModelSamplingDiscreteDistilled with 50 timesteps and SGM uniform.
        positions = np.linspace(49, 0, count, endpoint=False)
        values = np.exp(np.interp(positions, np.arange(50), np.log(sigmas[19::20])))
    return [float(v) for v in values[:steps]] + [0.]


def report_vram(cuda, renderer, warn):
    """Report the CUDA card's headroom. Vulkan may use a different device."""
    try:
        if not cuda.is_available():
            return
        free, total = cuda.mem_get_info()
        reserved = cuda.memory_reserved()
        name = cuda.get_device_name()
    except (AttributeError, RuntimeError, OSError):
        return  # Diagnostics must not prevent generation.
    gib = 1024 ** 3
    print(f'[VRAM] Before {renderer}: {name}, {free / gib:.2f} / {total / gib:.2f} GiB free, '
          f'{reserved / gib:.2f} GiB reserved by this PyTorch process.')
    # Native Fooocus can already have its own weights loaded. Don't count them
    # as external pressure. CPP is measured after releasing native weights.
    available = free + reserved if renderer == NATIVE else free
    if available < min(6 * gib, total * .75):
        warn(f'Low VRAM on {name} ({free / gib:.1f} GiB free). '
             'Close other Fooocus instances and GPU-heavy apps if sampling is slow.')


def executable(path):
    if not path:
        raise BackendError('Start Fooocus with --sd-cpp pointing to sd-cli.')
    cli = Path(path).expanduser().resolve()
    if not cli.is_file() or (os.name == 'nt' and cli.suffix.lower() != '.exe'):
        raise BackendError('Cannot find sd-cli. Check the --sd-cpp path.')
    return cli


def sdxl_checkpoint(name, folders):
    model, sd1 = local_checkpoint(name, folders)
    if sd1:
        raise BackendError('Select an SDXL base checkpoint.')
    return model


def local_checkpoint(name, folders, *, encoder=False):
    """Inspect only the header. Require a consistent UNet width and matching CLIP weights."""
    from modules.model_signature import inspect_header

    if not name:
        raise BackendError('Select an SDXL or SD 1.5 .safetensors checkpoint under Base Model or Refiner.')
    if Path(name).anchor or '..' in Path(name).parts:
        raise BackendError('The selected checkpoint must stay inside its configured folder.')
    if Path(name).suffix.lower() != '.safetensors':
        raise BackendError(f"'{Path(name).name}' is a '{Path(name).suffix}' file, but stable-diffusion.cpp "
                           'reads only .safetensors checkpoints. The .ckpt pickle format is unsupported '
                           'and unsafe to load. Download the .safetensors version of this model '
                           '(Civitai usually offers both) or convert it once with '
                           'tools/sd_cpp/Konvertiere-ckpt.bat, then Refresh All Files.')
    for folder in folders:
        root = Path(folder).resolve()
        model = (root / name).resolve()
        if not model.is_relative_to(root):
            raise BackendError('The selected checkpoint must stay inside its configured folder.')
        if not model.is_file():
            continue
        try:
            if os.environ.get('FOOOCUS_CPP_PROFILE') == '1':
                # Profiling emits weight statistics for each run, even on a cache hit.
                sd1 = _checkpoint_header(model, encoder, profile=True)
            else:
                sd1 = inspect_header(model, _checkpoint_header, encoder)
            if sd1 is not None:
                return model, sd1
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError('Cannot read the selected checkpoint header.') from exc
        break
    raise BackendError('The selected .safetensors is not a complete local SDXL or SD 1.5 checkpoint: '
                       'the file must contain the matching text encoder(s) and the VAE. No "pruned" '
                       'variants without a VAE, no SD 2.x or other architectures.')


def _checkpoint_header(model, encoder, profile=False):
    from safetensors import safe_open
    from modules.model_families import _is_unet_cross_attention_key

    with safe_open(str(model), framework='np') as weights:
        keys = weights.keys()
        dims = {weights.get_slice(k).get_shape()[-1] for k in keys if _is_unet_cross_attention_key(k)}
        sd1 = dims == {768} and any(k.startswith('cond_stage_model.transformer.') for k in keys)
        xl = dims == {2048} and all(any(k.startswith(f'conditioner.embedders.{i}.') for k in keys)
                                    for i in (0, 1))
        if encoder and dims == {1280}:
            raise BackendError('The dedicated SDXL Refiner needs Fooocus Classic. In CPP select a full SDXL checkpoint.')
        if ((sd1 or xl) and any(k.startswith('first_stage_model.decoder.') for k in keys)
                and (not encoder or any(k.startswith('first_stage_model.encoder.') for k in keys))):
            if profile:
                from modules.sd_cpp_profile import report_weights
                report_weights(weights, keys)
            return sd1
    return None


def _vae_header(path):
    from safetensors import safe_open

    with safe_open(str(path), framework='np') as weights:
        keys = weights.keys()
        return all(any(k.removeprefix('first_stage_model.').startswith(prefix) for k in keys)
                   for prefix in ('encoder.', 'decoder.'))


def resolve_vae(name, folder):
    from modules.model_signature import inspect_header

    root = Path(folder).resolve()
    path = (root / name).resolve()
    if (Path(name).anchor or not path.is_relative_to(root) or not path.is_file()
            or path.suffix.lower() != '.safetensors'):
        raise BackendError('Select an installed .safetensors VAE from the VAE folder.')
    try:
        valid = inspect_header(path, _vae_header)
    except Exception as exc:
        raise BackendError('Cannot read the selected VAE header.') from exc
    if not valid:
        raise BackendError('Select a VAE with both encoder and decoder weights.')
    return path


def check_loras(prompt, filenames, loras, split_backend=None):
    """Use the same family for menu selections and inline tags, including Enhance."""
    inline = '<lora:' in prompt
    if split_backend and (loras or inline):
        from modules.sd_cpp_split import LORA_FOLDERS, lora_choices
        filenames = lora_choices(filenames, split_backend)
        if any(name not in filenames for name, _ in loras):
            raise BackendError(f'Select compatible LoRAs from models/loras/{LORA_FOLDERS[split_backend]}.')
    if inline:
        check_inline_loras(prompt, filenames, loras)


def check_inline_loras(prompt, filenames, loras):
    """The native parser removes unresolved tags. Don't silently run without them."""
    from modules.util import LORAS_PROMPT_PATTERN, resolve_lora_references

    selected = {name for name, _ in loras}
    names = (name for _, name, _ in LORAS_PROMPT_PATTERN.findall(prompt))
    resolved = resolve_lora_references(names, filenames, warn=lambda _: None)
    if any(name not in selected for name in resolved.values()):
        raise BackendError('LoRA not selected. Check its relative path and the number of available LoRA slots.')


def resolve_loras(loras, folders):
    """Resolve Fooocus selections in configured folder order, before releasing the model."""
    if not loras:
        return ()
    from modules.model_signature import file_signature
    from modules.sd_cpp_loras import inspect_lora

    resolved = []
    for name, strength in loras:
        relative = Path(name)
        if (relative.anchor or '..' in relative.parts or relative.suffix.lower() != '.safetensors'
                or any(c in name for c in '<>:|\r\n\0')):
            raise BackendError('Select local LoRAs in .safetensors format.')
        if not math.isfinite(strength) or abs(strength) > 10:
            raise BackendError('Use a LoRA weight between -10 and 10.')
        for folder in folders:
            root = Path(folder).resolve()
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or path.suffix.lower() != '.safetensors':
                raise BackendError('LoRAs must stay inside their configured folders.')
            if path.is_file():
                break
        else:
            raise BackendError(f'LoRA not found: {name}. Refresh the model list.')
        try:
            inspect_lora(path, file_signature(path))
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f'Cannot read LoRA: {name}.') from exc
        resolved.append((path, float(strength)))
    return tuple(resolved)


# DGL scripts own model, prompt, sampler and VAE arguments. The pinned CLI
# applies these context options to DGL through SDContextParams.configure_dgl.
# Keep an explicit allowlist so a future script-owned option cannot accidentally
# be forwarded as a second, conflicting command-line setting.
_DGL_CONTEXT_OPTIONS = {
    '--mmap': 0,
    '--conv-direct': 1,
    '--linear-type': 1,
    '--batched-cfg': 1,
    '--tensor-type-rules': 1,
    '--verbose': 0,
    '--log-level': 1,
}
_DGL_OPTION_ARITY = {
    **_DGL_CONTEXT_OPTIONS,
    '--hires': 0,
    '--hires-upscaler': 1,
    '--hires-width': 1,
    '--hires-height': 1,
    '--hires-steps': 1,
    '--hires-denoising-strength': 1,
    '--cache-mode': 1,
    '--cache-option': 1,
    '--vae': 1,
    '--vae-tiling': 0,
    '--vae-tile-size': 1,
    '--vae-tile-overlap': 1,
    '--init-img': 1,
    '--strength': 1,
    '--mask': 1,
    '--extra-sample-args': 1,
    '--attn-type': 1,
}


def _dgl_command(script, extra):
    command = ['-M', 'dgl', '--script', script]
    index = 0
    while index < len(extra):
        flag = extra[index]
        if flag not in _DGL_OPTION_ARITY:
            raise BackendError(f'Internal error: unsupported DGL option {flag}.')
        end = index + _DGL_OPTION_ARITY[flag] + 1
        if end > len(extra):
            raise BackendError(f'Internal error: incomplete DGL option {flag}.')
        if flag in _DGL_CONTEXT_OPTIONS:
            command.extend(extra[index:end])
        index = end
    return command


@dataclass(frozen=True)
class RenderRequest:
    checkpoint: Path
    prompt: str
    negative: str
    width: int
    height: int
    seed: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    clip_skip: int
    loras: tuple[tuple[Path, float], ...] = ()
    vae: Path | None = None
    init_image: np.ndarray | None = field(default=None, repr=False, compare=False)
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    strength: float = 1.0
    vae_tiling: bool = False
    fooocus: 'Inpaint | None' = None
    image_prompts: 'ImagePrompts | None' = field(default=None, repr=False, compare=False)
    ucache: bool = False
    trace_cfg: bool = False
    reuse: bool = False
    test_speed: str | None = None
    detail: int | None = None
    sd1: bool = False
    split_sigmas: tuple = ()
    xl_refiner: Path | None = None
    xl_switch: int = 0
    llm: Path | None = None
    split_backend: str | None = None
    vision: Path | None = None
    references: tuple[np.ndarray, ...] = field(default=(), repr=False, compare=False)
    box_attention: str | None = None
    hires: 'HighRes | None' = None
    enhance: bool = False

    @property
    def auto_fit(self):
        """Split models default to CPU weight offload. DGL scripts set placement themselves."""
        if not self.split_backend:
            return False
        mode = os.environ.get('FOOOCUS_CPP_PLACEMENT', 'cpu')
        if mode not in ('cpu', 'auto'):
            raise BackendError('Invalid FOOOCUS_CPP_PLACEMENT. Expected cpu or auto.')
        return mode == 'auto' and not self.image_prompts and not self.krea_identity

    @property
    def krea_identity(self):
        if self.split_backend != KREA_TURBO or not self.references or self.mask is not None:
            return False
        from modules.sd_cpp_downloads import KREA_IDENTITY_LORA
        return any(path.name.casefold() == KREA_IDENTITY_LORA for path, _ in self.loras)

    @property
    def cpp_scheduler(self):
        if self.krea_identity:
            return 'simple'
        return 'flux2' if self.split_backend == FLUX_KLEIN else SCHEDULERS[self.scheduler]

    def sigmas(self, steps):
        if self.split_backend:
            return None
        return self.split_sigmas or custom_sigmas(self.scheduler, steps, self.sampler)

    @property
    def sampling_steps(self):
        return self.steps + (self.hires.steps if self.hires else 0)

    @property
    def output_size(self):
        if self.hires:
            return self.hires.target_size(self.width, self.height, split=bool(self.split_backend))
        return self.width, self.height

    @property
    def plain_text(self):
        return (self.init_image is None and self.mask is None and not self.fooocus and not self.image_prompts
                and not self.ucache and not self.vae_tiling and not self.hires and not self.enhance)

    @property
    def can_reuse(self):
        # Standard C API tensors cover Klein edits and Z-Image masked references.
        # Krea uses a vision projector or its own Identity program.
        return (self.reuse and (not self.references or self.split_backend in (*FLUX_BACKENDS, Z_IMAGE))
                and not self.vision and not self.xl_refiner and not self.trace_cfg and not self.fooocus
                and not self.image_prompts and not self.batch_cfg and not self.conv_off)

    @property
    def cuda_sd(self):
        # The portable launcher only validates and labels SD experiments on CUDA.
        return not self.llm and os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda'

    @property
    def conv_off(self):
        return (self.cuda_sd and self.init_image is None
                and not self.image_prompts and os.environ.get('FOOOCUS_CPP_CONV_OFF') == '1' and not self.batch_cfg)

    @property
    def conv_direct(self):
        # Optional A/B of the convolution path (direct vs im2col), independent
        # of batching and speed modes. The engine's automatic CUDA probe stays
        # the default. 'vae-off' only switches the VAE decode convolutions: the
        # CUDA auto probe enables implicit GEMM unconditionally, and the direct
        # VAE path allocates a 3.7 GiB decode workspace on an 8 GiB card.
        if not self.cuda_sd:
            return None
        mode = os.environ.get('FOOOCUS_CPP_CONV_DIRECT')
        return mode if mode in ('on', 'off', 'vae-off') else None

    @property
    def unbatch_cfg(self):
        # The engine batches compatible CFG branches by default. On the RTX 4060 with
        # SDXL shapes the batched UNet path measured slower than two separate calls,
        # so opting out is a pure speed lever without a quality trade-off.
        return self.cuda_sd and os.environ.get('FOOOCUS_CPP_UNBATCH') == '1'

    @property
    def linear_i8(self):
        # Optional runtime INT8 quantization of the diffusion linear layers: weights and
        # activations rotate through a Hadamard matrix before the INT32-accumulated GEMM.
        # Orthogonal to the attention and spectrum experiments; image details may change.
        return 'i8' if self.cuda_sd and os.environ.get('FOOOCUS_CPP_LINEAR') == 'i8' else None

    @property
    def unet_quant(self):
        # Optional load-time UNet-only weight quantization. The tensor rule leaves CLIP,
        # VAE and small precision-sensitive tensors untouched; conversion repeats on
        # every cold context. Quality changes, so this stays strictly opt-in.
        quant = os.environ.get('FOOOCUS_CPP_QUANT') if self.cuda_sd else None
        return quant if quant in ('q8_0', 'q6_K', 'q5_K', 'q4_K') else None

    def unet_quant_rules(self):
        return f'^model\\.diffusion_model\\.={self.unet_quant}' if self.unet_quant else None

    @property
    def preview_interval(self):
        interval = os.environ.get('FOOOCUS_CPP_PREVIEW_INTERVAL')
        if interval in ('2', '3') and not (self.image_prompts or self.batch_cfg or self.fooocus):
            return min(int(interval), self.steps)
        return 1

    @property
    def batch_cfg(self):
        # Leave sd-cli in charge of empty-negative handling (prediction dependent),
        # edits, alternate VAEs, caching and special CFG/low-step samplers.
        return (os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda'
                and os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1'
                and not self.sd1 and not self.split_sigmas and not self.xl_refiner and self.plain_text and not self.vae
                and self.cfg > 1 and bool(self.negative.strip())
                and self.sampler in ('dpmpp_2m_sde_gpu', 'dpmpp_2m', 'euler')
                and self.scheduler == 'karras')

    @property
    def speed_mode(self):
        # The portable experiments are limited to ordinary CUDA text jobs.
        validate_speed_environment()
        if (os.environ.get('FOOOCUS_CPP_DEVICE') != 'cuda' or not self.reuse or self.trace_cfg
                or self.llm or self.sd1 or not self.plain_text
                or self.batch_cfg or os.environ.get('FOOOCUS_CPP_CONV_OFF') == '1'):
            return None
        mode = self.test_speed if self.test_speed is not None else os.environ.get('FOOOCUS_CPP_SPEED')
        # A joint SDXL run contains two denoisers. Spectrum must stay off.
        if self.xl_refiner:
            if mode in ('int8', 'int8-spectrum'):
                return 'int8'
            return 'sage' if mode in ('sage', 'sage-spectrum') else None
        if self.split_sigmas and mode not in ('int8', 'sage', 'spectrum', 'int8-spectrum', 'sage-spectrum'):
            return None
        # Spectrum requires a single schedule and does not support CFG++.
        if mode in ('spectrum', 'int8-spectrum', 'sage-spectrum') and self.steps >= 12 and self.sampler in (
                'euler', 'euler_ancestral', 'dpmpp_2m', 'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu'):
            return mode
        if self.split_sigmas and mode == 'int8-spectrum':
            return 'int8'
        if self.split_sigmas and mode == 'sage-spectrum':
            return 'sage'
        if mode in ('sage', 'int8'):
            return mode
        if (mode == 'cfg60' and self.steps >= 20 and 1 < self.cfg <= 1000
                and self.sampler in ('dpmpp_2m_sde_gpu', 'dpmpp_2m_sde', 'dpmpp_2m', 'euler', 'euler_ancestral')):
            return mode
        return None

    @property
    def diffusion_attention(self):
        # Box passes share the scene's CUDA model options, never its forecast cache.
        if self.mask is not None and self.box_attention in ('sage', 'int8'):
            return self.box_attention
        mode = self.speed_mode
        if mode in ('int8', 'int8-spectrum'):
            return 'int8'
        return 'sage' if mode in ('sage', 'sage-spectrum') else None

    @property
    def spectrum_enabled(self):
        return self.speed_mode in ('spectrum', 'int8-spectrum', 'sage-spectrum')

    @property
    def spectrum_profile(self):
        # The controlled detail ladder must remain comparable across launches.
        profile = os.environ.get('FOOOCUS_CPP_SPECTRUM')
        return profile if self.test_speed is None and profile in ('medium', 'bold') else 'light'

    @property
    def speed_label(self):
        label = SPEED_LABELS.get(self.speed_mode)
        if self.spectrum_enabled:
            return label.replace('Spectrum Light', f'Spectrum {self.spectrum_profile.title()}')
        return label

    def spectrum_options(self):
        # Keep the first and last thirds exact. A fixed window of two
        # prevents chains of forecasts between real model evaluations.
        profile = self.spectrum_profile
        if profile == 'medium':
            # Seven of 30 forecasts: the head keeps one extra exact pair,
            # the tail stays exact for the final quarter.
            return dict(warmup=(self.steps + 2) // 4, window=2, flex=0.0, stop=0.75)
        if profile == 'bold':
            # Nine of 30 forecasts: same head and window, the tail stays
            # exact only for the final sixth. Judge skin texture carefully.
            return dict(warmup=(self.steps + 2) // 4, window=2, flex=0.0, stop=0.85)
        return dict(warmup=(self.steps + 2) // 3, window=2, flex=0.0, stop=0.666667)

    @property
    def cfg_cutoff(self):
        # Round up, keeping at least 60% of steps under full guidance.
        return (3 * self.steps + 4) // 5 if self.speed_mode == 'cfg60' else None

    @property
    def kv_enabled(self):
        return (not self.llm and os.environ.get('FOOOCUS_CPP_KV') == '1' and os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda'
                and not self.sd1 and not self.split_sigmas and not self.xl_refiner and (self.trace_cfg or self.reuse) and self.plain_text and not self.batch_cfg and self.speed_mode is None
                and os.environ.get('FOOOCUS_CPP_CONV_OFF') != '1')

    def schedule(self):
        """Share the exact denoising schedule between the helper and CLI fallback."""
        if self.init_image is None or self.strength == 1:
            return self.steps, 1.
        if not 0 < self.strength <= 1:
            raise BackendError('Choose a denoising strength above zero and at most one.')
        if self.strength < self.steps / 10000:
            raise BackendError('Increase strength to keep the schedule within 10000 steps.')
        # CPP keeps floor(schedule_steps * strength) + 1. Aim mid-bin.
        count = int(self.steps / self.strength)
        return count, (self.steps - .5) / count if count > self.steps else 1.

    def sample_args(self):
        args = []
        if self.sampler == 'dpmpp_2m_sde_gpu' and not self.batch_cfg:
            args.append('brownian_tree_rng=cuda')
        cutoff = self.cfg_cutoff
        if cutoff:
            args.append(f'guidance_schedule={self.cfg:.9g}x{cutoff}+1x{self.steps - cutoff}')
        return ','.join(args)

    def lora_directory(self):
        # A Windows drive letter contains a colon, which would split sd-cli's tag.
        try:
            return Path(os.path.commonpath([path.parent for path, _ in self.loras]))
        except ValueError as exc:
            raise BackendError('Select LoRAs on the same drive for this sd-cli run.') from exc

    def cli_prompt(self):
        if not self.loras:
            return self.prompt
        root = self.lora_directory()
        tags = []
        for path, strength in self.loras:
            name = path.relative_to(root).as_posix()
            if any(c in name for c in '<>:|\r\n'):
                raise BackendError('This LoRA path contains characters reserved by sd-cli.')
            tags.append(f'<lora:{name}:{strength}>')
        return self.prompt + ''.join(tags)

    def arguments(self):
        validate_speed_environment()
        if self.sampler not in SAMPLERS:
            raise BackendError(f'Sampler {self.sampler} is unavailable in sd-cli. Select Fooocus to use it.')
        if self.split_backend != FLUX_KLEIN and self.scheduler not in SCHEDULERS:
            raise BackendError(f'Scheduler {self.scheduler} is unavailable in sd-cli. Select Fooocus to use it.')
        if self.sampler == 'ddim' and self.mask is not None:
            raise BackendError('For masked DDIM use Fooocus, or choose the separate CPP sampler ddim_trailing.')
        if not all(64 <= n <= 4096 and n % 8 == 0 for n in (self.width, self.height)):
            raise BackendError('Use dimensions from 64 to 4096, divisible by 8.')
        if not (1 <= self.steps <= MAX_SAMPLING_STEPS and 0 <= self.seed < 2**63 and math.isfinite(self.cfg)
                and 1 <= self.clip_skip <= 12):
            raise BackendError('Invalid steps, seed, guidance scale or CLIP skip.')
        if self.init_image is None and not self.image_prompts and not self.prompt.strip():
            raise BackendError('Enter a prompt for stable-diffusion.cpp.')
        reference_backends = MASK_REFERENCE_BACKENDS if self.mask is not None else REFERENCE_BACKENDS
        if self.references and self.split_backend not in reference_backends:
            raise BackendError('Choose a reference-capable CPP model for Image Prompt.')
        if self.vision and not (self.references and self.split_backend == KREA_TURBO):
            raise BackendError('The vision projector is only used for Krea 2 Turbo reference images.')
        if self.references and self.split_backend == KREA_TURBO:
            if not self.loras:
                raise BackendError('Select a Krea 2 Turbo editing LoRA for reference images.')
            if self.llm and self.llm.suffix.lower() == '.gguf' and not self.vision:
                raise BackendError('Install the Krea vision projector under Advanced > Model Downloads.')
        if self.split_backend or self.llm:
            if self.split_backend not in SPLIT_BACKENDS or not self.llm:
                raise BackendError('Choose a split model and its matching text encoder.')
            _, scheduler = SPLIT_BACKENDS[self.split_backend]
            if (not self.vae or self.negative or self.sd1 or self.xl_refiner or self.split_sigmas
                    or (self.image_prompts and getattr(self.image_prompts, 'split_backend', None) != self.split_backend)
                    or (self.image_prompts and self.references) or self.fooocus
                    or (self.references and self.init_image is not None
                        and self.mask is None)
                    or self.ucache or self.trace_cfg or self.test_speed is not None or self.detail is not None
                    or (self.sampler, self.scheduler, self.cfg) != ('euler', scheduler, 1.)):
                raise BackendError(f'Use the {self.split_backend} recipe, the matching text encoder and VAE.')
            if self.width % 16 or self.height % 16:
                raise BackendError(f'{self.split_backend} requires width and height divisible by 16.')
        auto_fit = self.auto_fit
        extra = []
        if self.hires:
            if (self.init_image is not None or self.mask is not None or self.fooocus or self.image_prompts
                    or self.references or self.box_attention or self.xl_refiner or self.trace_cfg or self.ucache):
                raise BackendError('High-Res requires text to image without a refiner, composition or UCache.')
            if self.sigmas(self.steps) is not None:
                raise BackendError('High-Res needs a native CPP scheduler. Try Karras.')
            if self.hires.steps == 1 and self.scheduler in ('karras', 'exponential'):
                raise BackendError('High-Res needs at least 2 steps with Karras or exponential in CPP.')
            w, h = self.output_size
            extra.extend(['--hires', '--hires-upscaler', 'Latent', '--hires-width', str(w), '--hires-height', str(h),
                          '--hires-steps', str(self.hires.steps), '--hires-denoising-strength', str(self.hires.strength)])
        if self.trace_cfg and compare_diagnostics():
            extra.extend(['--log-level', 'debug'])
        elif self.trace_cfg or self.batch_cfg:
            extra.append('--verbose')
        # The stock CUDA CLI and DLL use the same context options for text and
        # image jobs. Keep the companion and Image Prompt scripts independent.
        if os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda' and not self.fooocus and not self.image_prompts:
            if os.environ.get('FOOOCUS_CPP_MMAP') == '1':
                extra.append('--mmap')
            if conv_mode := ('off' if self.conv_off else self.conv_direct):
                if conv_mode == 'vae-off':
                    extra.extend(['--conv-direct', 'auto,vae=off'])
                else:
                    extra.extend(['--conv-direct', f'auto,diffusion={conv_mode}'])
        if self.linear_i8:
            extra.extend(['--linear-type', 'diffusion=i8'])
        if self.unbatch_cfg:
            extra.extend(['--batched-cfg', 'off'])
        if rules := self.unet_quant_rules():
            extra.extend(['--tensor-type-rules', rules])
        if self.ucache:
            if self.init_image is not None or self.image_prompts or self.steps < 12:
                raise BackendError('CPP UCache requires text to image with at least 12 steps.')
            extra.extend(['--cache-mode', 'ucache', '--cache-option',
                          f'threshold={UCACHE_THRESHOLD},start={UCACHE_START},end={UCACHE_END}'])
        if self.vae:
            extra.extend(['--vae', str(self.vae)])
        if self.vae_tiling:
            extra.append('--vae-tiling')
            if self.init_image is None:
                # Four overlapping tiles cover the standard 1152 x 896 canvas.
                # Keep the existing, smaller upscale tiles for image edits.
                extra.extend(['--vae-tile-size', f'{VAE_TILE_SIZE}x{VAE_TILE_SIZE}',
                              '--vae-tile-overlap', str(VAE_TILE_OVERLAP)])
        size = (self.height, self.width)
        schedule_steps, fraction = self.schedule()
        if self.init_image is not None:
            if self.init_image.dtype != np.uint8 or self.init_image.shape != (*size, 3):
                raise BackendError('Invalid sd-cli input image.')
            extra.extend(['--init-img', 'init.png', '--strength', str(fraction)])
        elif self.strength != 1:
            raise BackendError('Denoising strength requires an input image.')
        if self.mask is not None:
            if (self.init_image is None or self.mask.dtype != np.uint8 or self.mask.shape != size
                    or not np.any(self.mask > 127)):
                raise BackendError('Provide an input image and a non-empty matching mask.')
            extra.extend(['--mask', 'mask.png'])
        if self.fooocus:
            if self.mask is None:
                raise BackendError('Fooocus inpaint requires a mask.')
            # The edit companion matches this entire option, not individual keys.
            extra.extend(['--extra-sample-args', 'fooocus=' + self.fooocus.mode])
        elif sample_args := self.sample_args():
            extra.extend(['--extra-sample-args', sample_args])
        if attention := self.diffusion_attention:
            extra.extend(['--attn-type', 'diffusion=' + attention])
        if self.spectrum_enabled:
            options = ','.join(f'{k}={v}' for k, v in self.spectrum_options().items())
            extra.extend(['--cache-mode', 'spectrum', '--cache-option', options])
        if any(re.search(r'<\s*lora\s*:', p, re.I) for p in (self.prompt, self.negative)):
            raise BackendError('Select LoRAs in Models or use <lora:name:weight> on the first positive prompt line.')
        sigmas = self.sigmas(schedule_steps)
        if self.xl_refiner:
            if (self.sd1 or self.init_image is not None or self.image_prompts or self.ucache
                    or self.split_sigmas or self.test_speed is not None):
                raise BackendError('Use SDXL text to image without UCache for a joint SDXL refiner.')
            if not 1 <= self.xl_switch < self.steps:
                raise BackendError('Choose a refiner switch that leaves at least one step for each SDXL model.')
            return _dgl_command('refiner.dgl', extra)
        if self.image_prompts:
            if self.init_image is not None and not (
                    self.mask is not None and getattr(self.image_prompts, 'masked', False)
                    and not self.fooocus and not self.ucache):
                raise BackendError('Mixing Image Prompt with image edits is not supported by sd-cli.')
            return _dgl_command('ip.dgl', extra)
        if self.krea_identity:
            if os.environ.get('FOOOCUS_CPP_RUNTIME_TAG') not in WORKFLOW_COMMITS:
                raise BackendError(f'Krea Identity Edit requires CPP {CPP_VERSION}. '
                                   f'Upgrade with --install-cpp-{CPP_VERSION}.')
            if len(self.references) not in (1, 2):
                raise BackendError('Use one subject reference or two references with the subject last.')
            return _dgl_command('workflow.dgl', extra)
        if self.loras:
            self.cli_prompt()  # Validate the generated tags before a comparison starts.
        if self.batch_cfg:
            return _dgl_command('cfg.dgl', extra)
        if self.sampler == 'tcd':
            extra.extend(['--eta', '0.3'])
        if sigmas is None:
            extra.extend(['--scheduler', self.cpp_scheduler])
        else:
            extra.extend(['--sigmas', ','.join(format(sigma, '.9g') for sigma in sigmas)])
        if self.llm:
            model_args = ['--diffusion-model', str(self.checkpoint.resolve()), '--llm', str(self.llm.resolve())]
            if not auto_fit:
                model_args.append('--offload-to-cpu')
            if self.vision:
                model_args.extend(['--llm_vision', str(self.vision.resolve())])
            for index in range(len(self.references)):
                model_args.extend(['--ref-image', f'reference-{index}.png'])
        else:
            model_args = ['--model', str(self.checkpoint.resolve()), '--negative-prompt-file', 'negative.txt',
                          '--clip-skip', str(self.clip_skip)]
        return [
            *model_args, '--output', 'image.png', '--prompt-file', 'prompt.txt',
            '--width', str(self.width), '--height', str(self.height), '--seed', str(self.seed),
            '--steps', str(schedule_steps), '--cfg-scale', str(self.cfg),
            '--sampling-method', SAMPLERS[self.sampler],
        ] + extra + (['--lora-model-dir', str(self.lora_directory())] if self.loras else [])


PREVIEW_PATTERN = 'preview-%03d.png'


def _report_timings(reader, steps, record_stage, *, trace_cfg=False, mmap=False, profile=False, record_counter=None):
    """Use the CLI's own timers, independent of buffered progress and previews."""
    reader.seek(0)
    totals = {}
    step_times = {}
    in_sample = False
    batched = mapped = False
    from modules.sd_cpp_helper import collect_kv, report_kv, collect_spectrum, report_spectrum
    kv_stats = {}
    spectrum_stats = {}
    trace = None
    if profile:
        from modules.sd_cpp_profile import CppTrace
        trace = CppTrace()
    rate = re.compile(rb'\|\s*(1|%d)/%d\s*-\s*(\d{1,6}\.\d+)(s/it|it/s)' % (steps, steps))
    for line in reader:
        if b'[V] batching compatible positive and negative UNet branches' in line:
            batched = True
        if b'[I] using mmap for ' in line:
            mapped = True
        if b'[I] sampling started:' in line:
            in_sample = True
        if in_sample and b'[I] Forward KV ' in line:
            collect_kv(kv_stats, line[line.index(b'[I] Forward KV ') + 4:])
        if trace is not None:
            trace.observe(line, in_sample)
        if b'[I] Spectrum ' in line:
            collect_spectrum(spectrum_stats, line[line.index(b'[I] Spectrum ') + 4:])
        if b'[I] UCache completed without skipping steps' in line:
            print('[sd-cli] UCache skipped 0 steps.', flush=True)
        elif b'[I] UCache skipped' in line:
            skipped = re.search(rb'\[I\] UCache skipped (\d{1,5}(?:/\d{1,5})?) steps?', line)
            if skipped:
                print('[sd-cli] UCache skipped', skipped[1].decode('ascii'), 'steps.', flush=True)
        match = re.search(rb'\[I\] (encode_prompt|sample|vae_encode|vae_decode) completed in (\d{1,7}(?:\.\d+)?) (ms|s)\b', line)
        if match:
            stage = match[1].decode('ascii')
            totals[stage] = totals.get(stage, 0.) + float(match[2]) / (1000 if match[3] == b'ms' else 1)
            if stage == 'sample':
                in_sample = False
        if in_sample and (b'it/s' in line or b's/it' in line):
            for match in rate.finditer(line):
                value = float(match[2])
                if value > 0:
                    step_times[int(match[1])] = value if match[3] == b's/it' else 1. / value
    if trace is not None:
        trace.report()
    if spectrum_stats:
        report_spectrum(spectrum_stats)
    if kv_stats or (trace_cfg and os.environ.get('FOOOCUS_CPP_KV') == '1'):
        report_kv(kv_stats)
    if trace_cfg:
        if record_counter:
            record_counter('cpp_cfg_batch_confirmed' if batched else 'cpp_cfg_batch_unconfirmed')
            if kv_stats.get('kv_reused'):
                record_counter('cpp_kv_reused', kv_stats['kv_reused'])
        print('[sd-cli] Batched CFG:', 'active' if batched else 'not confirmed', flush=True)
    if mmap:
        print('[sd-cli] mmap:', 'active' if mapped else 'not confirmed', flush=True)
    if not totals:
        return
    if record_stage is not None:
        for stage, seconds in totals.items():
            record_stage('sd_cpp_' + stage, seconds)
    parts = [f'{stage}={seconds:.2f}s' for stage, seconds in totals.items()]
    if 1 in step_times and steps > 1:
        parts.append(f'first sampling step~{step_times[1]:.2f}s')
        if totals.get('sample', 0.) > step_times[1]:
            mean = (totals['sample'] - step_times[1]) / (steps - 1)
            parts.append(f'steps 2-{steps} avg~{mean:.3f}s')
    if steps in step_times:
        parts.append(f'last sampling step~{step_times[steps]:.2f}s')
    print('[sd-cli] Timings:', ', '.join(parts), flush=True)


def _read_previews(directory, after, steps, *, finished=True):
    # sd-cli writes one file per completed step, starting at index zero.
    # A missing or unreadable file must not block later frames.
    for index in range(after, steps):
        try:
            with Image.open(directory / (PREVIEW_PATTERN % index), formats=['PNG']) as image:
                image.thumbnail((768, 768))
                pixels = np.array(image.convert('RGB'))
        except (OSError, ValueError, Image.DecompressionBombError):
            # Only look ahead for a gap when the next frame is already on disk.
            if not finished and not (directory / (PREVIEW_PATTERN % (index + 1))).is_file():
                break
            continue
        yield index + 1, pixels


def _run(command, directory, cancelled, progress, steps, timeout, on_start=None, preview=None, record_stage=None,
         profile=False, preview_interval=1, record_counter=None):
    # A file keeps verbose CLI output from filling a pipe while the worker checks Stop/Skip.
    log = directory / 'render.log'
    # Each native sampling pass has its own progress denominator and preview interval.
    hires_steps = int(command[command.index('--hires-steps') + 1]) if '--hires-steps' in command else 0
    base_steps = steps - hires_steps
    base_frames = base_steps // preview_interval
    frame_count = base_frames + hires_steps // preview_interval
    base_done = False
    # Debug logs also contain segment numbers like 2/30.
    progress_pattern = (rb'\|\s*(\d{1,4})\s*/\s*(\d{1,4})\s*-' if profile or hires_steps
                        else rb'\b(\d{1,4})\s*/\s*(\d{1,4})\b')
    with log.open('wb') as output, log.open('rb') as reader:
        process = subprocess.Popen(command, cwd=directory, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        deadline = time.monotonic() + timeout
        tail = b''
        reported_device = False
        vulkan_devices = {}
        last_step = 0
        last_frame = 0
        try:
            if on_start is not None:
                on_start(process)
            while True:
                finished = process.poll() is not None
                if cancelled():
                    raise Cancelled()
                if not finished and time.monotonic() > deadline:
                    raise BackendError('stable-diffusion.cpp timed out.')
                chunk = reader.read(65536)
                # Drain the final frames even if the CLI exited between polls.
                if (preview is not None and last_frame < frame_count
                        and (chunk or finished or (directory / (PREVIEW_PATTERN % last_frame)).is_file())):
                    for step, pixels in _read_previews(directory, last_frame, frame_count, finished=finished):
                        if cancelled():
                            raise Cancelled()
                        last_frame = step
                        frame_step = (step * preview_interval if step <= base_frames else
                                      base_steps + (step - base_frames) * preview_interval)
                        last_step = max(last_step, frame_step)
                        preview(last_step, pixels)
                if chunk:
                    data = tail + chunk
                    if not reported_device:
                        for index, name in re.findall(rb'ggml_vulkan: (\d+) = ([^|\r\n]{1,160})\|', data):
                            vulkan_devices[b'Vulkan' + index] = name.decode('utf-8', 'replace').strip()
                        match = re.search(rb'flash attention auto: (Vulkan\d+|CPU|CUDA\d+) -> (on|off)\b', data, re.I)
                        if match:
                            print('[sd-cli] Attention device:', match[1].decode('ascii'),
                                  vulkan_devices.get(match[1], ''),
                                  'flash attention:', match[2].decode('ascii'), flush=True)
                            reported_device = True
                    for match in re.finditer(progress_pattern, data):
                        if match.end() <= len(tail):
                            continue
                        current, total = map(int, match.groups())
                        if not 0 < current <= total:
                            continue
                        if hires_steps and base_done and total == hires_steps:
                            current += base_steps
                        elif total == base_steps:
                            base_done = current == total
                        elif total != steps:
                            continue
                        if last_step < current <= steps:
                            last_step = current
                            progress(last_step)
                    tail = data[-64:]
                if finished:
                    if len(chunk) == 65536:
                        continue
                    break
                try:
                    process.wait(timeout=.05 if preview is not None else .1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if cancelled():
            raise Cancelled()
        lora_warning = None
        if '--lora-model-dir' in command or '--script' in command:
            # sd-cli may warn and still return success when a file disappears.
            reader.seek(0)
            for line in reader:
                if re.search(rb'\[(?:W|E)\].*(?:can not found lora|invalid lora path|failed to load lora)', line, re.I):
                    raise BackendError('sd-cli could not load a selected LoRA. Check the file and refresh the list.')
                if b'incompatible LoRA tensors' in line or re.search(rb'Only \(\d+ / \d+\) LoRA tensors', line):
                    lora_warning = 'sd-cli skipped some LoRA weights. Check that the LoRA matches your model.'
        if ('--extra-sample-args' in command
                and command[command.index('--extra-sample-args') + 1].startswith('fooocus=')):
            reader.seek(0)
            messages = [line.decode('utf-8', 'replace').strip() for line in reader if b'Fooocus:' in line]
            if process.returncode or not any('sampler active' in line for line in messages):
                raise BackendError(f'Fooocus CPP inpainting failed (exit {process.returncode}). '
                                   'Check the extended CLI, local weights and available memory.')
            if not any(mode in command for mode in ('fooocus=detail', 'fooocus=empty')) and not all(
                    any(flag in line for line in messages) for flag in ('head active', 'patch tensors', 'weights applied')):
                raise BackendError('The CPP renderer did not confirm the Fooocus head and patch.')
            for message in messages:
                print(message)
        if 'cfg.dgl' in command:
            try:
                lengths = np.load(directory / 'cfg-lengths.npy', allow_pickle=False)
                if lengths.shape == (4,) and lengths.dtype == np.int64:
                    p, n, new_p, new_n = lengths
                    print(f'[sd-cli] CFG tokens (+/-): {p}/{n} -> {new_p}/{new_n}', flush=True)
            except (OSError, ValueError, EOFError):
                print('[sd-cli] CFG token counts unavailable.', flush=True)
            if process.returncode:
                raise BackendError(f'CPP batched CFG test failed (exit {process.returncode}). '
                                   'Restart with Start-CPP.bat to use the standard CUDA path.')
        if process.returncode:
            if '--diffusion-model' in command or 'workflow.dgl' in command or 'ip.dgl' in command:
                reader.seek(max(0, reader.tell() - 16_384))
                diagnostics = [
                    line.strip() for line in reader.read().decode('utf-8', 'replace').splitlines()
                    if re.search(r'\[(?:E|W|ERROR|WARN(?:ING)?)\]|^\s*(?:error|fatal):', line, re.I)
                ]
                for line in diagnostics[-5:]:
                    print(f'[sd-cli] {line[:1000]}', flush=True)
                detail = ('See the sd-cli messages in the launcher console.' if diagnostics
                          else 'sd-cli returned no error details. Check the model, text encoder, VAE and runtime.')
                raise BackendError(f'CPP failed (exit {process.returncode}). {detail}')
            if 'refiner.dgl' in command:
                raise BackendError(f'CPP SDXL refiner failed (exit {process.returncode}). '
                                   'Check that both checkpoints are full SDXL models and the LoRAs match.')
            if '--script' in command:
                raise BackendError(f'CPP Image Prompt failed (exit {process.returncode}). '
                                   'Check the matching IP-Adapter or ControlNet weights, model and available memory.')
            raise BackendError(f'sd-cli exited with code {process.returncode}. Check the model, device and CLI version.')
        _report_timings(reader, steps, record_stage, trace_cfg=profile or '--verbose' in command,
                        mmap='--mmap' in command, profile=profile, record_counter=record_counter)
        if preview is not None and not last_frame:
            return (lora_warning + ' ' if lora_warning else '') + 'No sampling previews received. Check the sd-cli version.'
        return lora_warning


def render(cli, request, cancelled, progress, timeout=1800, on_start=None, warn=print, preview=None, record_stage=None,
           record_counter=None):
    """Reuse a local context for supported jobs, with isolated CLI fallback."""
    cli = executable(cli)
    command = [str(cli), *request.arguments()]
    if request.llm:
        lora_names = ', '.join(path.name for path, _ in request.loras)
        print(f'[CPP files] model={request.checkpoint.name}, encoder={request.llm.name}, '
              f'vae={request.vae.name}, size={request.width}x{request.height}, '
              f'LoRAs={len(request.loras)}' + (f' ({lora_names})' if lora_names else ''), flush=True)
        auto_fit = request.auto_fit
        placement = 'automatic weight placement' if auto_fit else 'CPU weight offload'
        if record_counter:
            record_counter('cpp_placement_auto' if auto_fit else 'cpp_placement_cpu')
        print(f'[CPP] {request.split_backend}, Euler/{request.cpp_scheduler}, {request.steps} steps, '
              f'CFG 1, {placement}, {len(request.references)} reference(s).', flush=True)
    if request.cfg_cutoff:
        print(f'[CPP speed] CFG {request.cfg:g} for steps 1-{request.cfg_cutoff}, '
              f'positive only for {request.cfg_cutoff + 1}-{request.steps}.', flush=True)
    def option(name):
        try:
            index = command.index(name)
            return command[index + 1] if index + 1 < len(command) else None
        except ValueError:
            return None

    attention = request.diffusion_attention
    # Generated SDXL DGL loaders embed attention themselves; other paths use
    # the CLI context option. Never claim an attention mode that neither has.
    if attention and (option('--attn-type') or any(script in command for script in
                                                   ('refiner.dgl', 'ip.dgl', 'cfg.dgl'))):
        print(f'[CPP speed] {attention} attention requested for diffusion. Full CFG retained.', flush=True)
    elif attention:
        print(f'[CPP speed] {attention} attention is inactive for this workflow.', flush=True)
    conv = option('--conv-direct')
    if record_counter:
        if '--mmap' in command:
            record_counter('cpp_mmap_requested')
        if conv:
            record_counter('cpp_conv_vae_off' if conv == 'auto,vae=off' else
                           'cpp_conv_diffusion_' + conv.rsplit('=', 1)[-1])
    if conv == 'auto,vae=off':
        print('[CPP conv] VAE convolution forced to the im2col path. '
              'Diffusion keeps the automatic selection.', flush=True)
    elif conv:
        print(f'[CPP conv] Diffusion convolution forced to {conv.rsplit("=", 1)[-1]}. '
              'Compare with the automatic selection.', flush=True)
    elif request.conv_direct:
        print('[CPP conv] Convolution override is inactive for this workflow.', flush=True)
    if option('--batched-cfg') == 'off':
        print('[CPP speed] Separate CFG branches: engine batching disabled. '
              'Compare with the batched default.', flush=True)
    elif request.unbatch_cfg:
        print('[CPP speed] Separate CFG branches are inactive for this workflow.', flush=True)
    linear = option('--linear-type')
    if linear and not request.unet_quant:
        # sd_ggml_requantize_i8_block() only maps quantized weight types; F16 stays a no-op.
        print('[CPP speed] INT8 linear layers need quantized weights. Set FOOOCUS_CPP_QUANT '
              '(q8_0 recommended) or this stays inactive.', flush=True)
    elif linear:
        print(f'[CPP speed] INT8 linear layers active on {request.unet_quant} diffusion weights. '
              'Image details may change.', flush=True)
    elif request.linear_i8:
        print('[CPP speed] INT8 linear layers are inactive for this workflow.', flush=True)
    quant = option('--tensor-type-rules')
    if quant:
        print(f'[CPP quant] UNet weights convert to {request.unet_quant or "requested type"} at load. '
              'CLIP and VAE stay unchanged. Image details may change.', flush=True)
        if request.loras:
            print('[CPP quant] LoRAs cannot merge into quantized weights: the engine applies '
                  'them per step (forward mode). This measured about 67 percent slower per '
                  'step than F16 with merged LoRAs.', flush=True)
    elif request.unet_quant:
        print('[CPP quant] UNet quantization is inactive for this workflow.', flush=True)
    if option('--cache-mode') == 'spectrum':
        print(f'[CPP speed] {request.speed_label} requested. Image details may change.', flush=True)
    elif request.spectrum_enabled:
        print('[CPP speed] Spectrum is inactive for this workflow.', flush=True)
    elif request.cuda_sd and not request.box_attention and os.environ.get('FOOOCUS_CPP_SPEED') and not request.speed_mode:
        if request.trace_cfg:
            # Compare keeps the standard path so both engines run the same recipe.
            # The detail starter renders the speed variants side by side instead.
            print('[CPP speed] Compare pass keeps the standard path - the selected speed '
                  'mode was NOT measured. For a speed measurement select '
                  'stable-diffusion.cpp as backend and generate 2 images.', flush=True)
        else:
            print('[CPP speed] Inactive for these settings. Using the regular generation path.', flush=True)
    if preview is not None:
        command.extend(['--preview', 'on' if '--script' in command else 'proj',
                        '--preview-path', PREVIEW_PATTERN, '--preview-interval', str(request.preview_interval)])
    if cancelled():
        raise Cancelled()
    try:
        library = library_for(cli) if request.reuse else None
        if request.detail is not None:
            library = cli.with_name('forward-detail.dll')
            if (request.detail not in (0, 2) or request.test_speed != '' or not request.plain_text
                    or request.sd1 or request.split_sigmas or not library.is_file()):
                raise BackendError('Invalid detail comparison or missing cuda/forward-detail.dll.')
        elif request.kv_enabled:
            if request.trace_cfg:
                command[0] = str(executable(cli.with_name('forward-kv.exe')))
                command.extend(['--attn-type', 'flash', '--conv-direct', 'on'])
            elif library is not None:
                library = cli.with_name('forward-kv.dll')
                if not library.is_file():
                    raise BackendError('Missing cuda/forward-kv.dll. Install the KV package or use Start-CPP.bat.')
            else:
                warn('CPP KV requires the local runtime. Using regular sd-cli.')
        elif request.cuda_sd and os.environ.get('FOOOCUS_CPP_KV') == '1':
            print('[CPP KV] Inactive for these settings.', flush=True)
        if library and request.can_reuse:
            mmap = '--mmap' in command
            image = session.render(library, request, mmap, cancelled, progress, timeout,
                                   on_start, warn, preview, record_stage, record_counter)
            if image is not None:
                return image
            if record_counter:
                record_counter('cpp_cli_fallback')
        session.release()
        if request.test_speed is not None:
            raise BackendError('Detail comparison requires the selected DLL. No CLI substitution was made.')
        with tempfile.TemporaryDirectory(prefix='fooocus-sdcpp-') as name:
            directory = Path(name)
            if request.image_prompts:
                request.image_prompts.write(directory, request, cancelled, preview is not None)
                if cancelled():
                    raise Cancelled()
            elif request.krea_identity:
                from modules.sd_cpp_workflows import write_identity
                write_identity(directory, request, preview is not None)
            elif request.xl_refiner:
                from modules.sd_cpp_sdxl import refiner_program
                (directory / 'refiner.dgl').write_text(refiner_program(request, preview is not None), encoding='utf-8')
            elif request.batch_cfg:
                from modules.sd_cpp_sdxl import batch_program
                (directory / 'cfg.dgl').write_text(batch_program(request, preview is not None), encoding='utf-8')
            else:
                if request.cuda_sd and os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1' and request.init_image is None:
                    print('[sd-cli] CFG test inactive. Use DPM++ 2M SDE GPU or Euler with Karras, CFG > 1, '
                          'a negative prompt, default VAE, UCache and tiling off.', flush=True)
                (directory / 'prompt.txt').write_text(request.cli_prompt(), encoding='utf-8')
                (directory / 'negative.txt').write_text(request.negative, encoding='utf-8')
            for index, pixels in enumerate(request.references):
                if cancelled():
                    raise Cancelled()
                Image.fromarray(pixels).save(directory / f'reference-{index}.png', compress_level=0)
            if request.init_image is not None:
                # This lossless intermediate is read once by the local CLI.
                Image.fromarray(request.init_image).save(directory / 'init.png', compress_level=0)
            if request.mask is not None:
                Image.fromarray(request.mask).save(directory / 'mask.png', compress_level=1)
            if request.fooocus:
                request.fooocus.prepare(directory)
                if cancelled():
                    raise Cancelled()
            warning = _run(command, directory, cancelled, progress, request.sampling_steps, timeout, on_start,
                           preview, record_stage, request.trace_cfg and compare_diagnostics(), request.preview_interval,
                           record_counter)
            if warning:
                warn(warning)
            with Image.open(directory / 'image.png', formats=['PNG']) as image:
                if image.size != request.output_size:
                    raise BackendError('sd-cli returned unexpected image dimensions.')
                pixels = np.array(image if image.mode == 'RGB' else image.convert('RGB'))
                if record_counter:
                    record_counter('cpp_cli')
                return pixels
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise BackendError(f'Could not run sd-cli or read its output ({type(exc).__name__}).') from exc
