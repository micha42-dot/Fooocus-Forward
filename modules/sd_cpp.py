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
    from modules.sd_cpp_inpaint import Inpaint
    from modules.sd_cpp_ip import ImagePrompts

import numpy as np
from PIL import Image
from modules.sd_cpp_session import library_for, session


NATIVE = 'Fooocus'
SD_CPP = 'stable-diffusion.cpp'
COMPARE = 'Compare SDXL (one pair)'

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


def custom_sigmas(scheduler, steps, sampler):
    """Fooocus SDXL schedules missing from the CLI's named schedulers."""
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
    """Only allow full SDXL base checkpoints in configured model folders."""
    from safetensors import safe_open
    from modules.model_families import _is_unet_cross_attention_key

    if not name or Path(name).is_absolute() or Path(name).suffix.lower() != '.safetensors':
        raise BackendError('Select a full SDXL .safetensors checkpoint for stable-diffusion.cpp.')
    for folder in folders:
        root = Path(folder).resolve()
        model = (root / name).resolve()
        if not model.is_relative_to(root):
            raise BackendError('The selected checkpoint must stay inside its configured folder.')
        if not model.is_file():
            continue
        try:
            with safe_open(str(model), framework='pt', device='cpu') as weights:
                keys = weights.keys()
                if (any(k.startswith('first_stage_model.decoder.') for k in keys)
                        and all(any(k.startswith(f'conditioner.embedders.{i}.') for k in keys) for i in (0, 1))
                        and any(_is_unet_cross_attention_key(k) and weights.get_slice(k).get_shape()[-1] == 2048
                                for k in keys)):
                    return model
        except Exception as exc:
            raise BackendError('Cannot read the selected checkpoint header.') from exc
        break
    raise BackendError('Select an installed SDXL base checkpoint with both text encoders and a VAE.')


def resolve_vae(name, folder):
    from safetensors import safe_open

    root = Path(folder).resolve()
    path = (root / name).resolve()
    if (Path(name).anchor or not path.is_relative_to(root) or not path.is_file()
            or path.suffix.lower() != '.safetensors'):
        raise BackendError('Select an installed SDXL .safetensors VAE from the VAE folder.')
    try:
        with safe_open(str(path), framework='pt', device='cpu') as weights:
            keys = weights.keys()
    except Exception as exc:
        raise BackendError('Cannot read the selected VAE header.') from exc
    if not all(any(k.removeprefix('first_stage_model.').startswith(prefix) for k in keys)
               for prefix in ('encoder.', 'decoder.')):
        raise BackendError('Select a VAE with both encoder and decoder weights.')
    return path


def check_inline_loras(prompt, filenames, loras):
    """The native parser removes unresolved tags. Don't silently run without them."""
    from modules.util import LORAS_PROMPT_PATTERN, resolve_lora_reference

    selected = {name for name, _ in loras}
    for _, reference, _ in LORAS_PROMPT_PATTERN.findall(prompt):
        name = resolve_lora_reference(reference, filenames, warn=lambda _: None)
        if name not in selected:
            raise BackendError('LoRA not selected. Check its relative path and the number of available LoRA slots.')


def resolve_loras(loras, folders):
    """Resolve Fooocus selections in configured folder order, before releasing the model."""
    from safetensors import safe_open

    resolved = []
    for name, strength in loras:
        relative = Path(name)
        if (relative.anchor or '..' in relative.parts or relative.suffix.lower() != '.safetensors'
                or any(c in name for c in '<>:|\r\n\0')):
            raise BackendError('Select local SDXL LoRAs in .safetensors format.')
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
            with safe_open(str(path), framework='pt', device='cpu') as weights:
                keys = weights.keys()
        except Exception as exc:
            raise BackendError(f'Cannot read LoRA: {name}.') from exc
        if not any(marker in key.lower() for key in keys for marker in ('lora', 'lokr', 'hada_')):
            raise BackendError(f'Expected a LoRA adapter: {name}.')
        resolved.append((path, float(strength)))
    return tuple(resolved)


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

    @property
    def sampling_steps(self):
        return self.steps

    @property
    def batch_cfg(self):
        # Leave sd-cli in charge of empty-negative handling (prediction dependent),
        # edits, alternate VAEs, caching and special CFG/low-step samplers.
        return (os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda'
                and os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1'
                and self.init_image is None and not self.image_prompts
                and not self.ucache and not self.vae_tiling and not self.vae
                and self.cfg > 1 and bool(self.negative.strip())
                and self.sampler in ('dpmpp_2m_sde_gpu', 'dpmpp_2m', 'euler')
                and self.scheduler == 'karras')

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
        if self.sampler not in SAMPLERS:
            raise BackendError(f'Sampler {self.sampler} is unavailable in sd-cli. Select Fooocus to use it.')
        if self.scheduler not in SCHEDULERS:
            raise BackendError(f'Scheduler {self.scheduler} is unavailable in sd-cli. Select Fooocus to use it.')
        if self.sampler == 'ddim' and self.mask is not None:
            raise BackendError('For masked DDIM use Fooocus, or choose the separate CPP sampler ddim_trailing.')
        if not all(64 <= n <= 4096 and n % 8 == 0 for n in (self.width, self.height)):
            raise BackendError('Use dimensions from 64 to 4096, divisible by 8.')
        if not (1 <= self.steps <= 200 and 0 <= self.seed < 2**63 and math.isfinite(self.cfg)
                and 1 <= self.clip_skip <= 12):
            raise BackendError('Invalid steps, seed, guidance scale or CLIP skip.')
        if self.init_image is None and not self.image_prompts and not self.prompt.strip():
            raise BackendError('Enter a prompt for stable-diffusion.cpp.')
        extra = []
        if self.trace_cfg or self.batch_cfg:
            extra.append('--verbose')
        # Portable CUDA only. Leave editing, Image Prompt and standalone CLIs unchanged.
        if os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda' and self.init_image is None and not self.image_prompts:
            if os.environ.get('FOOOCUS_CPP_MMAP') == '1':
                extra.append('--mmap')
            if os.environ.get('FOOOCUS_CPP_CONV_OFF') == '1' and not self.batch_cfg:
                extra.extend(['--conv-direct', 'auto,diffusion=off'])
        if self.ucache:
            if self.init_image is not None or self.image_prompts or self.steps < 12:
                raise BackendError('CPP UCache requires text to image with at least 12 steps.')
            extra.extend(['--cache-mode', 'ucache', '--cache-option', 'threshold=0.25,start=0.2,end=0.8'])
        if self.vae:
            extra.extend(['--vae', str(self.vae)])
        if self.vae_tiling:
            extra.append('--vae-tiling')
            if self.init_image is None:
                # Four overlapping tiles cover the standard 1152 x 896 canvas.
                # Keep the existing, smaller upscale tiles for image edits.
                extra.extend(['--vae-tile-size', '640x640', '--vae-tile-overlap', '0.125'])
        size = (self.height, self.width)
        schedule_steps = self.steps
        if self.init_image is not None:
            if self.init_image.dtype != np.uint8 or self.init_image.shape != (*size, 3):
                raise BackendError('Invalid sd-cli input image.')
            if not 0 < self.strength <= 1:
                raise BackendError('Choose a denoising strength above zero and at most one.')
            # Fooocus takes the last N steps from a longer schedule. The pinned
            # CLI retains floor(schedule_steps * strength) + 1. Aim mid-bin.
            if self.strength < 1:
                if self.strength < self.steps / 10000:
                    raise BackendError('Increase strength to keep the schedule within 10000 steps.')
                schedule_steps = int(self.steps / self.strength)
            fraction = (self.steps - .5) / schedule_steps if schedule_steps > self.steps else 1.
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
        elif self.sampler == 'dpmpp_2m_sde_gpu' and not self.batch_cfg:
            extra.extend(['--extra-sample-args', 'brownian_tree_rng=cuda'])
        if any(re.search(r'<\s*lora\s*:', p, re.I) for p in (self.prompt, self.negative)):
            raise BackendError('Select LoRAs in Models or use <lora:name:weight> on the first positive prompt line.')
        sigmas = custom_sigmas(self.scheduler, schedule_steps, self.sampler)
        if self.image_prompts:
            if self.init_image is not None:
                raise BackendError('Mixing Image Prompt with image edits is not supported by sd-cli.')
            return ['-M', 'dgl', '--script', 'ip.dgl']
        if self.loras:
            self.cli_prompt()  # Validate the generated tags before a comparison starts.
        if self.batch_cfg:
            return ['-M', 'dgl', '--script', 'cfg.dgl', *extra]
        if self.sampler == 'tcd':
            extra.extend(['--eta', '0.3'])
        if sigmas is None:
            extra.extend(['--scheduler', SCHEDULERS[self.scheduler]])
        else:
            extra.extend(['--sigmas', ','.join(format(sigma, '.9g') for sigma in sigmas)])
        return [
            '--model', str(self.checkpoint.resolve()), '--output', 'image.png',
            '--prompt-file', 'prompt.txt', '--negative-prompt-file', 'negative.txt',
            '--width', str(self.width), '--height', str(self.height), '--seed', str(self.seed),
            '--steps', str(schedule_steps), '--cfg-scale', str(self.cfg), '--clip-skip', str(self.clip_skip),
            '--sampling-method', SAMPLERS[self.sampler],
        ] + extra + (['--lora-model-dir', str(self.lora_directory())] if self.loras else [])


PREVIEW_PATTERN = 'preview-%03d.png'


def _report_timings(reader, steps, record_stage, *, trace_cfg=False, mmap=False):
    """Use the CLI's own timers, independent of buffered progress and previews."""
    reader.seek(0)
    totals = {}
    step_times = {}
    in_sample = False
    batched = mapped = False
    rate = re.compile(rb'\|\s*(1|%d)/%d\s*-\s*(\d{1,6}\.\d+)(s/it|it/s)' % (steps, steps))
    for line in reader:
        if b'[V] batching compatible positive and negative UNet branches' in line:
            batched = True
        if b'[I] using mmap for ' in line:
            mapped = True
        if b'[I] sampling started:' in line:
            in_sample = True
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
    if trace_cfg:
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


def _run(command, directory, cancelled, progress, steps, timeout, on_start=None, preview=None, record_stage=None):
    # A file keeps verbose CLI output from filling a pipe while the worker checks Stop/Skip.
    log = directory / 'render.log'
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
                if (preview is not None and last_frame < steps
                        and (chunk or finished or (directory / (PREVIEW_PATTERN % last_frame)).is_file())):
                    for step, pixels in _read_previews(directory, last_frame, steps, finished=finished):
                        if cancelled():
                            raise Cancelled()
                        last_frame = step
                        last_step = max(last_step, step)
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
                    tail = data[-64:]
                    for current, total in re.findall(rb'\b(\d{1,4})\s*/\s*(\d{1,4})\b', data):
                        if int(total) == steps and last_step < int(current) <= steps:
                            last_step = int(current)
                            progress(last_step)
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
                    lora_warning = 'sd-cli skipped some LoRA weights. Check that the LoRA matches your SDXL model.'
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
            if '--script' in command:
                raise BackendError(f'CPP Image Prompt failed (exit {process.returncode}). '
                                   'Check SDXL Plus adapters, CLIP Vision, model and available memory.')
            raise BackendError(f'sd-cli exited with code {process.returncode}. Check the model, device and CLI version.')
        _report_timings(reader, steps, record_stage, trace_cfg='--verbose' in command, mmap='--mmap' in command)
        if preview is not None and not last_frame:
            return (lora_warning + ' ' if lora_warning else '') + 'No sampling previews received. Check the sd-cli version.'
        return lora_warning


def render(cli, request, cancelled, progress, timeout=1800, on_start=None, warn=print, preview=None, record_stage=None):
    """Use a compatible local runtime for text jobs, or the isolated CLI path."""
    cli = executable(cli)
    command = [str(cli), *request.arguments()]
    if preview is not None:
        command.extend(['--preview', 'on' if '--script' in command else 'proj',
                        '--preview-path', PREVIEW_PATTERN, '--preview-interval', '1'])
    if cancelled():
        raise Cancelled()
    try:
        library = library_for(cli) if request.reuse else None
        if (library and request.init_image is None and not request.image_prompts
                and not request.ucache and not request.vae_tiling and not request.trace_cfg
                and '--conv-direct' not in command and '--script' not in command):
            image = session.render(library, request, '--mmap' in command, cancelled, progress, timeout,
                                   on_start, warn, preview, record_stage)
            if image is not None:
                return image
        session.release()
        with tempfile.TemporaryDirectory(prefix='fooocus-sdcpp-') as name:
            directory = Path(name)
            if request.image_prompts:
                request.image_prompts.write(directory, request, cancelled, preview is not None)
                if cancelled():
                    raise Cancelled()
            elif request.batch_cfg:
                from modules.sd_cpp_sdxl import batch_program
                (directory / 'cfg.dgl').write_text(batch_program(request, preview is not None), encoding='utf-8')
            else:
                if os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1' and request.init_image is None:
                    print('[sd-cli] CFG test inactive. Use DPM++ 2M SDE GPU or Euler with Karras, CFG > 1, '
                          'a negative prompt, default VAE, UCache and tiling off.', flush=True)
                (directory / 'prompt.txt').write_text(request.cli_prompt(), encoding='utf-8')
                (directory / 'negative.txt').write_text(request.negative, encoding='utf-8')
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
                           preview, record_stage)
            if warning:
                warn(warning)
            with Image.open(directory / 'image.png', formats=['PNG']) as image:
                if image.size != (request.width, request.height):
                    raise BackendError('sd-cli returned unexpected image dimensions.')
                return np.array(image.convert('RGB'))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise BackendError(f'Could not run sd-cli or read its output ({type(exc).__name__}).') from exc
