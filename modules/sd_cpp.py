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


NATIVE = 'Fooocus'
SD_CPP = 'stable-diffusion.cpp'
COMPARE = 'Compare SDXL (one pair)'

SAMPLERS = {
    'euler': 'euler', 'euler_ancestral': 'euler_a', 'heun': 'heun',
    'dpm_2': 'dpm2', 'dpmpp_2s_ancestral': 'dpm++2s_a',
    'dpmpp_2m': 'dpm++2m', 'dpmpp_2m_sde': 'dpm++2m_sde',
    'dpmpp_2m_sde_gpu': 'dpm++2m_sde', 'lms': 'lms', 'lcm': 'lcm',
}
SCHEDULERS = {
    'normal': 'discrete', 'karras': 'karras', 'exponential': 'exponential',
    'sgm_uniform': 'sgm_uniform', 'simple': 'simple', 'align_your_steps': 'ays', 'lcm': 'lcm',
}


class BackendError(Exception):
    pass


class Cancelled(Exception):
    pass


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

    @property
    def sampling_steps(self):
        return self.steps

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
        if self.sampler not in SAMPLERS or self.scheduler not in SCHEDULERS:
            raise BackendError('Unsupported sampler or scheduler. Try Euler with Karras.')
        if not all(64 <= n <= 4096 and n % 8 == 0 for n in (self.width, self.height)):
            raise BackendError('Use dimensions from 64 to 4096, divisible by 8.')
        if not (1 <= self.steps <= 200 and 0 <= self.seed < 2**63 and math.isfinite(self.cfg)
                and 1 <= self.clip_skip <= 12):
            raise BackendError('Invalid steps, seed, guidance scale or CLIP skip.')
        if self.init_image is None and not self.image_prompts and not self.prompt.strip():
            raise BackendError('Enter a prompt for stable-diffusion.cpp.')
        extra = []
        if self.vae:
            extra.extend(['--vae', str(self.vae)])
        if self.vae_tiling:
            extra.append('--vae-tiling')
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
            extra.extend(['--extra-sample-args', 'fooocus=' + self.fooocus.mode])
        if any(re.search(r'<\s*lora\s*:', p, re.I) for p in (self.prompt, self.negative)):
            raise BackendError('Select LoRAs in Models or use <lora:name:weight> on the first positive prompt line.')
        if self.image_prompts:
            if self.init_image is not None:
                raise BackendError('Mixing Image Prompt with image edits is not supported by sd-cli.')
            return ['-M', 'dgl', '--script', 'ip.dgl']
        if self.loras:
            self.cli_prompt()  # Validate the generated tags before a comparison starts.
        return [
            '--model', str(self.checkpoint.resolve()), '--output', 'image.png',
            '--prompt-file', 'prompt.txt', '--negative-prompt-file', 'negative.txt',
            '--width', str(self.width), '--height', str(self.height), '--seed', str(self.seed),
            '--steps', str(schedule_steps), '--cfg-scale', str(self.cfg), '--clip-skip', str(self.clip_skip),
            '--sampling-method', SAMPLERS[self.sampler], '--scheduler', SCHEDULERS[self.scheduler],
        ] + extra + (['--lora-model-dir', str(self.lora_directory())] if self.loras else [])


def _read_preview(path, previous, preview, step):
    try:
        stamp = path.stat().st_mtime_ns
        if stamp == previous:
            return previous
        with Image.open(path, formats=['PNG']) as image:
            image.thumbnail((768, 768))
            pixels = np.array(image.convert('RGB'))
    except (OSError, ValueError, Image.DecompressionBombError):
        # A concurrent write may not yet be a complete PNG.
        return previous
    preview(step, pixels)
    return stamp


def _run(command, directory, cancelled, progress, steps, timeout, on_start=None, preview=None):
    # A file keeps verbose CLI output from filling a pipe while the worker checks Stop/Skip.
    log = directory / 'render.log'
    with log.open('wb') as output, log.open('rb') as reader:
        process = subprocess.Popen(command, cwd=directory, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        deadline = time.monotonic() + timeout
        tail = b''
        last_step = 0
        preview_stamp = None
        try:
            if on_start is not None:
                on_start(process)
            while process.poll() is None:
                if cancelled():
                    raise Cancelled()
                if time.monotonic() > deadline:
                    raise BackendError('stable-diffusion.cpp timed out.')
                chunk = reader.read(65536)
                if chunk:
                    data = tail + chunk
                    tail = data[-32:]
                    for current, total in re.findall(rb'\b(\d{1,4})\s*/\s*(\d{1,4})\b', data):
                        if int(total) == steps and last_step < int(current) <= steps:
                            last_step = int(current)
                            progress(last_step)
                if preview is not None:
                    preview_stamp = _read_preview(directory / 'preview.png', preview_stamp, preview, last_step)
                time.sleep(.1)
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
        if '--extra-sample-args' in command:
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
        if process.returncode:
            if '--script' in command:
                raise BackendError(f'CPP Image Prompt failed (exit {process.returncode}). '
                                   'Check SDXL Plus adapters, CLIP Vision, model and available memory.')
            raise BackendError(f'sd-cli exited with code {process.returncode}. Check the model, device and CLI version.')
        return lora_warning


def render(cli, request, cancelled, progress, timeout=1800, on_start=None, warn=print, preview=None):
    """Run one image in a private directory. Only the decoded RGB pixels leave it."""
    command = [str(executable(cli)), *request.arguments()]
    if preview is not None:
        command.extend(['--preview', 'on' if request.image_prompts else 'proj',
                        '--preview-path', 'preview.png', '--preview-interval', '2'])
    if cancelled():
        raise Cancelled()
    try:
        with tempfile.TemporaryDirectory(prefix='fooocus-sdcpp-') as name:
            directory = Path(name)
            if request.image_prompts:
                request.image_prompts.write(directory, request, cancelled, preview is not None)
                if cancelled():
                    raise Cancelled()
            else:
                (directory / 'prompt.txt').write_text(request.cli_prompt(), encoding='utf-8')
                (directory / 'negative.txt').write_text(request.negative, encoding='utf-8')
            if request.init_image is not None:
                Image.fromarray(request.init_image).save(directory / 'init.png')
            if request.mask is not None:
                Image.fromarray(request.mask).save(directory / 'mask.png')
            if request.fooocus:
                request.fooocus.prepare(directory)
                if cancelled():
                    raise Cancelled()
            warning = _run(command, directory, cancelled, progress, request.sampling_steps, timeout, on_start, preview)
            if warning:
                warn(warning)
            with Image.open(directory / 'image.png', formats=['PNG']) as image:
                if image.size != (request.width, request.height):
                    raise BackendError('sd-cli returned unexpected image dimensions.')
                return np.array(image.convert('RGB'))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise BackendError(f'Could not run sd-cli or read its output ({type(exc).__name__}).') from exc
