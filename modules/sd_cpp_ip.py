"""Local SDXL Image Prompt and FaceSwap via sd-cli's DGL IP-Adapter operators."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image

from modules.sd_cpp import BackendError, Cancelled, SAMPLERS, SCHEDULERS


@dataclass(frozen=True)
class Reference:
    image: np.ndarray
    adapter: Path
    stop: float
    weight: float


def _installed(folder, *names):
    for name in names:
        path = Path(folder) / name
        if path.is_file():
            return path.resolve()
    raise BackendError(f'Missing local Image Prompt file in {folder}: {" or ".join(names)}')


def prepare(job, config):
    from modules import flags
    from modules.util import HWC3, resize_image

    supported = {flags.cn_ip: 'ip-adapter-plus_sdxl_vit-h',
                 flags.cn_ip_face: 'ip-adapter-plus-face_sdxl_vit-h'}
    if any(tasks for kind, tasks in job.cn_tasks.items() if kind not in supported):
        raise BackendError('PyraCanny and CPDS require the native renderer. Choose ImagePrompt or FaceSwap.')
    refs = []
    for kind, stem in supported.items():
        for pixels, stop, weight in job.cn_tasks.get(kind, ()):
            if not 0 <= stop <= 1 or not 0 <= weight <= 2:
                raise BackendError('Check Image Prompt Stop At and Weight.')
            if not stop or not weight:
                continue
            adapter = _installed(config.path_controlnet, stem + '.safetensors', stem + '.bin')
            pixels = HWC3(pixels)
            if kind == flags.cn_ip_face and not job.skipping_cn_preprocessor:
                # The native cropper initializes both models and would otherwise download them.
                for name in ('detection_Resnet50_Final.pth', 'parsing_parsenet.pth'):
                    if not (Path(config.path_controlnet) / name).is_file():
                        raise BackendError(f'FaceSwap needs {name} in controlnet. For a cropped face, '
                                           'enable Skip Preprocessors.')
                from extras.face_crop import crop_image
                pixels = crop_image(pixels)
            pixels = resize_image(pixels, 224, 224, resize_mode=0)
            refs.append(Reference(pixels, adapter, float(stop), float(weight)))
    if not refs:
        raise BackendError('Provide an Image Prompt or FaceSwap image with positive Stop At and Weight.')
    vision = _installed(config.path_clip_vision, 'clip_vision_vit_h.safetensors', 'clip_vision_h.safetensors')
    negative = Path(config.path_controlnet) / 'fooocus_ip_negative.safetensors'
    return ImagePrompts(vision, negative if negative.is_file() else None, tuple(refs))


def _flatten_adapter(source, destination):
    """The pinned loader requires flat image_proj.* and ip_adapter.* tensor names."""
    import torch
    from safetensors.torch import save_file

    try:
        try:
            state = torch.load(str(source), weights_only=True, map_location='cpu', mmap=True)
        except RuntimeError as exc:
            if 'mmap' not in str(exc):
                raise
            state = torch.load(str(source), weights_only=True, map_location='cpu')
        tensors = {f'{group}.{name}': value.contiguous()
                   for group in ('image_proj', 'ip_adapter') for name, value in state[group].items()}
        if 'image_proj.latents' not in tensors or 'ip_adapter.1.to_k_ip.weight' not in tensors:
            raise ValueError('Expected IP-Adapter Plus weights')
        save_file(tensors, str(destination))
    except Exception as exc:
        raise BackendError(f'Cannot prepare {source.name}. Check the local adapter and temporary disk space.') from exc


@dataclass(frozen=True)
class ImagePrompts:
    vision: Path
    negative: Path | None
    references: tuple[Reference, ...]

    def write(self, directory, request, cancelled, preview):
        adapters = {}
        for index, ref in enumerate(self.references):
            if cancelled():
                raise Cancelled()
            Image.fromarray(ref.image).save(directory / f'ref-{index}.png')
            if ref.adapter not in adapters:
                path = ref.adapter
                if path.suffix == '.bin':
                    path = directory / f'adapter-{index}.safetensors'
                    _flatten_adapter(ref.adapter, path)
                adapters[ref.adapter] = path
        if self.negative:
            from safetensors.torch import load_file
            try:
                data = load_file(str(self.negative), device='cpu')['data']
                if tuple(data.shape) not in ((1, 16, 2048), (16, 2048)):
                    raise ValueError('Invalid SDXL token shape')
                np.save(directory / 'negative.npy', data.float().reshape(16, 2048).numpy())
            except Exception as exc:
                raise BackendError('Check fooocus_ip_negative.safetensors in controlnet.') from exc
        script = self.program(request, adapters, preview)
        (directory / 'ip.dgl').write_text(script, encoding='utf-8')

    def program(self, req, adapters, preview):
        # All external strings are DGL string literals, including multiline styles.
        def literal(value):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)

        model = literal(req.checkpoint.resolve().as_posix())
        vae = literal((req.vae or req.checkpoint).resolve().as_posix())
        dims = f'width = {req.width}, height = {req.height}'
        prompt_args = f'{dims}, clip_skip = {req.clip_skip}'
        lines = ['# version: 0.0.0', 'fn main() {',
                 f'vision = load_vision_encoder({literal(self.vision.as_posix())})']
        ids = {key: i for i, key in enumerate(adapters)}
        for key, path in adapters.items():
            lines.append(f'adapter{ids[key]} = ip_adapter::load({literal(path.as_posix())}, family = "sdxl")')
        if self.negative:
            lines.append('negative_image = tensor::load("negative.npy")')
        else:
            lines.append('empty = encode_vision(vision, image::load("ref-0.png"), pooled = false, '
                         'clip_skip = 2, zero_input = true)')
            for i in ids.values():
                lines.append(f'empty{i} = ip_adapter::project(adapter{i}, empty)')
        for i, ref in enumerate(self.references):
            lines.append(f'vis{i} = encode_vision(vision, image::load("ref-{i}.png"), pooled = false, clip_skip = 2)')
            lines.append(f'tokens{i} = ip_adapter::project(adapter{ids[ref.adapter]}, vis{i})')
        if req.loras:
            paths = literal([path.as_posix() for path, _ in req.loras])
            weights = literal([float(weight) for _, weight in req.loras])
            lines.extend([f'loras = load_loras({paths})',
                          f'text = apply_loras(load_text_encoder({model}), loras, weights = {weights}, require_match = false)',
                          f'unet = apply_loras(load_unet({model}), loras, weights = {weights}, require_match = false)'])
        else:
            lines.extend([f'text = load_text_encoder({model})', f'unet = load_unet({model})'])
        lines.extend([f'pos0 = encode_prompt(text, {literal(req.prompt)}, {prompt_args})',
                      f'neg0 = encode_prompt(text, {literal(req.negative)}, {prompt_args})',
                      'schedule = predictor(unet, pos0)'])
        for i, ref in enumerate(self.references):
            n = ids[ref.adapter]
            negative = 'negative_image' if self.negative else f'empty{n}'
            # Fooocus current_step = 1 - timestep / 999. DGL takes normalized t.
            args = f'strength = {ref.weight}'
            if ref.stop < 1:
                args += f', end_sigma = t_to_sigma(schedule, t = {1 - ref.stop:.6f})'
            lines.extend([f'pos{i+1} = ip_adapter::apply(pos{i}, adapter{n}, tokens{i}, {args})',
                          f'neg{i+1} = ip_adapter::apply(neg{i}, adapter{n}, {negative}, {args})'])
        count = len(self.references)
        observer = ', observer = preview()' if preview else ''
        lines.extend([f'guided = cfg(predictor(unet, pos{count}), predictor(unet, neg{count}), scale = {req.cfg})',
                      f'vae = load_vae({vae}, conv_scale = 0.03125)',
                      f'base = tensor::zeros(latent_shape(vae, {dims}))',
                      f'sigmas = make_sigmas(guided, latent = base, scheduler = "{SCHEDULERS[req.scheduler]}", steps = {req.steps})',
                      f'rng = make_rng("cuda", seed = {req.seed})',
                      'start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])',
                      f'latent = sample(start, sigmas, predict = guided, method = "{SAMPLERS[req.sampler]}", rng = rng{observer})',
                      'pixels = vae_decode(vae, unet_to_vae_latents(vae, latent), tiling = tiling())',
                      'saved = image::save("image.png", pixels)',
                      'return {output_path = saved}', '}'])
        return '\n'.join(lines) + '\n'
