"""Prepare local ControlNet maps and write the matching DGL conditions."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from modules.sd_cpp import BackendError, Z_IMAGE
from modules.sd_cpp_sdxl import literal


@dataclass(frozen=True)
class Guide:
    image: np.ndarray
    path: Path
    stop: float
    weight: float


def prepare(job, config, family):
    from modules import flags
    from modules.sd_cpp_downloads import control_location
    tasks = getattr(job, 'cn_tasks', {})
    if tasks.get(flags.cn_cpds):
        raise BackendError('Fooocus CPDS uses Control-LoRA weights. Select Fooocus for CPDS, or use CPP PyraCanny.')
    kinds = {flags.cn_canny: 'canny', flags.cn_control_map: 'pose'}
    result = []
    for kind, suffix in kinds.items():
        for pixels, stop, weight in tasks.get(kind, ()):
            if not 0 <= stop <= 1 or not 0 <= weight <= 2:
                raise BackendError('Check ControlNet Stop At and Weight.')
            if not stop or not weight:
                continue
            key = 'z-image' if family == 'z_image' else f'{family}-{suffix}'
            target, installed = control_location(config, key)
            if installed is None:
                raise BackendError(f'Missing or damaged {target.name}. Install it under Advanced > Model Downloads > ControlNet.')
            from modules.util import HWC3

            pixels = HWC3(pixels)
            if kind != flags.cn_control_map and not job.skipping_cn_preprocessor:
                from extras import preprocessors
                # Keep tiny maps valid when the pyramid scales its input down.
                h, w = pixels.shape[:2]
                if min(h, w) < 16:
                    pixels = np.array(Image.fromarray(pixels).resize((max(16, w), max(16, h))))
                pixels = HWC3(preprocessors.canny_pyramid(
                    pixels, job.canny_low_threshold, job.canny_high_threshold))
            result.append(Guide(pixels, installed, float(stop), float(weight)))
    return tuple(result)


def save_maps(directory, controls, req):
    for index, guide in enumerate(controls):
        Image.fromarray(guide.image).resize((req.width, req.height), Image.Resampling.NEAREST).save(
            directory / f'control-{index}.png')


def condition_lines(controls, family, positive, negative=None):
    lines = []
    for index, guide in enumerate(controls):
        lines.append(f'control{index} = controlnet::load({literal(guide.path.as_posix())}, family = "{family}")')
        lines.append(f'map{index} = image::to_f32(image::load("control-{index}.png"), channels = 3)')
        hint = f'map{index}'
        if family == 'z_image':
            lines.append(f'enc{index} = vae_encode(vae, {hint}, rng = rng, posterior = "mode")')
            lines.append(f'hint{index} = tensor::pad(vae_to_dit_latents(vae, enc{index}), [0, 0, 0, 0, 0, 17])')
            hint = f'hint{index}'
        options = f'control{index}, {hint}, strength = {guide.weight}'
        if guide.stop < 1:
            options += f', end_sigma = t_to_sigma(schedule, t = {1 - guide.stop:.6f})'
        lines.append(f'pos_control{index} = controlnet::apply({positive}, {options})')
        positive = f'pos_control{index}'
        if negative is not None:
            lines.append(f'neg_control{index} = controlnet::apply({negative}, {options})')
            negative = f'neg_control{index}'
    return lines, positive, negative


@dataclass(frozen=True)
class ZImageControls:
    controls: tuple[Guide, ...]
    split_backend = Z_IMAGE
    references = ()

    def write(self, directory, request, cancelled, preview):
        save_maps(directory, self.controls, request)
        (directory / 'ip.dgl').write_text(self.program(request, preview), encoding='utf-8')

    def program(self, req, preview):
        def loader(symbol, path):
            return f'{symbol}({literal(path.as_posix())}, family = "z_image", params_backend = "cpu")'

        dims = f'width = {req.width}, height = {req.height}'
        lines = ['# version: 0.0.0', 'fn main() {',
                 f'text = {loader("load_text_encoder", req.llm)}',
                 f'vae = {loader("load_vae", req.vae)}',
                 f'base_dit = {loader("load_dit", req.checkpoint)}']
        if req.loras:
            paths = literal([path.as_posix() for path, _ in req.loras])
            weights = literal([weight for _, weight in req.loras])
            lines.extend([f'loras = load_loras({paths})',
                          f'dit = apply_loras(base_dit, loras, weights = {weights})'])
        else:
            lines.append('dit = base_dit')
        lines.extend([f'rng = make_rng("cuda", seed = {req.seed})',
                      f'condition = encode_prompt(text, {literal(req.prompt)}, {dims})',
                      'schedule = predictor(dit, condition)'])
        conditions, positive, _ = condition_lines(self.controls, 'z_image', 'condition')
        lines += conditions + [f'guided = predictor(dit, {positive})']
        observer = ', observer = preview()' if preview else ''
        tiles = ', tiling = tiling()' if req.vae_tiling else ''
        return '\n'.join(lines + [
            f'base = tensor::zeros(latent_shape(vae, {dims}))',
            f'sigmas = make_sigmas(guided, latent = base, steps = {req.steps}, scheduler = "discrete")',
            'start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])',
            f'latent = sample(start, sigmas, predict = guided, method = "euler", rng = rng{observer})',
            f'image = vae_decode(vae, dit_to_vae_latents(vae, latent){tiles})',
            'saved = image::save("image.png", image)', 'return {output_path = saved}', '}',
        ]) + '\n'
