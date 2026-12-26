"""CPP workflows whose pinned DGL templates take explicit local inputs."""
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from modules.sd_cpp import BackendError, Cancelled, _run, session
from modules.sd_cpp_helper import CPP_VERSION, WORKFLOW_COMMITS
from modules.sd_cpp_sdxl import literal


def _program(directory, template, variables, preview=False, tiled=False):
    code = Path(__file__).with_name(template).read_text(encoding='utf-8')
    prefix, defaults = code.split('var {', 1)
    _, body = defaults.split('\n}', 1)
    assignments = '\n'.join(f'    {key} = {literal(value)}' for key, value in variables.items())
    if tiled:
        decode = 'vae_decode(vae, dit_to_vae_latents(vae, latent))'
        if body.count(decode) != 1:
            raise BackendError('This workflow does not support tiled VAE decoding.')
        body = body.replace(decode, decode[:-1] + ', tiling = tiling())')
    if preview:
        body = body.replace('predict = predict, method = method, rng = rng)',
                            'predict = predict, method = method, rng = rng, observer = preview())', 1)
    (directory / 'workflow.dgl').write_text(prefix + 'var {\n' + assignments + '\n}' + body, encoding='utf-8')


def write_identity(directory, req, preview):
    if os.environ.get('FOOOCUS_CPP_RUNTIME_TAG') not in WORKFLOW_COMMITS:
        raise BackendError(f'Krea Identity Edit requires CPP {CPP_VERSION}. '
                           f'Upgrade with --install-cpp-{CPP_VERSION}.')
    if len(req.references) not in (1, 2):
        raise BackendError('Krea Identity Edit accepts the subject image and an optional scene image before it.')
    prompt = req.prompt.strip()
    if '<image:subject>' not in prompt:
        prompt = '<image:subject>' + prompt
    if len(req.references) == 2 and '<image:scene>' not in prompt:
        prompt = '<image:scene>' + prompt
    variables = {
        'model_path': req.checkpoint.as_posix(), 'text_path': req.llm.as_posix(),
        'vision_path': req.vision.as_posix() if req.vision else '', 'vae_path': req.vae.as_posix(),
        'lora_paths': [path.as_posix() for path, _ in req.loras],
        'lora_strengths': [weight for _, weight in req.loras],
        'reference_paths': [f'reference-{i}.png' for i in range(len(req.references))],
        'output_path': 'image.png', 'prompt': prompt, 'seed': req.seed,
        'rng_type': 'cuda', 'width': req.width, 'height': req.height, 'grounding_px': 768,
        'steps': req.steps, 'method': 'euler', 'scheduler': req.cpp_scheduler,
    }
    _program(directory, 'krea_identity.dgl', variables, preview, req.vae_tiling)


def check_seedvr_size(height, width):
    # The pinned DGL runtime limits a single tensor to 256 MiB.
    if 3 * 4 * (2 * width + 15) * (2 * height + 15) >= 256 * 1024**2:
        raise BackendError('This image is too large for the SeedVR2 CPP tensor limit. Use a smaller input.')


def restore(cli, pixels, files, seed, cancelled, progress, on_start):
    if cancelled():
        raise Cancelled()
    session.release()
    height, width = pixels.shape[:2]
    check_seedvr_size(height, width)
    with tempfile.TemporaryDirectory(prefix='forward-seedvr2-') as name:
        directory = Path(name)
        Image.fromarray(pixels).save(directory / 'source.png', compress_level=0)
        _program(directory, 'seedvr2_image.dgl', {
            'dit_path': files[0].as_posix(), 'vae_path': files[1].as_posix(), 'input_path': 'source.png',
            'output_path': 'image.png', 'seed': seed, 'window_size': 5, 'factor': 2,
        })
        _run([str(cli), '-M', 'dgl', '--script', 'workflow.dgl'], directory,
             cancelled, progress, 1, 1800, on_start)
        if cancelled():
            raise Cancelled()
        try:
            with Image.open(directory / 'image.png', formats=['PNG']) as output:
                if output.size != (width * 2, height * 2):
                    raise BackendError('SeedVR2 returned unexpected output dimensions.')
                return np.array(output.convert('RGB'))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise BackendError('SeedVR2 did not produce a readable PNG image.') from exc
