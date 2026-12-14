"""Check the actual SDXL DGL programs and a small IP-Adapter Plus projection offline."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules.sd_cpp import RenderRequest
from modules.sd_cpp_ip import ImagePrompts, Reference


def fixture(directory):
    torch.manual_seed(7)
    projection = {'latents': torch.randn(1, 16, 64)}
    for key in ('proj_in', 'proj_out', 'norm_out', 'layers.0.0.norm1', 'layers.0.0.norm2', 'layers.0.1.0'):
        projection[key + '.bias'] = torch.zeros(64)
        projection[key + '.weight'] = torch.randn(64, 64) * .1 if key.startswith('proj') else torch.ones(64)
    for key in ('0.to_q', '0.to_kv', '0.to_out', '1.1', '1.3'):
        projection['layers.0.' + key + '.weight'] = torch.randn(128 if key == '0.to_kv' else 64, 64) * .1
    attention = {f'1.to_{key}_ip.weight': torch.randn(64, 64) for key in ('k', 'v')}
    torch.save(dict(image_proj=projection, ip_adapter=attention), directory / 'test.bin')
    save_file({'data': torch.ones(1, 16, 2048)}, str(directory / 'negative.safetensors'))


def check(cli, directory):
    fixture(directory)
    first = Reference(np.zeros((224, 224, 3), np.uint8), directory / 'test.bin', .5, .6)
    second = Reference(first.image, directory / 'face.safetensors', .9, .75)
    for multiple in (False, True):
        refs = ImagePrompts(directory / 'vision.safetensors',
                            directory / 'negative.safetensors' if multiple else None,
                            (first, second) if multiple else (first,))
        request = RenderRequest(directory / 'base.safetensors', 'a "city"\nMünchen', '', 1024, 1024, 42,
                                30, 5., 'dpmpp_2m_sde_gpu', 'karras', 2, image_prompts=refs,
                                loras=((directory / 'style.safetensors', .5),) if multiple else ())
        refs.write(directory, request, lambda: False, preview=multiple)
        subprocess.run([cli, *request.arguments(), '--check'], cwd=directory, check=True, timeout=60)

    program = """# version: 0.0.0
fn main() {
    adapter = ip_adapter::load("adapter-0.safetensors", family = "sdxl")
    tokens = ip_adapter::project(adapter, tensor::zeros([64, 17, 1]))
    return {tokens = tokens}
}
"""
    (directory / 'project.dgl').write_text(program, encoding='utf-8')
    subprocess.run([cli, '-M', 'dgl', '--script', 'project.dgl', '--tensor', 'tokens', 'tokens.npy'],
                   cwd=directory, check=True, timeout=90)
    tokens = np.load(directory / 'tokens.npy')
    if tokens.shape != (16, 64) or not np.isfinite(tokens).all() or tokens.std() < .1:
        raise ValueError('Unexpected IP-Adapter projection')
    print('Single and combined reference programs and miniature Plus projection passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.cli.resolve(strict=True), Path(temp))
