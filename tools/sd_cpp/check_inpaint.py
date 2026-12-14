"""Exercise Fooocus SDXL sampling using only the shapes of the locally installed v2.6 patch."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules.inpaint_worker import InpaintHead
from modules.sd_cpp_inpaint import Inpaint


# A 32-channel test UNet consumes the first 32 channels of the real 320-channel head.
GRAPH = """# version: 0.0.0
fn main() {
    c = {crossattn = tensor::zeros([2048, 8, 1]), vector = tensor::zeros([2816, 1])}
    cond = tensor::randn_like(tensor::zeros([8, 8, 5, 1]), rng = make_rng("cpu", seed = 42))
    features = fooocus_head(cond)
    small = features[:, :, :32, :]
    base_model = load_unet("mini.safetensors", family = "sdxl")
    edit_base = load_unet("mini.safetensors", family = "sdxl", weights_override = "fooocus.index")
    pos = predictor(edit_base, c, concat = small)
    neg = predictor(edit_base, c, concat = small)
    normal = predictor(base_model, c)
    initial = cfg(pos, neg, scale = 4)
    finish = cfg(normal, normal, scale = 4)
    base = tensor::full([8,8,4,1], 0.25)
    mask = tensor::threshold(cond[:, :, :1, :], threshold = 0.0)
    sigmas = tensor::vector([1.0,0.8,0.6,0.4,0.2,0.0], dtype = "f32")
    switch_at = math::floor((tensor::numel(sigmas) - 1) * 0.8 + 0.5)
    combined = switch_predictor(initial, finish, after_steps = switch_at)
    result = sample(base, sigmas, predict = combined, method = "euler", rng = make_rng("cpu",seed=20), base=base, denoise_mask=mask, fooocus_rng = make_rng("cpu",seed=21))
    return {result = result, mask = mask, features = features, cond = cond}
}
"""


def fixture(state, root):
    torch.manual_seed(79)
    weights, delta = {}, {}
    for key, (q, low, high) in state.items():
        def shrink(t):
            return [n // 10 if n % 320 == 0 else n for n in t.shape]

        shape = shrink(q)
        if q.ndim > 1:
            w = torch.randn(shape).half() * .003
        else:
            w = torch.full(shape, .001 if key.endswith('bias') else 1., dtype=torch.float16)
        weights['model.' + key] = w
        delta[key] = (torch.full(shape, 127, dtype=q.dtype), torch.full(shrink(low), -.01).half(),
                      torch.full(shrink(high), .015).half())
    # v2.6 only patches the first four transformer blocks of each deep stage.
    for key in list(weights):
        if '.transformer_blocks.3.' in key:
            for i in range(4, 10):
                weights[key.replace('.transformer_blocks.3.', f'.transformer_blocks.{i}.')] = weights[key].clone()
    save_file(weights, root / 'mini.safetensors')
    torch.save(delta, root / 'inpaint_v26.fooocus.patch')
    head = InpaintHead()
    head.load_state_dict({'head': torch.randn(320, 5, 3, 3) * .03})
    torch.save(head.state_dict(), root / 'fooocus_inpaint_head.pth')
    Inpaint.resolve(root, 'v2.6', False).prepare(root)
    for key, (q, low, high) in delta.items():
        diff = (q.float() / 255.) * (high.float() - low.float()) + low.float()
        weights['model.' + key] = (weights['model.' + key].float() + diff).half()
    save_file(weights, root / 'merged.safetensors')
    prefix = 'lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_v'
    save_file({prefix + '.lora_down.weight': torch.randn(2, 64).half(),
               prefix + '.lora_up.weight': torch.randn(64, 2).half()}, root / 'adapter.safetensors')
    return head


def verify(cli, state, root):
    def run(graph):
        (root / 'test.dgl').write_text(graph, encoding='utf-8')
        cmd = [cli, '-M', 'dgl', '--script', 'test.dgl', '-t', '4']
        for field in ('features', 'cond', 'mask', 'result'):
            cmd.extend(['--tensor', field, field + '.npy'])
        subprocess.run(cmd, check=True, cwd=root, timeout=300)
        return np.load(root / 'result.npy')

    head = fixture(state, root)
    result = run(GRAPH)
    cond = torch.from_numpy(np.load(root / 'cond.npy'))
    np.testing.assert_allclose(head(cond).detach().numpy(), np.load(root / 'features.npy'), atol=1e-6, rtol=1e-5)
    mask = np.broadcast_to(np.load(root / 'mask.npy'), result.shape)
    np.testing.assert_array_equal(result * (1 - mask), .25 * (1 - mask))
    assert np.isfinite(result).all() and np.any((result - .25) * mask)
    reference = run(GRAPH.replace('"mini.safetensors", family = "sdxl", weights_override = "fooocus.index"',
                                  '"merged.safetensors", family = "sdxl"'))
    np.testing.assert_allclose(result, reference, rtol=1e-4, atol=1e-4)
    for variant in (GRAPH.replace(', concat = small', ''),
                    GRAPH.replace('after_steps = switch_at', 'after_steps = 5'),
                    GRAPH.replace('    pos = predictor(edit_base', '''    adapter = load_lora("adapter.safetensors")
    adapted = apply_lora(edit_base, adapter, weight = 0.1)
    adapted_ref = apply_lora(base_model, adapter, weight = 0.1)
    pos = predictor(adapted''').replace('neg = predictor(edit_base', 'neg = predictor(adapted')
                    .replace('normal = predictor(base_model', 'normal = predictor(adapted_ref')):
        values = run(variant)
        assert np.isfinite(values).all() and np.any(values != result)
    print('Fooocus head, patch, mask, synthetic refiner and LoRA checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli', type=Path)
    parser.add_argument('patch', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        verify(args.cli.resolve(), torch.load(str(args.patch), weights_only=True, map_location='cpu', mmap=True), Path(temp))
