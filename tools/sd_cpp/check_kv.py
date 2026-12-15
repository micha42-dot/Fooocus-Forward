"""Run a reduced SDXL UNet on the CPU. No checkpoint or tokenizer download."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import numpy as np


def write_tensors(path, weights):
    header = {}
    offset = 0
    for name, value in weights.items():
        header[name] = dict(dtype='F16', shape=value.shape, data_offsets=[offset, offset + value.nbytes])
        offset += value.nbytes
    encoded = json.dumps(header, separators=(',', ':')).encode('ascii')
    encoded += b' ' * (-len(encoded) % 8)
    with path.open('wb') as stream:
        stream.write(struct.pack('<Q', len(encoded)))
        stream.write(encoded)
        for value in weights.values():
            stream.write(value.tobytes())


def fixture(folder):
    # All 70 SDXL transformer blocks, one tenth the normal image channels.
    rng = np.random.default_rng(42)
    weights = {}

    def add(name, out, inp=0, kernel=0, bias=True):
        shape = (out, inp) + ((kernel, kernel) if kernel else ())
        weight = rng.standard_normal(shape, dtype=np.float32) * .012 if inp else np.ones(out)
        weights['model.diffusion_model.' + name + '.weight'] = weight.astype('<f2')
        if bias:
            weights['model.diffusion_model.' + name + '.bias'] = np.full(out, .001, dtype='<f2')

    def residual(name, inp, out):
        add(name + '.in_layers.0', inp)
        add(name + '.in_layers.2', out, inp, 3)
        add(name + '.emb_layers.1', out, 128)
        add(name + '.out_layers.0', out)
        add(name + '.out_layers.3', out, out, 3)
        if inp != out:
            add(name + '.skip_connection', out, inp, 1)

    def transformer(name, dim, depth):
        add(name + '.norm', dim)
        add(name + '.proj_in', dim, dim)
        add(name + '.proj_out', dim, dim)
        for i in range(depth):
            p = f'{name}.transformer_blocks.{i}.'
            for j in range(1, 4):
                add(p + f'norm{j}', dim)
            for attn, ctx in [('attn1.', dim), ('attn2.', 2048)]:
                for key in 'qkv':
                    add(p + attn + 'to_' + key, dim, dim if key == 'q' else ctx, bias=False)
                add(p + attn + 'to_out.0', dim, dim)
            add(p + 'ff.net.0.proj', dim * 8, dim)
            add(p + 'ff.net.2', dim, dim * 4)

    add('time_embed.0', 128, 32)
    add('time_embed.2', 128, 128)
    add('label_emb.0.0', 128, 2816)
    add('label_emb.0.2', 128, 128)
    add('input_blocks.0.0', 32, 4, 3)
    ch = 32
    skip = [ch]
    stages = [(32, 0), (64, 2), (128, 10)]
    for level, (out, depth) in enumerate(stages):
        for i in range(2):
            prefix = f'input_blocks.{level * 3 + i + 1}.'
            residual(prefix + '0', ch, out)
            if depth:
                transformer(prefix + '1', out, depth)
            ch = out
            skip.append(ch)
        if level < 2:
            add(f'input_blocks.{level * 3 + 3}.0.op', ch, ch, 3)
            skip.append(ch)
    residual('middle_block.0', ch, ch)
    transformer('middle_block.1', ch, 10)
    residual('middle_block.2', ch, ch)
    for level, (out, depth) in enumerate(reversed(stages)):
        for i in range(3):
            prefix = f'output_blocks.{level * 3 + i}.'
            residual(prefix + '0', ch + skip.pop(), out)
            if depth:
                transformer(prefix + '1', out, depth)
            if i == 2 and level < 2:
                add(prefix + '2.conv', out, out, 3)
            ch = out
    add('out.0', ch)
    add('out.2', 4, ch, 3)
    write_tensors(folder / 'mini.safetensors', weights)
    prefix = 'lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k'
    write_tensors(folder / 'adapter.safetensors', {
        prefix + '.lora_down.weight': (rng.standard_normal((2, 2048)) * .03).astype('<f2'),
        prefix + '.lora_up.weight': (rng.standard_normal((64, 2)) * .03).astype('<f2')})


GRAPH = """# version: 0.0.0
fn main() {
    pos = tensor::randn_like(tensor::zeros([2048, 8, 1]), rng = make_rng("cpu", seed = 41))
    neg = tensor::randn_like(tensor::zeros([2048, NEG, 1]), rng = make_rng("cpu", seed = 42))
    vec = tensor::zeros([2816, 1])
    model0 = load_unet("mini.safetensors", family = "sdxl")
    ADAPTER
    p = predictor(model0, {crossattn = pos, vector = vec})
    n = predictor(model0, {crossattn = neg, vector = vec})
    guided = cfg(p, n, scale = 4)
    base = tensor::full([8,8,4,1], 0.25)
    sigmas = tensor::vector([1.0,0.8,0.6,0.4,0.2,0.0], dtype = "f32")
    result = sample(base, sigmas, predict = guided, method = "euler", rng = make_rng("cpu", seed = 20))
    return {result = result}
}
"""


def verify(cli, folder, benchmark=False):
    fixture(folder)
    def run(program, enabled, batch, attention='flash'):
        # DGL's explicit model loader controls its own attention mode.
        program = program.replace('family = "sdxl"', f'family = "sdxl", attn_type = "{attention}"')
        (folder / 'test.dgl').write_text(program, encoding='utf-8')
        dest = folder / ('on.npy' if enabled else 'off.npy')
        dest.unlink(missing_ok=True)
        result = subprocess.run([cli, '-M', 'dgl', '--script', 'test.dgl', '-t', '4',
                                 '--batched-cfg', batch, '--tensor', 'result', dest.name, '--verbose',
                                 '--attn-type', attention],
                                cwd=folder, env=dict(os.environ, FOOOCUS_CPP_KV=str(int(enabled))),
                                capture_output=True, timeout=160)
        log = (result.stdout + result.stderr).decode('utf8', errors='replace')
        if result.returncode or not dest.exists():
            raise RuntimeError(log[-2800:])
        hits = re.findall(r'Forward KV hit: slot=(\d+), projections=(\d+)', log)
        values = np.load(dest, allow_pickle=False)
        assert np.isfinite(values).all() and np.any(values != .25)
        stored = {int(i): int(n) for i, n in re.findall(r'Forward KV store: slot=(\d+), tokens=(\d+)', log)}
        skipped = re.findall(r'Forward KV skip: tokens=(\d+), reason=(\w+)', log)
        if not enabled or attention == 'off':
            assert not hits and not stored and not skipped
        assert all(count == '140' and int(i) in stored for i, count in hits), hits
        if benchmark:
            timing = re.search(r'sample completed in ([0-9.]+) (ms|s)\b', log)
            assert timing
            print(f'cache={enabled} hits={len(hits)} sampling={timing[1]} {timing[2]}', flush=True)
        return values, hits, stored, skipped

    if benchmark:
        levels = ', '.join(f'{(30-i)/30:.9f}' for i in range(31))
        graph = GRAPH.replace('NEG', '385').replace('2048, 8, 1', '2048, 154, 1').replace('ADAPTER', '')
        graph = graph.replace('method = "euler"', 'method = "dpm++2m_sde_bt"')
        graph = graph.replace('1.0,0.8,0.6,0.4,0.2,0.0', levels)
        first = None
        for enabled in (False, True, True, False):
            values, hits, stored, skipped = run(graph, enabled, 'on')
            if first is None:
                first = values
            np.testing.assert_array_equal(values, first)
            if enabled:
                assert sorted(stored.values()) == [154, 385] and not skipped
                assert hits.count(('0', '140')) == hits.count(('1', '140')) == 29
        return

    reference = None
    for tokens, batch, lora in [(8, 'off', False), (8, 'on', False), (12, 'on', False), (12, 'on', True)]:
        program = GRAPH.replace('NEG', str(tokens))
        if lora:
            program = program.replace('predictor(model0,', 'predictor(adapted,')
            program = program.replace('ADAPTER', 'adapted = apply_lora(model0, load_lora("adapter.safetensors"), weight = 1.0)')
        else:
            program = program.replace('ADAPTER', '')
        original = run(program, False, batch)[0]
        cached, hits, stored, skipped = run(program, True, batch)
        assert not skipped
        assert sorted(stored.values()) == ([16] if batch == 'on' and tokens == 8 else [8, tokens])
        np.testing.assert_array_equal(original, cached)
        if lora:
            assert np.any(reference != cached), 'adapter did not affect the output'
        reference = cached
        print(f'tokens=8/{tokens} batch={batch} LoRA={lora}: identical, {len(hits)} hits', flush=True)
        assert len(hits) == (4 if batch == 'on' and tokens == 8 else 8), hits

    # Two steps suffice to check both context orders and the budget boundary.
    for pos, neg, attention in [(154, 385, 'flash'), (385, 154, 'flash'), (385, 385, 'flash'),
                                (385, 386, 'flash'), (771, 8, 'flash'), (8, 12, 'off')]:
        program = GRAPH.replace('2048, 8, 1', f'2048, {pos}, 1').replace('NEG', str(neg))
        program = program.replace('ADAPTER', '').replace('1.0,0.8,0.6,0.4,0.2,0.0', '1.0,0.5,0.0')
        original = run(program, False, 'off', attention)[0]
        cached, hits, stored, skipped = run(program, True, 'off', attention)
        np.testing.assert_array_equal(original, cached)
        if attention == 'flash':
            if pos + neg <= 770:
                assert sorted(stored.values()) == sorted([pos, neg]) and not skipped
                assert sorted(hits) == [('0', '140'), ('1', '140')]
            else:
                assert len(stored) == 1 and hits == [('0', '140')]
                assert skipped and all(reason == 'budget' and int(n) + stored[0] == pos + neg
                                       for n, reason in skipped)
        print(f'tokens={pos}/{neg} attention={attention}: identical, {len(hits)} hits', flush=True)

    same = GRAPH.replace('NEG', '8').replace('ADAPTER', '').replace('seed = 42', 'seed = 41')
    original = run(same, False, 'off')[0]
    cached, hits, stored, skipped = run(same, True, 'off')
    np.testing.assert_array_equal(original, cached)
    assert stored == {0: 8} and not skipped and hits == [('0', '140')] * 9
    print('identical contexts: one slot shared', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli', type=Path)
    parser.add_argument('--benchmark', action='store_true', help='Compare four 30-step CPU runs on the reduced network.')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        verify(args.cli.resolve(), Path(name), args.benchmark)
