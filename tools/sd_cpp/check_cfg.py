"""Compare sd-cli's CFG token alignment with native Fooocus, without model weights."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ldm_patched.modules.conds import CONDCrossAttn
from modules.sd_cpp_sdxl import MATCH_TOKENS


def check(cli, directory):
    lines = ['# version: 0.0.0', MATCH_TOKENS, 'fn main() {']
    inputs = {}
    for chunks in range(1, 7):
        size = chunks * 77
        x = torch.arange(size * 4, dtype=torch.float32).reshape(1, size, 4)
        inputs[chunks] = CONDCrossAttn(x)
        np.save(directory / f'{chunks}.npy', x.numpy())
        lines.append(f'c{chunks} = {{crossattn = tensor::load("{chunks}.npy"), vector = tensor::zeros([1])}}')

    expected = {}
    for i, a in inputs.items():
        for j, b in inputs.items():
            path = f'{i}-{j}.npy'
            expected[path] = a.concat([b])[:1] if a.can_concat(b) else a.cond
            lines.append(f'pair{i}_{j} = match_tokens(c{i}, tensor::shape(c{j}.crossattn)[1])')
            lines.append(f'tensor::save("{path}", pair{i}_{j}.crossattn)')
    lines.extend(['return c1.vector', '}'])
    (directory / 'test.dgl').write_text('\n'.join(lines), encoding='utf-8')
    subprocess.run([cli, '-M', 'dgl', '--script', 'test.dgl', '--backend', 'cpu'],
                   cwd=directory, timeout=90, check=True)
    for path, tensor in expected.items():
        np.testing.assert_array_equal(np.load(directory / path), tensor.numpy(), err_msg=path)
    print(f'{len(expected)} token length pairs match native Fooocus.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.cli.resolve(strict=True), Path(temp))
