"""Convert trusted PyTorch state dictionaries with the restricted weights-only loader."""
import os
import sys
import tempfile
import zipfile
from pathlib import Path

PICKLE_SUFFIXES = ('.ckpt', '.pt', '.pth', '.bin')


def prepare(data):
    """Unwrap a state_dict and keep only contiguous tensors (duck-typed for tests)."""
    if isinstance(data, dict):
        inner = data.get('state_dict')
        if isinstance(inner, dict):
            data = inner
    cleaned = {}
    storage = set()
    if not isinstance(data, dict):
        return cleaned
    for key, value in data.items():
        if hasattr(value, 'detach'):
            value = value.detach()
        if hasattr(value, 'clone') and hasattr(value, 'contiguous'):
            value = value.contiguous()
            # Safetensors cannot represent tied weights. Only duplicate shared storage.
            pointer = value.untyped_storage().data_ptr()
            if pointer and pointer in storage:
                value = value.clone()
            storage.add(pointer)
            if str(key) in cleaned:
                raise ValueError('Duplicate tensor name.')
            cleaned[str(key)] = value
    return cleaned


def main(argv) -> int:
    if len(argv) != 2:
        print('Usage: python convert_ckpt_standalone.py "model.ckpt"')
        return 2
    source = Path(argv[1])
    if source.suffix.lower() not in PICKLE_SUFFIXES and source.suffix.lower() != '.safetensors':
        print(f"'{source.name}' is not a .ckpt, .pt, .pth or .bin file.")
        return 2
    if not source.is_file():
        print(f'File not found: {source}')
        return 1
    if source.suffix.lower() == '.safetensors':
        print('Already in safetensors format. Nothing to convert.')
        return 0
    target = source.with_suffix('.safetensors')
    if target.exists() or target.is_symlink():
        print(f'Output already exists: {target}. Nothing was overwritten.')
        return 1
    try:
        import torch
        from safetensors.torch import save_file
        print(f'Loading {source.name} with weights_only=True ...')
        # Modern PyTorch archives support demand paging. Legacy pickles need the regular reader.
        options = {}
        if zipfile.is_zipfile(source):
            import inspect
            if 'mmap' in inspect.signature(torch.load).parameters:
                options['mmap'] = True
        try:
            data = torch.load(str(source), map_location='cpu', weights_only=True, **options)
        except RuntimeError as error:
            # Some legacy ZIP pickles reject demand paging even on newer torch.
            if not options.get('mmap') or 'mmap' not in str(error).lower():
                raise
            data = torch.load(str(source), map_location='cpu', weights_only=True)
        cleaned = prepare(data)
        del data
        if not cleaned:
            raise ValueError('No tensors found in the checkpoint.')
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / 'converted.tmp'
            save_file(cleaned, str(staged))
            if os.name == 'nt':
                os.rename(staged, target)
            else:
                os.link(staged, target)
    except Exception as error:
        print(f'Conversion failed: {error}')
        return 1
    print(f'Saved {target}. Refresh All Files in Fooocus.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
