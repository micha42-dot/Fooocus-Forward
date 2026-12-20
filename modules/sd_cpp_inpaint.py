"""Bridge local Fooocus weights to the extended SDXL CLI without copying a checkpoint."""
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from modules.sd_cpp import BackendError


PATCHES = {'v1': 'inpaint.fooocus.patch', 'v2.5': 'inpaint_v25.fooocus.patch',
           'v2.6': 'inpaint_v26.fooocus.patch'}


def _storage_offsets(path):
    # The central directory omits the alignment padding of each local ZIP header.
    offsets = {}
    with ZipFile(path) as archive, path.open('rb') as raw:
        for record in archive.infolist():
            if '/data/' not in record.filename:
                continue
            if record.compress_type != ZIP_STORED or record.flag_bits & 1:
                raise ValueError('Expected uncompressed PyTorch storage')
            raw.seek(record.header_offset)
            header = raw.read(30)
            if header[:4] != b'PK\x03\x04':
                raise ValueError('Bad storage header')
            start = raw.tell() + sum(struct.unpack_from('<HH', header, 26))
            offsets[start] = record.file_size
    return offsets


def patch_index(path):
    """Match CPU mmap storage positions to the ZIP records, checking every offset and length."""
    import torch

    offsets = _storage_offsets(path)
    # Older PyTorch builds require a string filename specifically for mmap.
    state = torch.load(str(path), weights_only=True, map_location='cpu', mmap=True)
    if not isinstance(state, dict) or not state or not offsets:
        raise ValueError('Missing Fooocus weights')
    # All tensors in an mmap load share the same file mapping. Subtract the address
    # of its first storage. Only file offsets are written to the private index.
    origin = min(t.data_ptr() for values in state.values() for t in values) - min(offsets)

    def locate(t):
        pos = t.data_ptr() - origin
        if not t.is_contiguous() or offsets.get(pos) != t.numel() * t.element_size():
            raise ValueError('Invalid or non-contiguous Fooocus tensor')
        return pos

    weights = {}
    for key, (q, low, high) in state.items():
        key = key.removeprefix('model.')
        if not key.startswith('diffusion_model.') or key in weights or q.ndim not in (1, 2, 4):
            raise ValueError('Unexpected patch layer')
        shape = list(q.shape)
        shape[int(q.ndim > 1)] = 1
        if (q.dtype not in (torch.float32, torch.uint8) or low.dtype != torch.float16
                or high.dtype != torch.float16 or list(low.shape) != shape or list(high.shape) != shape):
            raise ValueError(f'Unexpected quantization for {key}')
        weights[key] = dict(data=locate(q), low=locate(low), high=locate(high),
                            shape=list(q.shape), float=q.dtype == torch.float32)
    return dict(file=str(path.resolve()), size=path.stat().st_size, weights=weights)


@dataclass(frozen=True)
class Inpaint:
    mode: str
    head: Path | None = None
    patch: Path | None = None

    @classmethod
    def resolve(cls, folder, engine, disable_initial, *, synthetic_refiner=True):
        if engine == 'None':
            return cls('empty' if disable_initial else 'detail')
        if engine not in PATCHES:
            raise BackendError('Choose an installed Fooocus inpaint engine.')
        root = Path(folder)
        head, patch = root / 'fooocus_inpaint_head.pth', root / PATCHES[engine]
        for path in (head, patch):
            if not path.is_file():
                raise BackendError(f'Missing local Fooocus file: {path}. Check the inpaint folder or select engine None.')
        if synthetic_refiner:
            return cls('modify' if disable_initial else 'edit', head, patch)
        return cls('replace' if disable_initial else 'enhance', head, patch)

    def prepare(self, directory):
        if self.patch is None:
            return
        import torch
        try:
            head = torch.load(self.head, weights_only=True, map_location='cpu')['head']
            if tuple(head.shape) != (320, 5, 3, 3) or not torch.isfinite(head).all():
                raise ValueError('Invalid inpaint head')
            head.detach().float().numpy().astype('<f4', copy=False).tofile(directory / 'fooocus.head')
            # The companion needs the same checked ZIP offsets for every side,
            # tile and batch member. Never cache the tensors or their mapping.
            from modules.model_signature import inspect_header
            index = inspect_header(self.patch.resolve(), _serialized_index)
            (directory / 'fooocus.index').write_bytes(index)
        except Exception as exc:
            raise BackendError(f'Cannot prepare local Fooocus weights ({self.patch.name}): {exc}') from exc


def _serialized_index(path):
    return json.dumps(patch_index(path), separators=(',', ':')).encode('utf-8')


def _side_crops(shape, padding):
    """Keep each edge intact and give it an equal width of real source pixels."""
    h, w = shape
    if h * w < (3 * 1024) ** 2 or (any(padding[0]) and any(padding[1])):
        return
    axis = 0 if any(padding[0]) else 1
    length = shape[axis]
    for reverse, edge in enumerate(padding[axis]):
        if not edge:
            continue
        # A half-width mask lands on a complete latent cell after alignment
        # to 64 pixels. Opposite sides never share a generated pixel.
        span = 2 * edge
        across = shape[1 - axis]
        if not 1 / 16 <= span / across <= 16:
            return
        offset = length - span if reverse else 0
        crop = [slice(0, h), slice(0, w)]
        crop[axis] = slice(offset, offset + span)
        margins = [(0, 0), (0, 0)]
        margins[axis] = (0, edge) if reverse else (edge, 0)
        yield tuple(crop), tuple(margins)


def prepare_edit(image, mask, directions, strength, field, disable_initial, engine, config, warn,
                 *, synthetic_refiner=True):
    from modules.sd_cpp_images import Edit

    if not 0 < strength <= 1 or not 0 <= field <= 1:
        raise BackendError('Check the inpaint strength and field.')
    settings = Inpaint.resolve(config.path_inpaint, engine, disable_initial, synthetic_refiner=synthetic_refiner)
    padding = marked = None
    if directions:
        h, w = image.shape[:2]
        padding = tuple(tuple(int(n * .3) if side in directions else 0 for side in sides)
                        for n, sides in ((h, ('top', 'bottom')), (w, ('left', 'right'))))
        borders = [depth for pair in padding for depth in pair if depth]
        if not borders:
            raise BackendError('Select an outpaint direction and provide an image large enough to extend.')
        if (mask > 127).any():
            marked = np.pad(mask > 127, padding)
        image = np.pad(image, (*padding, (0, 0)), mode='edge')
        mask = np.pad(mask, padding, mode='constant', constant_values=255)
    if not (mask > 127).any():
        raise BackendError('Paint or upload a mask, or select an outpaint direction.')

    if padding and marked is None and strength >= .5:
        sides = tuple((crop, _prepare_canvas(image[crop], mask[crop], margins, None, strength, 1.,
                                             settings, config, warn))
                      for crop, margins in _side_crops(mask.shape, padding))
        if sides:
            h, w = mask.shape
            return Edit('Outpaint', image, strength, mask, image, (0, h, 0, w), padding=padding,
                        fooocus=settings, outpaint_sides=sides, tiled=True)
    return _prepare_canvas(image, mask, padding, marked, strength, field, settings, config, warn)


def _prepare_canvas(image, mask, padding, marked, strength, field, settings, config, warn):
    from modules.inpaint_worker import InpaintWorker
    from modules.sd_cpp_images import Edit, _align, _resize

    from modules.sd_cpp_downloads import installed_upscaler

    def local_upscale(crop):
        model = installed_upscaler(config.path_upscale_models)
        if model is not None and min(crop.shape[:2]) >= 64:
            from modules.upscaler import perform_upscale
            return perform_upscale(crop, model_filename=str(model))
        warn('Using local Lanczos resize for a small inpaint area.')
        return _resize(crop, 1024)

    worker = InpaintWorker(image, mask, use_fill=strength > .99, k=field, upscale=local_upscale,
                           resize=lambda pixels, size: _align(_resize(pixels, size)))
    detail_upscale = None
    overlap = 0
    if padding:
        borders = [depth for pair in padding for depth in pair if depth]
        a, b, c, d = worker.interested_area
        # Limit the color samples to real context even with a small respective field.
        context = min(b - a - sum(padding[0]), d - c - sum(padding[1]))
        height, width = worker.interested_fill.shape[:2]
        scale = min((b - a) / height, (d - c) / width)
        # A cast spanning two latent cells can be much wider than the
        # worker's 32 px alpha ramp after resizing to the source resolution.
        profile = max(32, min(96, round(16 * scale)))
        overlap = min(profile, min(borders), context)
        if scale >= 2:
            model = installed_upscaler(config.path_upscale_models)
            if model is not None:
                def detail_upscale(pixels):
                    try:
                        from modules.upscaler import perform_upscale
                        return perform_upscale(pixels, model_filename=str(model))
                    except (OSError, RuntimeError) as exc:
                        warn(f'Outpaint upscaling failed. Using Lanczos instead. {exc}')
                        return pixels
            else:
                warn('Local Fooocus upscaler missing. Using Lanczos for the outpaint extension.')
    return Edit('Outpaint' if padding else 'Inpaint', worker.interested_fill, strength,
                worker.interested_mask, image, worker.interested_area, fooocus=settings, worker=worker,
                padding=padding, marked=marked, overlap=overlap, detail_upscale=detail_upscale)
