"""Compare fine texture between two same-size images, e.g. Fooocus Classic vs CPP.

Same-seed images from different backends are not pixel-aligned, so this tool
compares texture statistics instead of pixel differences. It reports the
high-pass energy (fine texture), edge strength, local contrast and the
high-frequency coherence per tile, and lists the tiles where the candidate
carries less fine texture than the reference. Coherence separates structured
detail such as pores from incoherent grain: noise scores near zero.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def luma(image):
    pixels = np.asarray(image.convert('RGB'), dtype=np.float32)
    return pixels @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def high_pass(gray):
    padded = np.pad(gray, 1, mode='reflect')
    box = sum(padded[dy:dy + gray.shape[0], dx:dx + gray.shape[1]]
              for dy in range(3) for dx in range(3)) / 9.0
    return gray - box


def gradient(gray):
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return gx + gy


def measure(gray, size):
    """Per-tile texture, edge, contrast and coherence statistics."""
    hp = high_pass(gray)
    grad = gradient(gray)
    height, width = gray.shape
    result = {}
    for top in range(0, height - size + 1, size):
        for left in range(0, width - size + 1, size):
            tile_hp = hp[top:top + size, left:left + size]
            energy = float(np.mean(tile_hp * tile_hp))
            horizontal = float(np.mean(tile_hp[:, :-1] * tile_hp[:, 1:]))
            vertical = float(np.mean(tile_hp[:-1, :] * tile_hp[1:, :]))
            result[(top, left)] = {
                'texture': float(np.sqrt(energy)),
                'edge': float(grad[top:top + size, left:left + size].mean()),
                'contrast': float(gray[top:top + size, left:left + size].std()),
                # Lag-1 autocorrelation: structured pores score above grain.
                'coherence': (horizontal + vertical) / (2 * energy + 1e-12),
            }
    return result


def load(path, crop):
    image = Image.open(path)
    if crop is not None:
        left, top, width, height = crop
        bounds = (left, top, left + width, top + height)
        if min(bounds) < 0 or bounds[2] > image.width or bounds[3] > image.height:
            raise SystemExit(f'{path}: crop {crop} is outside the {image.width}x{image.height} image.')
        image = image.crop(bounds)
    return image


def compare_details(reference_path, candidate_path, *, tile=128, crop=None, count=10):
    """Return the per-tile report and print a summary."""
    reference, candidate = load(reference_path, crop), load(candidate_path, crop)
    if reference.size != candidate.size:
        raise SystemExit(f'Image sizes differ: {reference.size} vs {candidate.size}. '
                         'Use the same resolution, or --crop on both.')
    ref_tiles, cand_tiles = measure(luma(reference), tile), measure(luma(candidate), tile)
    print(f'Reference:  {Path(reference_path).name} {reference.size[0]}x{reference.size[1]}')
    print(f'Candidate:  {Path(candidate_path).name} {candidate.size[0]}x{candidate.size[1]}'
          + (f'  crop {crop}' if crop else ''))

    def overall(tiles):
        return {key: float(np.median([tile[key] for tile in tiles.values()])) for key in
                ('texture', 'edge', 'contrast', 'coherence')}

    ref_all, cand_all = overall(ref_tiles), overall(cand_tiles)
    share = cand_all['texture'] / ref_all['texture'] if ref_all['texture'] > 1e-9 else float('nan')
    print(f"Texture RMS median:  {ref_all['texture']:.2f} vs {cand_all['texture']:.2f}"
          f'  (candidate carries {100 * share:.0f}% of the reference)')
    print(f"Edge energy median:  {ref_all['edge']:.2f} vs {cand_all['edge']:.2f}"
          f"   coherence median: {ref_all['coherence']:.2f} vs {cand_all['coherence']:.2f}")

    deficits = []
    for position, ref_tile in ref_tiles.items():
        cand_tile = cand_tiles[position]
        if ref_tile['texture'] > 1e-6:
            ratio = cand_tile['texture'] / ref_tile['texture']
            if ratio < 1:
                deficits.append((ratio, position, ref_tile, cand_tile))
    deficits.sort()
    if not deficits:
        print('No texture deficit: the candidate matches or exceeds the reference in every tile.')
    else:
        print(f'Tiles with the largest texture deficit (top {min(count, len(deficits))} of {len(deficits)}):')
        for ratio, (top, left), ref_tile, cand_tile in deficits[:count]:
            print(f'  x {left}..{left + tile}, y {top}..{top + tile}: texture '
                  f"{cand_tile['texture']:.2f} vs {ref_tile['texture']:.2f} ({ratio:.2f}), "
                  f"coherence {cand_tile['coherence']:.2f} vs {ref_tile['coherence']:.2f}")
    return ref_tiles, cand_tiles


def main():
    parser = argparse.ArgumentParser(description='Compare fine texture between two same-size images.')
    parser.add_argument('reference', type=Path, help='Reference image, e.g. Fooocus Classic.')
    parser.add_argument('candidate', type=Path, help='Candidate image, e.g. a CPP variant.')
    parser.add_argument('--tile', type=int, default=128, help='Tile size in pixels (default 128).')
    parser.add_argument('--crop', type=str, default=None, help='Restrict both images: x,y,width,height.')
    parser.add_argument('--top', type=int, default=10, help='How many deficit tiles to list.')
    args = parser.parse_args()
    crop = None
    if args.crop is not None:
        try:
            crop = tuple(int(value) for value in args.crop.split(','))
        except ValueError:
            raise SystemExit('--crop expects four numbers: x,y,width,height')
        if len(crop) != 4:
            raise SystemExit('--crop expects four numbers: x,y,width,height')
    if args.tile < 16:
        raise SystemExit('--tile must be at least 16 pixels.')
    compare_details(args.reference, args.candidate, tile=args.tile, crop=crop, count=args.top)


if __name__ == '__main__':
    main()
