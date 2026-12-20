"""Local pixel operations shared by sd-cli image jobs. Only diffusion runs in the CLI."""

from dataclasses import dataclass, replace
import math
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from modules import constants, flags, tiled_upscale as tiles
from modules.sd_cpp import BackendError, Cancelled, FLUX_BACKENDS, KREA_TURBO, MASK_REFERENCE_BACKENDS
from modules.util import HWC3, get_image_shape_ceil, get_shape_ceil, resample_image, set_image_shape_ceil


def _resize(image, size):
    height, width = image.shape[:2]
    if min(height, width) == 0 or max(height, width) > 16 * min(height, width):
        raise BackendError('Use an image or mask crop with an aspect ratio between 1:16 and 16:1.')
    if min(height, width) < 64:
        # A tiny selection can otherwise round to zero on Fooocus' first resize pass.
        scale = size / math.sqrt(height * width)
        w, h = (max(1, round(n * scale / 64)) * 64 for n in (width, height))
        return resample_image(image, w, h)
    return set_image_shape_ceil(image, size)


def _align(image):
    height, width = image.shape[:2]
    # Some SDXL UNets also need even dimensions after three latent downsamplings.
    h, w = (max(64, round(n / 64) * 64) for n in (height, width))
    if max(h, w) > 4096:
        raise BackendError('The working image is too large for sd-cli. Try Tiled Detail or a smaller input.')
    return image if (h, w) == (height, width) else resample_image(image, w, h)


def _smoothstep(t):
    return t * t * (3 - 2 * t)


def _common_cast(samples):
    """Keep only a consistent RGB offset. Large changes can be new subject matter."""
    median = np.median(samples, axis=0)
    spread = np.median(np.abs(samples - median), axis=0)
    confidence = _smoothstep(np.clip((64 - np.abs(median)) / 32, 0, 1))
    return confidence * np.clip(median, -32, 32) / (1 + (spread / 10) ** 2)


def _level_outer_step(view, edge, start, end, overlap):
    """Correct a long chromatic step *inside* the generated area, away from the join."""
    radius = max(3, round(edge / 140))
    limit = edge // 2
    if limit <= 3 * overlap + 4 * radius or end - start < 128:
        return
    # Measure changes at a common distance along the entire side. Local objects,
    # ordinary texture and gradients should not trigger a frame-wide correction.
    strip = view[edge - limit:edge, start:end][::-1]
    profile = cv2.resize(strip, (128, limit), interpolation=cv2.INTER_AREA).astype(np.float32)
    differences = profile[2 * radius:] - profile[:-2 * radius]
    scores = np.median(np.linalg.norm(differences, axis=2), axis=1)
    peak = int(np.argmax(scores))
    if peak < 3 * overlap or scores[peak] < max(9., 4 * np.median(scores)):
        return
    change = differences[peak]
    chroma = change - change.mean(axis=1, keepdims=True)
    if np.linalg.norm(np.median(chroma, axis=0)) < 5:
        return

    # Follow the measured transition over its actual width. Keep the fine detail
    # and limit corrections at structural breaks such as roofs and windows.
    low, high = peak, peak + 2 * radius
    transition = profile[low:high + 1] - profile[low]
    transition = cv2.GaussianBlur(transition, (0, 1), sigmaX=1.5)
    transition = cv2.resize(transition, (end - start, len(transition)), interpolation=cv2.INTER_LINEAR)
    np.clip(transition, -40, 40, out=transition)
    common = np.median(transition[-1], axis=0)
    # Continue the correction smoothly into shared corners.
    right = view.shape[1] - end
    lateral = np.ones((view.shape[1], 1), np.float32)
    if start:
        lateral[:start, 0] = _smoothstep(np.arange(start, dtype=np.float32) / start)
    if right:
        lateral[-right:, 0] = _smoothstep(np.arange(right, dtype=np.float32)[::-1] / right)
    transition = np.pad(transition, ((0, 0), (start, right), (0, 0)), mode='edge')
    transition *= lateral
    band = view[:edge][::-1]
    band[low:high + 1] = cv2.subtract(band[low:high + 1], transition, dtype=cv2.CV_8U)
    # Fade local variations toward the robust common color offset.
    for first in range(high + 1, edge, 64):
        last = min(first + 64, edge)
        t = _smoothstep((np.arange(first, last, dtype=np.float32) - high) / (edge - high))
        correction = transition[-1] + t[:, None, None] * (common * lateral - transition[-1])
        band[first:last] = cv2.subtract(band[first:last], correction, dtype=cv2.CV_8U)


def _edge_shifts(rendered, original, marked, edge, start, end, overlap, context):
    """Measure the color transition on both sides, excluding brush strokes."""
    width = end - start
    depth = min(edge, 3 * overlap, context)
    reference = original[edge:edge + depth, start:end].astype(np.float32)
    extension = rendered[edge - depth:edge, start:end][::-1]
    gap = reference - extension
    inner = reference[:overlap] - rendered[edge:edge + overlap, start:end]

    # Opposite rows are 1, 3, 5 ... pixels apart. Estimate the natural color
    # gradient away from the join so a continuous sky retains its lighting.
    # Include two extra rows for the median filter at the end of the band.
    outer = gap[:overlap + 2].copy()
    if depth >= 3 * overlap:
        slope = (gap[2 * overlap:] - gap[overlap:2 * overlap]).mean(axis=0) / overlap
        distances = np.arange(len(outer), dtype=np.float32) + .5
        outer -= distances[:, None, None] * slope

    valid = np.ones(width, dtype=bool)
    if marked is not None:
        valid = ~marked[edge:edge + depth, start:end].any(axis=0)
    # Smooth corrections separately on each side so a sharp color jump is retained
    # in the estimate. A single line of texture should not tint a whole extension.
    for band in (inner, outer):
        band[:, ~valid] = 0
        filtered = cv2.medianBlur(band, 5)
        filtered = cv2.GaussianBlur(filtered, (0, 1), sigmaX=max(2., overlap * .5))
        # Preserve the measured boundary value even when the cast changes gradually.
        sigma = max(.6, overlap * .12)
        smooth = cv2.GaussianBlur(filtered, (1, 0), sigmaX=0, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        weight = np.minimum(np.arange(len(band), dtype=np.float32) / (2 * sigma), 1)
        band[:] = filtered + (smooth - filtered) * weight[:, None, None]
    outer = outer[:overlap]

    # Only a consistent cast across the edge should affect the entire extension.
    cast = np.zeros(3, dtype=np.float32)
    if valid.sum() >= width / 2:
        samples = outer[overlap // 2:, valid].mean(axis=0)
        cast = _common_cast(samples)
    shifts = np.concatenate((outer[::-1], inner))
    return np.clip(shifts, -48, 48), cast


def _match_outpaint_edges(rendered, original, marked, padding, overlap, *, companion=False):
    if overlap < 1:
        return

    def fade_length(size):
        if companion:
            size = min(size, 6 * overlap)
        return max(1, size - overlap)

    (top, bottom), (left, right) = padding
    # Measure all four profiles before changing any pixels shared by two edges.
    edges = []
    for turns, depth, before, after in ((0, top, left, right), (2, bottom, right, left),
                                       (1, right, top, bottom), (3, left, bottom, top)):
        if depth:
            view = np.rot90(rendered, turns)
            mask = np.rot90(marked, turns) if marked is not None else None
            end = view.shape[1] - after
            if not companion:
                _level_outer_step(view, depth, before, end, overlap)
            context = view.shape[0] - sum(padding[turns % 2])
            shifts, cast = _edge_shifts(view, np.rot90(original, turns), mask, depth, before, end, overlap, context)
            if companion:
                # The companion generates directly up to the join. A new object
                # can start here too. Don't drag its color along the entire side.
                shifts = np.clip(shifts, -20, 20)
                cast = np.clip(cast, -12, 12)
            edges.append((view, mask, shifts, cast, depth, before, end))

    for view, mask, shifts, cast, depth, start, end in edges:
        left = start
        right = view.shape[1] - end
        # Signed distance from the adjacent side. The two weights at a corner
        # sum to one, including where both extensions meet outside the original.
        x = np.arange(-left, end - start + right, dtype=np.float32)
        side = np.full_like(x, overlap)
        side_fade = np.zeros_like(x)
        if left:
            side = np.minimum(side, x)
            side_fade[:left] = (-x[:left] - overlap) / fade_length(left)
        if right:
            side = np.minimum(side, end - start - 1 - x)
            side_fade[-right:] = (-side[-right:] - overlap) / fade_length(right)
        shifts = np.pad(shifts, ((0, 0), (left, right), (0, 0)), mode='edge')
        # Bound temporary buffers for large canvases. Local differences gradually
        # give way to the common cast instead of returning to the uncorrected RGB.
        for first in range(0, depth + overlap, 64):
            last = min(first + 64, depth + overlap)
            y = np.arange(first - depth, last - depth, dtype=np.float32)[:, None]
            weight = (overlap - y) / (2 * overlap - y - side)
            if mask is not None:
                weight[mask[first:last] > 0] = 0
            distance = np.minimum(y, side)
            progress = (-y - overlap) / fade_length(depth)
            fade = _smoothstep(np.clip(np.maximum(progress, side_fade), 0, 1))
            indices = np.maximum(distance + overlap, 0).astype(np.int32)
            local = shifts[indices, np.arange(view.shape[1])]
            delta = local + (cast - local) * fade[:, :, None]
            delta *= weight[:, :, None]
            view[first:last] = cv2.add(view[first:last], delta, dtype=cv2.CV_8U)


@dataclass
class Edit:
    mode: str
    image: np.ndarray
    strength: float = 1.
    mask: np.ndarray | None = None
    original: np.ndarray | None = None
    area: tuple | None = None
    alpha: np.ndarray | None = None
    output_shape: tuple | None = None
    upscale: bool = False
    tiled: bool = False
    direct: bool = False
    padding: tuple | None = None
    overlap: int = 0
    marked: np.ndarray | None = None
    regions: tuple = ()
    fooocus: object | None = None
    worker: object | None = None
    detail_upscale: Callable | None = None
    outpaint_sides: tuple = ()
    reference_config: object | None = None
    restoration: tuple = ()

    def request(self, base):
        if self.outpaint_sides:
            return self.outpaint_sides[0][1].request(base)
        pixels = self.image
        if self.regions:
            request = self._region_request(base, self.regions[0])
        else:
            if self.tiled:
                pixels, _, _ = tiles.get_padded_tile(pixels, 0, 0)
            h, w = pixels.shape[:2]
            request = replace(base, width=w, height=h, init_image=pixels, strength=self.strength,
                              mask=self.mask, vae_tiling=(self.upscale or base.vae_tiling) and not self.tiled
                              and self.fooocus is None, fooocus=self.fooocus)
            request = self._apply_reference(request, self.area)
        if request.mask is not None and request.references and (
                request.split_backend in FLUX_BACKENDS or request.split_backend == KREA_TURBO):
            instruction = ('Extend the existing scene beyond its edges. Continue its subjects, lines, lighting '
                           'and perspective naturally into the masked area.' if self.padding is not None else
                           'Edit only the masked area. Match the surrounding scene, lighting and perspective.')
            request = replace(request, prompt='\n'.join(filter(None, (instruction, request.prompt))))
        return request

    def _apply_reference(self, request, area):
        if request.mask is None or request.fooocus or request.ucache:
            return request
        backend = request.split_backend
        if backend == FLUX_BACKENDS[0]:
            from modules.sd_cpp_downloads import FLUX_GREEN_LORA
            if any(path.name.casefold() == FLUX_GREEN_LORA for path, _ in request.loras):
                return self._green_reference(request, area)
        vision = None
        if backend == KREA_TURBO:
            if not (request.loras and self.reference_config):
                return request
            from modules.sd_cpp_split import reference_vision
            try:
                vision = reference_vision(self.reference_config, request.llm)
            except BackendError:
                return request
        if backend in MASK_REFERENCE_BACKENDS:
            return replace(request, references=(self._reference_pixels(request.init_image, area),), vision=vision)
        if backend is None and self.reference_config is not None:
            from modules.sd_cpp_ip import masked_reference
            adapter = masked_reference(self.reference_config, request)
            if adapter is not None:
                return replace(request, image_prompts=adapter(self._reference_pixels(request.init_image, area)))
        return request

    def _green_reference(self, request, area):
        """The fal adapter edits a green RGB canvas, then Forward composites its output."""
        pixels = request.init_image.copy()
        if self.padding is None:
            selection = request.mask > 127
        else:
            (top, bottom), (left, right) = self.padding
            height, width = self.original.shape[:2]
            y0, y1, x0, x1 = area
            rows = np.arange(y0, y1)[:, None]
            cols = np.arange(x0, x1)[None, :]
            selection = (rows < top) | (rows >= height - bottom) | (cols < left) | (cols >= width - right)
            if self.marked is not None:
                selection |= self.marked[y0:y1, x0:x1] > 0
            h, w = pixels.shape[:2]
            selection = cv2.resize(selection.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        pixels[selection] = (0, 255, 0)
        instruction = 'Fill the green spaces according to the image'
        prompt = request.prompt if request.prompt.startswith(instruction) else '\n'.join(
            filter(None, (instruction, request.prompt)))
        return replace(request, references=(pixels,), prompt=prompt, init_image=None, mask=None, strength=1.)

    def _reference_pixels(self, pixels, area):
        if self.padding is not None:
            # Give FLUX the real source next to this edit, excluding reflected padding.
            (top, bottom), (left, right) = self.padding
            height, width = self.original.shape[:2]
            y0, y1, x0, x1 = area
            pixels = self.original[max(top, y0):min(height - bottom, y1),
                                   max(left, x0):min(width - right, x1)]
        h, w = pixels.shape[:2]
        scale = min(1., 512 / math.sqrt(h * w), 768 / max(h, w))
        size = tuple(max(16, 16 * round(side * scale / 16)) for side in (w, h))
        reference = pixels if size == (w, h) else resample_image(pixels, *size)
        return reference

    @property
    def tile_count(self):
        if self.outpaint_sides:
            return len(self.outpaint_sides)
        if self.regions:
            return len(self.regions)
        return tiles.get_tiled_detail_tile_count(*self.image.shape[:2]) if self.tiled else 1

    def _region_request(self, base, region):
        y, x, h, w = region
        crop = np.s_[y:y+h, x:x+w]
        pixels, mask = _working_canvas(self.original[crop], self.mask[crop])
        if self.padding is not None:
            _soften_extension(pixels, self.alpha[crop] == 255, self.marked[crop] if self.marked is not None else None)
        height, width = pixels.shape[:2]
        request = replace(base, width=width, height=height, init_image=pixels, mask=mask, strength=self.strength,
                          fooocus=None, vae_tiling=base.vae_tiling)
        return self._apply_reference(request, (y, y+h, x, x+w))

    def _render_regions(self, request, draw, cancelled):
        """Render only tiles that touch the mask, with original context in every crop."""
        height, width = self.original.shape[:2]
        ys = sorted({region[0] for region in self.regions})
        xs = sorted({region[1] for region in self.regions})
        result = self.original.copy()
        weights = np.zeros((height, width), dtype=np.float32)
        for index, region in enumerate(self.regions):
            if cancelled():
                raise Cancelled()
            y, x, h, w = region
            current = request if index == 0 else self._region_request(request, region)
            if index:
                current = replace(current, seed=tiles.get_tile_seed(request.seed, y, x, constants.MAX_SEED))
            output = draw(current, index)
            if cancelled():
                raise Cancelled()
            content = resample_image(output, w, h)
            blend = tiles.make_blend_mask(h, w, y, x, height, width, y_positions=ys, x_positions=xs,
                                          confidence_power=tiles.BLEND_CONFIDENCE_POWER)
            accumulated = weights[y:y+h, x:x+w]
            accumulated += blend
            blend /= accumulated
            crop = result[y:y+h, x:x+w]
            cv2.blendLinear(crop, content, 1 - blend, blend, dst=crop)
        return self._composite(result)

    def finish(self, pixels):
        if self.worker is not None:
            if self.padding is not None:
                return self._finish_outpaint(pixels)
            return self.worker.post_process(pixels)
        if self.area is not None:
            a, b, c, d = self.area
            if self.padding is None:
                # The decoded context lets us measure VAE color drift without using
                # any pixels from the newly painted object as a color reference.
                context = cv2.erode((self.mask == 0).astype(np.uint8), np.ones((17, 17), np.uint8))
                valid = context[::4, ::4] > 0
                if valid.sum() >= 128:
                    differences = self.image[::4, ::4][valid].astype(np.float32) - pixels[::4, ::4][valid]
                    shift = _common_cast(differences)
                    pixels = cv2.add(pixels, tuple(float(v) for v in shift))
            content = resample_image(pixels, d - c, b - a)
            return self._composite(content)
        if self.output_shape and self.output_shape != pixels.shape[:2]:
            return resample_image(pixels, *self.output_shape[::-1])
        return pixels

    def _finish_outpaint(self, pixels):
        if self.detail_upscale is not None:
            pixels = self.detail_upscale(pixels)
        a, b, c, d = self.area
        content = resample_image(pixels, d - c, b - a)
        # A one-sided extension may have only a partial source crop. Use
        # original-resolution coordinates for the edge and the brush mask.
        crop = np.s_[a:b, c:d]
        marked = self.marked[crop] if self.marked is not None else None
        _match_outpaint_edges(content, self.original[crop], marked, self.padding,
                              self.overlap, companion=True)
        if content.shape != self.original.shape:
            canvas = self.original.copy()
            canvas[crop] = content
            content = canvas
        return self.worker.color_correction(content)

    def _composite(self, content):
        a, b, c, d = self.area
        if self.padding is not None:
            _match_outpaint_edges(content, self.original, self.marked, self.padding, self.overlap)
        result = self.original.copy()
        crop = result[a:b, c:d]
        crop[:] = Image.composite(Image.fromarray(content), Image.fromarray(crop), Image.fromarray(self.alpha))
        return result

    def render_tiles(self, request, draw, cancelled):
        if self.outpaint_sides:
            return self._render_outpaint_sides(request, draw, cancelled)
        if self.regions:
            return self._render_regions(request, draw, cancelled)
        height, width = self.image.shape[:2]
        ys, xs = tiles.get_tile_positions(height), tiles.get_tile_positions(width)
        accumulator = np.zeros(self.image.shape, np.float32)
        weights = np.zeros((height, width, 1), np.float32)
        for row, y in enumerate(ys):
            for col, x in enumerate(xs):
                if cancelled():
                    raise Cancelled()
                tile, h, w = tiles.get_padded_tile(self.image, y, x)
                seed = tiles.get_tile_seed(request.seed, y, x, constants.MAX_SEED)
                output = draw(replace(request, seed=seed, init_image=tile), row * len(xs) + col)
                detail = tiles.anchor_tile_low_frequency(output, tile)[:h, :w]
                blend = tiles.make_blend_mask(h, w, y, x, height, width, y_positions=ys, x_positions=xs,
                                              confidence_power=tiles.BLEND_CONFIDENCE_POWER)[:, :, None]
                accumulator[y:y+h, x:x+w] += detail * blend
                weights[y:y+h, x:x+w] += blend
        return tiles.finish_tile_blend(accumulator, weights)

    def _render_outpaint_sides(self, request, draw, cancelled):
        """Generate each side from its own source crop, never from a previous prediction."""
        result = self.original.copy()
        for index, (crop, edit) in enumerate(self.outpaint_sides):
            if cancelled():
                raise Cancelled()
            current = request
            if index:
                y, x = crop
                seed = tiles.get_tile_seed(request.seed, y.start, x.start, constants.MAX_SEED)
                current = edit.request(replace(request, seed=seed))
            output = draw(current, index)
            if cancelled():
                raise Cancelled()
            result[crop] = edit.finish(output)
        return result


def _working_canvas(image, selection):
    crop = _align(_resize(image, 1024))
    if np.shares_memory(crop, image):
        crop = crop.copy()
    height, width = crop.shape[:2]
    # Keep thin strokes when downsampling. The compositing mask uses the original size.
    mask = cv2.resize(selection.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    return crop, (mask > 0).astype(np.uint8) * 255


def _outpaint_regions(selection, padding):
    height, width = selection.shape
    if height * width <= 2048 ** 2:
        return ()
    # Keep an extension and its source together even on a very wide panorama.
    border = max(max(pair) for pair in padding)
    size = max(1536, math.ceil(1.6 * border / 64) * 64)
    ys = tiles.get_tile_positions(height, size, size // 4)
    xs = tiles.get_tile_positions(width, size, size // 4)
    h, w = min(size, height), min(size, width)
    return tuple((y, x, h, w) for y in ys for x in xs if selection[y:y+h, x:x+w].any())


def _soften_extension(pixels, extension, marked=None):
    height, width = pixels.shape[:2]
    if marked is not None:
        extension = extension & (marked == 0)
    work_extension = cv2.resize(extension.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    distance = cv2.distanceTransform(work_extension, cv2.DIST_L2, 3)
    blur_weight = np.clip(distance / 48, 0, 1)
    blurred = cv2.GaussianBlur(pixels, (0, 0), sigmaX=2)
    cv2.blendLinear(pixels, blurred, 1 - blur_weight, blur_weight, dst=pixels)


def _feather_selection(selection):
    distance = cv2.distanceTransform(selection, cv2.DIST_L2, 3)
    # Keep even a one-pixel selection visible at full opacity.
    feather = np.clip(min(selection.shape) / 100, 4., 16.)
    weight = np.minimum(distance / min(feather, float(distance.max())), 1.)
    return np.rint(_smoothstep(weight) * 255).astype(np.uint8)


def inpaint(image, mask, strength, field, disable_initial=False):
    from modules.inpaint_worker import compute_initial_abcd, regulate_abcd, solve_abcd

    if not 0 <= field <= 1 or not 0 < strength <= 1:
        raise BackendError('Check the inpaint field and choose a denoising strength above zero.')
    selected = (mask > 127).astype(np.uint8)
    if not selected.any():
        raise BackendError('Paint or upload a mask, or select at least one outpaint direction.')
    top, bottom, left, right = compute_initial_abcd(selected)
    context = max(16, round(max(bottom - top, right - left) * .25))
    initial = regulate_abcd(selected, top - context, bottom + context, left - context, right + context)
    # Keep a small repair visible at SDXL resolution on large photographs.
    if field == .618:
        field = min(field, 1536 / max(selected.shape))
    area = solve_abcd(selected, *initial, k=field)
    a, b, c, d = area
    selection = selected[a:b, c:d]
    pixels, work_mask = _working_canvas(image[a:b, c:d], selection)
    if disable_initial:
        pixels = pixels.copy()
        pixels[work_mask > 0] = 127
    elif strength == 1.:
        strength = .72
    work_mask = cv2.dilate(work_mask, np.ones((17, 17), np.uint8))
    return Edit('Inpaint', pixels, strength, work_mask, image, area, _feather_selection(selection))


def outpaint(image, mask, directions, strength):
    if not 0 < strength <= 1:
        raise BackendError('Choose an outpaint denoising strength above zero and at most one.')
    height, width = image.shape[:2]
    top = int(height * .3) if 'top' in directions else 0
    bottom = int(height * .3) if 'bottom' in directions else 0
    left = int(width * .3) if 'left' in directions else 0
    right = int(width * .3) if 'right' in directions else 0
    if not any((top, bottom, left, right)):
        raise BackendError('Select an outpaint direction and provide an image large enough to extend.')

    padding = ((top, bottom), (left, right))
    canvas = np.pad(image, (*padding, (0, 0)), mode='symmetric')
    extension = np.pad(np.zeros((height, width), np.uint8), padding, constant_values=1)
    marked = np.pad((mask > 127).astype(np.uint8), padding)

    # Include a narrow band of original content so the model can join both sides of the seam.
    overlap = max(1, min(32, round(min(height, width) * .025)))
    distance_inside = cv2.distanceTransform(1 - extension, cv2.DIST_C, 3)
    seam_alpha = _smoothstep(np.clip(1 - distance_inside / (overlap + 1), 0, 1))
    alpha = np.rint(seam_alpha * 255).astype(np.uint8)
    # Hide the hard latent mask boundary behind fully preserved original pixels.
    work_selection = (distance_inside <= overlap + max(1, overlap // 2)).astype(np.uint8)
    if marked.any():
        # A brush stroke reaching the extension is one continuous edit across the join.
        np.maximum(alpha, _feather_selection(marked | extension), out=alpha)
        np.maximum(work_selection, marked, out=work_selection)
    else:
        marked = None

    regions = _outpaint_regions(work_selection, padding)
    if regions:
        pixels, work_mask = canvas, work_selection * 255
    else:
        pixels, work_mask = _working_canvas(canvas, work_selection)
        _soften_extension(pixels, extension)
    if strength == 1.:
        strength = .70
    area = (0, canvas.shape[0], 0, canvas.shape[1])
    return Edit('Outpaint', pixels, strength, work_mask, canvas, area, alpha,
                padding=padding, overlap=overlap, marked=marked, regions=regions, tiled=bool(regions))


def vary_or_upscale(job, source, method, model_folder, *, require_diffusion=False):
    method = method.casefold()
    choices = [*flags.uov_list[1:], flags.upscale_tiled_detail_legacy, flags.upscale_seedvr]
    if source is None or method not in {s.casefold() for s in choices}:
        raise BackendError('Choose a variation or upscale method and provide an image.')
    image = HWC3(source)
    if method == flags.upscale_seedvr.casefold():
        from modules import config
        from modules.sd_cpp_downloads import SEEDVR_FILES, seedvr_location
        files = tuple(seedvr_location(config, slot)[1] for slot in range(len(SEEDVR_FILES)))
        if any(path is None for path in files):
            raise BackendError('Install the two SeedVR2 Restore files under Advanced > Model Downloads.')
        height, width = image.shape[:2]
        return Edit(flags.upscale_seedvr, image, output_shape=(height * 2, width * 2),
                    upscale=True, direct=True, restoration=files)
    if 'vary' in method:
        strength = job.overwrite_vary_strength
        if strength <= 0:
            strength = .85 if 'strong' in method else .5
        size = min(2048, max(1024, get_image_shape_ceil(image)))
        pixels = _resize(image, size)
        return Edit(method, _align(pixels), strength, output_shape=pixels.shape[:2])

    factor = tiles.get_upscale_factor(method)
    h, w = image.shape[:2]
    target_h, target_w = round(h * factor), round(w * factor)
    size = get_shape_ceil(target_h, target_w)
    tiled = tiles.is_tiled_detail_upscale(method)
    direct = 'fast' in method or (size > 2800 and not tiled and not require_diffusion)
    if require_diffusion and not tiled:
        from modules.sd_cpp_finish import check_diffusion_size
        check_diffusion_size(target_h, target_w)
    from modules.sd_cpp_downloads import installed_upscaler
    model = installed_upscaler(model_folder)
    if model is not None:
        from modules.upscaler import perform_upscale
        image = perform_upscale(image, model_filename=str(model))
    elif direct:
        raise BackendError('Fast or large direct upscale requires fooocus_upscaler_s409985e5.bin. '
                           'Install it under Advanced > Model Downloads.')
    else:
        job.warn('Local Fooocus upscaler missing. Using Lanczos before sd-cli detail refinement.')
    # Give diffusion enough working pixels on tiny inputs, then save at the
    # actual requested scale. Direct and tiled methods already use that grid.
    pixels = (_resize(image, 1024) if size < 1024 and not (direct or tiled)
              else resample_image(image, target_w, target_h))
    strength = job.overwrite_upscale_strength
    if strength <= 0:
        strength = .28 if tiled else .382
    return Edit(method, pixels if direct or tiled else _align(pixels), strength, output_shape=(target_h, target_w),
                upscale=True, direct=direct, tiled=tiled)
