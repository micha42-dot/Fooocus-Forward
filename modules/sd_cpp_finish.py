"""Optional native latent upscale or second pass on the decoded CPP result."""
from dataclasses import dataclass
from pathlib import Path

from modules import flags, sd_cpp, sd_cpp_split

HIGH_RES = {'High-Res (Latent 1.5x)': 1.5, 'High-Res (Latent 2x)': 2.}
HIGH_RES_STEPS = 8
REFINE = 'Refine (same size)'
DIFFUSION = (REFINE, flags.upscale_15, flags.upscale_2, flags.upscale_tiled_detail)
DIRECT = (flags.upscale_fast, flags.upscale_seedvr)


@dataclass(frozen=True)
class HighRes:
    method: str
    strength: float = .25
    steps: int = HIGH_RES_STEPS

    def target_size(self, width, height, *, split):
        if not (self.method in HIGH_RES and .05 <= self.strength <= 1
                and isinstance(self.steps, int) and 1 <= self.steps <= flags.MAX_SAMPLING_STEPS):
            raise sd_cpp.BackendError('Check High-Res scale, steps and denoising strength.')
        # SD1/XL use an 8x VAE and 8x denoiser grid. Split recipes use multiples
        # of 16. Round ties up as in CPP's align_image_dimension.
        grid = 16 if split else 64
        w, h = (int(n * HIGH_RES[self.method] + grid / 2) // grid * grid for n in (width, height))
        check_diffusion_size(h, w)
        return w, h


@dataclass(frozen=True)
class Finish:
    method: str
    target: str
    strength: float
    steps: int
    keep: bool
    checkpoint: Path | None = None
    sd1: bool = False
    family: str | None = None
    llm: Path | None = None
    vae: Path | None = None

    def check_size(self, shape, stages):
        from modules.sd_cpp_workflows import check_seedvr_size
        height, width = shape
        for stage in stages:
            if not isinstance(stage, str):
                continue  # Enhance masks preserve the canvas.
            if 'vary' in stage.casefold():
                return  # Actual variation dimensions are checked after resizing.
            if stage.casefold() == flags.upscale_seedvr.casefold():
                check_seedvr_size(height, width)
            factor = 1.5 if '1.5x' in stage else 2
            height, width = round(height * factor), round(width * factor)
        if self.method == flags.upscale_seedvr:
            check_seedvr_size(height, width)
        elif self.method in (flags.upscale_15, flags.upscale_2):
            factor = 1.5 if self.method == flags.upscale_15 else 2
            check_diffusion_size(round(height * factor), round(width * factor))
        elif self.method == REFINE and max(round(height / 64), round(width / 64)) > 64:
            raise sd_cpp.BackendError('The second pass exceeds 4096 pixels. Use a smaller starting size.')

    def prepare(self, job, source, image, config):
        from modules.sd_cpp_images import Edit, _align, vary_or_upscale

        if self.method == REFINE:
            edit = Edit(REFINE, _align(image), output_shape=image.shape[:2])
        else:
            edit = vary_or_upscale(job, image, self.method, config.path_upscale_models,
                                   require_diffusion=self.method in DIFFUSION)
        if edit.direct:
            return source, edit
        edit.strength = self.strength
        # A fresh request prevents base LoRAs, masks, control inputs, reference
        # images, custom sigmas and optional VAEs crossing model boundaries.
        scheduler = sd_cpp.SPLIT_BACKENDS[self.family][1] if self.family else 'karras'
        base = sd_cpp.RenderRequest(
            self.checkpoint, source.prompt, '' if self.family else source.negative,
            source.width, source.height, source.seed, self.steps, 1. if self.family else 4.,
            'euler' if self.family else 'dpmpp_2m_sde_gpu', scheduler, 1 if self.family else 2,
            sd1=self.sd1, llm=self.llm, vae=self.vae, split_backend=self.family,
            vae_tiling=job.cpp_tiled_vae, reuse=not (job.black_out_nsfw or config.default_black_out_nsfw))
        return edit.request(base), edit

    def metadata(self, request):
        result = dict(finish_method=self.method, finish_keep=self.keep)
        if self.checkpoint:
            result.update(finish_model=self.target, finish_strength=self.strength, finish_steps=self.steps,
                          finish_sampler=request.sampler, finish_scheduler=request.scheduler, finish_cfg=request.cfg)
            if self.llm:
                result.update(finish_encoder=self.llm.name, finish_vae=self.vae.name)
        return result


def check_diffusion_size(height, width):
    # Same 64-pixel rounding as get_shape_ceil, without loading the desktop stack.
    if height * width > (2800 // 64 * 64) ** 2 or max(height, width) > 4096:
        raise sd_cpp.BackendError('Use Tiled Detail 2x for a large second pass, or choose a smaller starting size.')


def check_direct_assets(method, config):
    """Both Enhance and After generation need these files before the first render."""
    from modules import sd_cpp_downloads as downloads
    if method.casefold() == flags.upscale_fast.casefold() and not downloads.installed_upscaler(
            config.path_upscale_models):
        raise sd_cpp.BackendError('Install the Fooocus Upscaler under Advanced > Model Downloads.')
    if method.casefold() == flags.upscale_seedvr.casefold() and any(
            not downloads.seedvr_location(config, slot)[1] for slot in range(len(downloads.SEEDVR_FILES))):
        raise sd_cpp.BackendError('Install both SeedVR2 files under Advanced > Model Downloads.')


def resolve(job, config):
    """Validate weights before starting the expensive first pass."""
    options = getattr(job, 'cpp_finish', None)
    if not options:
        return None
    method, target, strength, steps, keep, selection = options
    if method in HIGH_RES:
        if not (0 <= steps <= flags.MAX_SAMPLING_STEPS and int(steps) == steps):
            raise sd_cpp.BackendError('Check the High-Res step count.')
        return HighRes(method, strength, int(steps) or HIGH_RES_STEPS)
    if method in DIRECT:
        check_direct_assets(method, config)
        return Finish(method, '', 0., 0, keep)
    if method not in DIFFUSION or not target or target.startswith(sd_cpp_split.HEADING):
        raise sd_cpp.BackendError('Choose a local second model under Models > After generation.')
    if not (0.05 <= strength <= 1 and 0 <= steps <= flags.MAX_SAMPLING_STEPS and int(steps) == steps):
        raise sd_cpp.BackendError('Check the strength and step count under After generation.')
    family, name = sd_cpp_split.base_selection(target)
    if family:
        checkpoint, llm, vae = sd_cpp_split.resolve(config, (name, *selection), family)
        count = int(steps) or sd_cpp.SPLIT_BACKENDS[family][0]
        return Finish(method, target, strength, count, keep, checkpoint, False, family, llm, vae)
    checkpoint, sd1 = sd_cpp.local_checkpoint(name, config.paths_checkpoints, encoder=True)
    return Finish(method, target, strength, int(steps) or 12, keep, checkpoint, sd1)
