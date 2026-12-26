"""Enhance stages for sd-cli, using existing local Fooocus segmentation tools."""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from modules import flags
from modules.enhance_masks import object_context_field, prepare_enhance_masks
from modules.sd_cpp import BackendError, Cancelled
from modules.sd_cpp_images import inpaint, vary_or_upscale
from modules.util import erode_or_dilate


@dataclass(frozen=True)
class Region:
    caption: str
    prompt: str
    negative: str
    detector: str
    clothing: str
    sam: str
    text_threshold: float
    box_threshold: float
    limit: int
    disable_initial: bool
    engine: str
    strength: float
    field: float
    dilation: int
    invert: bool
    separate: bool

    def check_local(self, config, sam3_url):
        if self.detector == 'sam3':
            url = urlsplit(sam3_url)
            if (url.scheme not in ('http', 'https') or url.hostname not in ('127.0.0.1', '::1', 'localhost')
                    or url.username or url.password):
                raise BackendError('Use a local SAM 3 worker on loopback for sd-cli Enhance.')
        elif self.detector == 'sam':
            sam = {'vit_b': 'sam_vit_b_01ec64.pth', 'vit_l': 'sam_vit_l_0b3195.pth',
                   'vit_h': 'sam_vit_h_4b8939.pth'}.get(self.sam)
            if not sam or not (Path(config.path_sam) / sam).is_file() or not (
                    Path(config.path_inpaint) / 'groundingdino_swint_ogc.pth').is_file():
                raise BackendError('Install the selected SAM and GroundingDINO weights locally before using Enhance.')
        else:
            raise BackendError('Select local SAM or an existing local SAM 3 worker for sd-cli Enhance.')
        if not self.caption.strip():
            raise BackendError('Enter an Enhance detection prompt.')

    def detect(self, job, image):
        instances = self.separate and not self.invert and not job.debugging_dino
        if self.detector == 'sam3':
            # Avoid the native fallback that might fetch GroundingDINO weights.
            from extras.sam3_client import generate_sam3_mask, SAM3UnavailableError
            try:
                result = generate_sam3_mask(image, self.caption, self.box_threshold, self.limit, instances)
            except SAM3UnavailableError as exc:
                raise BackendError('Local SAM 3 worker unavailable. Start it or select local SAM.') from exc
        else:
            from extras.inpaint_mask import generate_mask_from_image, SAMOptions
            options = SAMOptions(self.caption, self.box_threshold, self.text_threshold, job.dino_erode_or_dilate,
                                 job.debugging_dino, self.limit, self.sam)
            try:
                result = generate_mask_from_image(image, mask_model='sam', sam_options=options,
                                                  return_instances=instances)
            except OSError as exc:
                raise BackendError('Check local SAM, GroundingDINO and cached bert-base-uncased files.') from exc

        if not result[1] or (not job.debugging_dino and not result[3]):
            return [], False
        objects = result[4] if instances and len(result) > 4 else []
        masks = prepare_enhance_masks(result[0], objects, bool(objects), self.invert,
                                      lambda value: erode_or_dilate(value, self.dilation))
        return [mask for mask in masks if (mask > 127).any()], bool(objects)


def stages(job, config, sam3_url):
    result = [Region(*values) for values in job.enhance_ctrls]
    for region in result:
        region.check_local(config, sam3_url)
    if job.enhance_uov_method.casefold() != flags.disabled.casefold():
        from modules.sd_cpp_finish import check_direct_assets
        check_direct_assets(job.enhance_uov_method, config)
        before = job.enhance_uov_processing_order == flags.enhancement_uov_before
        result.insert(0 if before else len(result), job.enhance_uov_method)
    if not result:
        raise BackendError('Enable an Enhance tab or choose a variation or upscale method.')
    return result


def process(job, operations, image, model_folder, run, show_mask, release, edit_config=None):
    """Run tabs in order. Later detectors and object passes see the preceding result."""
    last = ('', '')
    for index, stage in enumerate(operations):
        if job.last_stop:
            raise Cancelled()
        if isinstance(stage, str):
            edit = vary_or_upscale(job, image, stage, model_folder)
            prompts = last if job.enhance_uov_prompt_type == flags.enhancement_uov_prompt_type_last_filled else ('', '')
            image = run(edit, prompts, index, 0, 1, False)
            continue

        try:
            masks, separate = stage.detect(job, image)
        finally:
            release()
        if not masks:
            job.warn(f'Enhance skipped an empty mask for "{stage.caption}".')
            continue
        if edit_config is None and stage.engine != 'None':
            job.warn('sd-cli uses masked diffusion. The Fooocus inpaint head and patch are inactive.')
        if edit_config is None and stage.disable_initial:
            job.warn('sd-cli approximates Disable initial latent by clearing the masked pixels before encoding.')
        last = (stage.prompt or last[0], stage.negative or last[1])
        for number, mask in enumerate(masks):
            if job.last_stop:
                raise Cancelled()
            if job.debugging_enhance_masks_checkbox:
                show_mask(mask)
            field = object_context_field(mask, stage.field) if separate else stage.field
            if edit_config is not None:
                from modules.sd_cpp_inpaint import prepare_edit
                edit = prepare_edit(image, mask, [], stage.strength, field, stage.disable_initial,
                                    stage.engine, edit_config, job.warn,
                                    synthetic_refiner=(job.current_tab == 'inpaint' and job.input_image_checkbox
                                                       and job.inpaint_engine != 'None'))
            else:
                edit = inpaint(image, mask, stage.strength, field, disable_initial=stage.disable_initial)
            image = run(edit, (stage.prompt, stage.negative), index, number, len(masks), separate)
    return image
