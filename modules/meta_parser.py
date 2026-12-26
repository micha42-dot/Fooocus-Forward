import ast
import json
import math
import re
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from pathlib import Path

import fooocus_version
import gradio as gr
import modules.config
import modules.sdxl_styles
from modules import external_api, model_families
from PIL import Image
from modules.flags import MAX_SAMPLING_STEPS, MetadataScheme, Performance, Steps
from modules.flags import SAMPLERS, CIVITAI_NO_KARRAS
from modules.hash_cache import sha256_from_cache
from modules.util import quote, unquote, extract_styles_from_prompt, get_file_from_folder_list, HASH_SHA256_LENGTH
from modules.composition import EMPTY_COMPOSITION, CompositionError, serialize_composition

re_param_code = r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)'
re_param = re.compile(re_param_code)
re_imagesize = re.compile(r"^(\d+)x(\d+)$")


def _sequence(value):
    # Older images and presets store Python list/tuple literals, newer clients can send JSON arrays.
    if isinstance(value, str):
        if len(value) > 65536:
            raise ValueError('Metadata field too long')
        value = ast.literal_eval(value)
    if not isinstance(value, (tuple, list)):
        raise ValueError('Expected a list or tuple')
    return value


def _numbers(value, count):
    values = _sequence(value)
    if len(values) != count or any(type(v) not in (int, float, str) for v in values):
        raise ValueError('Invalid numeric metadata')
    numbers = [float(v) for v in values]
    if not all(math.isfinite(v) for v in numbers):
        raise ValueError('Non-finite metadata')
    return numbers


def _resolution(value):
    width, height = _sequence(value)
    # Presets use a tuple of decimal strings.
    if not all(type(v) in (str, int) and str(v).isdecimal() and int(v) > 0 for v in (width, height)):
        raise ValueError('Invalid image dimensions')
    return int(width), int(height)


def _with_import_defaults(data):
    # The logger omits inactive options. A full import must clear them in the previous UI state.
    return {
        'guidance_mode': 'Standard',
        'pag_scale': modules.config.default_pag_scale,
        'deep_cache_profile': 'off',
        'tomesd_profile': 'off',
        'clip_skip': 1,
        'adaptive_cfg': modules.config.default_cfg_tsnr,
        'refiner_model': 'None',
        'refiner_switch': modules.config.default_refiner_switch,
        'refiner_swap_method': modules.flags.refiner_swap_method,
        'overwrite_switch': -1,
        'vae': modules.flags.default_vae,
        **data,
    }


def load_parameter_button_click(raw_metadata: dict | str, is_generating: bool, inpaint_mode: str, *,
                                cpp=False, metadata_scheme=None):
    catalog = None
    if cpp:
        from modules import sd_cpp_split
        catalog = sd_cpp_split.ImportChoices(modules.config)
    loaded_parameter_dict = raw_metadata
    if metadata_scheme is not None:
        loaded_parameter_dict = get_metadata_parser(metadata_scheme).to_json(raw_metadata, catalog=catalog)
    elif isinstance(raw_metadata, str):
        loaded_parameter_dict = json.loads(raw_metadata)
        if not isinstance(loaded_parameter_dict, dict):
            raise ValueError('Expected a metadata object')
        if 'base_model_hash' in loaded_parameter_dict:
            loaded_parameter_dict = FooocusMetadataParser().to_json(loaded_parameter_dict, catalog=catalog)
        elif 'version' in loaded_parameter_dict:
            # Clipboard history contains relative filenames, but no hashes.
            # Resolve local models just as we do for embedded image metadata.
            if loaded_parameter_dict.get('base_model') not in (None, '', external_api.API_BASE_MODEL):
                loaded_parameter_dict = _resolve_models(loaded_parameter_dict, {}, catalog=catalog)
            else:
                loaded_parameter_dict = _with_import_defaults(loaded_parameter_dict)

    results = [len(loaded_parameter_dict) > 0]
    split = False
    if cpp:
        backend = loaded_parameter_dict.get('renderer')
        split = isinstance(backend, str) and backend in sd_cpp_split.BASE_PREFIX
        if split:
            # Clipboard history stores the relative filename. Image parsers already
            # resolved it and prefixed the family for the Base Model dropdown.
            base = loaded_parameter_dict.get('base_model')
            if base and not sd_cpp_split.base_selection(base)[0]:
                loaded_parameter_dict = _resolve_models(loaded_parameter_dict.copy(), {}, catalog=catalog)
            loaded_parameter_dict = dict(loaded_parameter_dict, vae=modules.flags.default_vae)

    get_image_number('image_number', 'Image Number', loaded_parameter_dict, results)
    get_str('prompt', 'Prompt', loaded_parameter_dict, results)
    get_str('negative_prompt', 'Negative Prompt', loaded_parameter_dict, results)
    get_list('styles', 'Styles', loaded_parameter_dict, results)
    performance = get_str('performance', 'Performance', loaded_parameter_dict, results)
    get_steps('steps', 'Steps', loaded_parameter_dict, results)
    get_number('overwrite_switch', 'Overwrite Switch', loaded_parameter_dict, results,
               cast_type=lambda value: min(int(value), MAX_SAMPLING_STEPS))
    size_key = 'resolution'
    if cpp:
        extra, has_finish = cpp_settings(loaded_parameter_dict, catalog=catalog)
        if has_finish and 'source_resolution' in loaded_parameter_dict:
            size_key = 'source_resolution'
    get_resolution(size_key, 'Resolution', loaded_parameter_dict, results)
    get_number('guidance_scale', 'Guidance Scale', loaded_parameter_dict, results)
    get_number('sharpness', 'Sharpness', loaded_parameter_dict, results)
    get_str('guidance_mode', 'Guidance', loaded_parameter_dict, results)
    get_number('pag_scale', 'PAG Scale', loaded_parameter_dict, results)
    get_str('deep_cache_profile', 'DeepCache', loaded_parameter_dict, results)
    get_str('tomesd_profile', 'ToMeSD', loaded_parameter_dict, results)
    get_adm_guidance('adm_guidance', 'ADM Guidance', loaded_parameter_dict, results)
    get_str('refiner_swap_method', 'Refiner Swap Method', loaded_parameter_dict, results)
    get_number('adaptive_cfg', 'CFG Mimicking from TSNR', loaded_parameter_dict, results)
    get_number('clip_skip', 'CLIP Skip', loaded_parameter_dict, results, cast_type=int)
    if (split or 'base_model' in loaded_parameter_dict) and not loaded_parameter_dict.get('base_model'):
        # An empty update would silently retain the previously selected checkpoint.
        gr.Warning('The saved base model is missing or ambiguous. Select a model before generating.')
        results.append(gr.update(value=None))
    else:
        get_str('base_model', 'Base Model', loaded_parameter_dict, results)
    get_str('refiner_model', 'Refiner Model', loaded_parameter_dict, results)
    get_number('refiner_switch', 'Refiner Switch', loaded_parameter_dict, results)
    get_str('sampler', 'Sampler', loaded_parameter_dict, results)
    get_str('scheduler', 'Scheduler', loaded_parameter_dict, results)
    get_str('vae', 'VAE', loaded_parameter_dict, results)
    get_seed('seed', 'Seed', loaded_parameter_dict, results)
    get_inpaint_engine_version('inpaint_engine_version', 'Inpaint Engine Version', loaded_parameter_dict, results, inpaint_mode)
    get_inpaint_method('inpaint_method', 'Inpaint Mode', loaded_parameter_dict, results)

    if is_generating:
        results.append(gr.update())
    else:
        results.append(gr.update(visible=True))

    results.append(gr.update(visible=False))

    get_freeu('freeu', 'FreeU', loaded_parameter_dict, results)

    # prevent performance LoRAs to be added twice, by performance and by lora
    performance_filename = None
    if performance is not None and performance in Performance.values():
        performance = Performance(performance)
        performance_filename = performance.lora_filename()

    for i in range(modules.config.default_max_lora_number):
        if split:
            results.extend(gr.update() for _ in range(3))
        else:
            get_lora(f'lora_combined_{i + 1}', f'LoRA {i + 1}', loaded_parameter_dict, results, performance_filename)

    get_api_settings(loaded_parameter_dict, results)

    # Old images/presets must clear a previous layout instead of silently reusing it.
    try:
        results.append(serialize_composition(loaded_parameter_dict.get(
            'composition', loaded_parameter_dict.get('Compose with boxes', EMPTY_COMPOSITION))))
    except CompositionError:
        results.append(EMPTY_COMPOSITION)

    if cpp:
        results.extend(extra)
    return results


def cpp_settings(data, *, catalog=None):
    """Match webui's CPP outputs. Only installed local choices may be restored."""
    from modules import sd_cpp, sd_cpp_finish as finish, sd_cpp_split as split
    config = modules.config
    backend = data.get('renderer')
    family = backend if isinstance(backend, str) and backend in sd_cpp.SPLIT_BACKENDS else None
    local = bool(family or backend == sd_cpp.SD_CPP)
    method = data.get('finish_method') if local else None
    target = data.get('finish_model')
    second, name = split.base_selection(target)
    defaults = [modules.flags.disabled, None, .25, 0, False]
    after = defaults
    if catalog is None:
        catalog = split.ImportChoices(config)

    if method in finish.DIRECT:
        after = [method, None, .25, 0, str(data.get('finish_keep')).lower() == 'true']
    elif isinstance(method, str) and (method in finish.DIFFUSION or method in finish.HIGH_RES):
        try:
            strength = float(data.get('finish_strength', .25))
            steps = float(data.get('finish_steps', 0))
            if not (.05 <= strength <= 1 and 0 <= steps <= MAX_SAMPLING_STEPS and steps.is_integer()):
                raise ValueError
            if method in finish.HIGH_RES:
                after = [method, None, strength, int(steps), False]
            else:
                installed = catalog.models(second, family)[0] if second else config.model_filenames
                selected = _resolve_filename(name, installed)
                if not selected:
                    raise ValueError
                target = split.BASE_PREFIX.get(second, '') + selected
                after = [method, target, strength, int(steps), str(data.get('finish_keep')).lower() == 'true']
        except (ValueError, TypeError, OverflowError):
            gr.Warning('After generation was disabled. Check the saved model, steps and strength.')

    components, adapters = [], []
    for key in sd_cpp.SPLIT_BACKENDS:
        primary = key == family
        if primary or (key == second and after[0] in finish.DIFFUSION):
            _, encoders, vaes = catalog.models(key)
            saved = ((data.get('text_encoder'), data.get('split_vae')) if primary else
                     (data.get('finish_encoder'), data.get('finish_vae')))
            for value, options in zip(saved, (encoders, vaes)):
                selected = _resolve_filename(value, options)
                if value and not selected:
                    gr.Warning('A saved encoder or VAE is missing or ambiguous. Check Model Settings.')
                    if not primary:
                        after = defaults
                components.append(gr.update(value=selected) if value else gr.update())
        else:
            components.extend([gr.update(), gr.update()])
        if not primary:
            adapters.extend(gr.update() for _ in range(3 * config.default_max_lora_number))
            continue
        for i in range(1, config.default_max_lora_number + 1):
            values = []
            get_lora(f'lora_combined_{i}', f'LoRA {i}', data, values, None)
            _, adapter, weight = values
            if adapter != 'None' and (adapter not in catalog.loras(key) or not -2 <= weight <= 2):
                gr.Warning('A saved LoRA is missing or incompatible and was skipped.')
                values = [True, 'None', 1.]
            adapters.extend(values)
    ucache = backend == sd_cpp.SD_CPP and str(data.get('cpp_ucache')).lower() == 'true'
    tiled = local and str(data.get('cpp_tiled_vae')).lower() == 'true'
    renderer = sd_cpp.SD_CPP if backend == sd_cpp.SD_CPP else gr.update()
    return [*components, *adapters, *after, ucache, tiled, renderer], after[0] != modules.flags.disabled


def get_api_settings(data, results):
    # History uses model labels. Resolve them against the recorded provider before
    # updating either dropdown. Credentials and storage preferences stay local.
    if data.get('base_model') != external_api.API_BASE_MODEL:
        results.extend(gr.update() for _ in range(5))
        return
    provider, name = data.get('api_provider'), data.get('api_model')
    if provider not in external_api.PROVIDERS or not isinstance(name, str):
        raise gr.Error('Missing API provider or model in the imported settings.')
    try:
        model = external_api.resolve_model(provider, name)
    except external_api.ExternalAPIError as exc:
        raise gr.Error('The API model in these settings is unavailable for this provider.') from exc
    strength = data.get('api_refine_strength', .25)
    try:
        strength = float(strength)
        if not .05 <= strength <= .6:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        gr.Warning('Invalid API refine strength. Using 0.25.')
        strength = .25
    enhance = data.get('api_enhance_prompt')
    creativity = data.get('api_creativity')
    results.extend([
        provider, gr.update(choices=external_api.get_model_choices(provider), value=model.label),
        strength, enhance if isinstance(enhance, bool) else True,
        creativity if creativity in ('raw', 'low', 'medium', 'high') else 'medium',
    ])


def get_str(key: str, fallback: str | None, source_dict: dict, results: list, default=None) -> str | None:
    value = source_dict.get(key, source_dict.get(fallback, default))
    if isinstance(value, str):
        results.append(value)
        return value
    results.append(gr.update())
    return None


def get_list(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        styles = _sequence(source_dict.get(key, source_dict.get(fallback, default)))
        if not all(isinstance(style, str) for style in styles):
            raise ValueError('Invalid style name')
        results.append(modules.sdxl_styles.filter_styles(styles, gr.Warning))
    except (ValueError, SyntaxError, TypeError, RecursionError):
        results.append(gr.update())


def get_number(key: str, fallback: str | None, source_dict: dict, results: list, default=None, cast_type=float):
    try:
        value = cast_type(source_dict.get(key, source_dict.get(fallback, default)))
        results.append(value if math.isfinite(value) else gr.update())
    except (ValueError, TypeError, OverflowError):
        results.append(gr.update())


def get_image_number(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        results.append(max(1, min(int(h), modules.config.default_max_image_number)))
    except (TypeError, ValueError, OverflowError):
        results.append(1)


def get_steps(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        h = min(int(h), MAX_SAMPLING_STEPS)
        name = source_dict.get('performance', source_dict.get('Performance'))
        from modules.sd_cpp import SPLIT_BACKENDS
        renderer = source_dict.get('renderer')
        if isinstance(renderer, str) and renderer in SPLIT_BACKENDS:
            results.append(-1 if h == SPLIT_BACKENDS[renderer][0] else h)
        else:
            results.append(-1 if name in Performance.values() and Performance(name).steps() == h else h)
    except (ValueError, TypeError, OverflowError):
        results.append(-1)


def get_resolution(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        width, height = _resolution(h)
        formatted = modules.config.add_ratio(f'{width}*{height}')
        base = source_dict.get('base_model', source_dict.get('Base Model'))
        choices = modules.config.available_aspect_ratios_labels
        if (isinstance(base, str) and base in modules.config.model_filenames
                and model_families.detect_model_family(base, modules.config.paths_checkpoints)
                == model_families.FAMILY_SD1):
            choices = [modules.config.add_ratio(ratio) for ratio in modules.flags.sd15_aspect_ratios]
        if formatted in choices:
            # Switch the radio choices and the selected value together across model families.
            results.extend([gr.update(choices=model_families.resolution_choices(choices), value=formatted), -1, -1])
        else:
            results.extend([gr.update(), width, height])
    except (ValueError, SyntaxError, TypeError, RecursionError):
        results.append(gr.update())
        results.append(gr.update())
        results.append(gr.update())


def get_seed(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        assert h is not None
        h = int(h)
        results.append(False)
        results.append(h)
    except:
        results.append(gr.update())
        results.append(gr.update())


def get_inpaint_engine_version(key: str, fallback: str | None, source_dict: dict, results: list, inpaint_mode: str, default=None) -> str | None:
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        assert isinstance(h, str) and h in modules.flags.inpaint_engine_versions
        if inpaint_mode != modules.flags.inpaint_option_detail:
            results.append(h)
        else:
            results.append(gr.update())
        results.append(h)
        return h
    except:
        results.append(gr.update())
        results.append('empty')
        return None


def get_inpaint_method(key: str, fallback: str | None, source_dict: dict, results: list, default=None) -> str | None:
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        assert isinstance(h, str) and h in modules.flags.inpaint_options
        results.append(h)
        for i in range(modules.config.default_enhance_tabs):
            results.append(h)
        return h
    except:
        results.append(gr.update())
        for i in range(modules.config.default_enhance_tabs):
            results.append(gr.update())


def get_adm_guidance(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        results.extend(_numbers(h, 3))
    except (ValueError, SyntaxError, TypeError, RecursionError, OverflowError):
        results.append(gr.update())
        results.append(gr.update())
        results.append(gr.update())


def get_freeu(key: str, fallback: str | None, source_dict: dict, results: list, default=None):
    try:
        h = source_dict.get(key, source_dict.get(fallback, default))
        results.extend([True, *_numbers(h, 4)])
    except (ValueError, SyntaxError, TypeError, RecursionError, OverflowError):
        results.append(False)
        results.append(gr.update())
        results.append(gr.update())
        results.append(gr.update())
        results.append(gr.update())


def get_lora(key: str, fallback: str | None, source_dict: dict, results: list, performance_filename: str | None):
    value = source_dict.get(key, source_dict.get(fallback))
    fields = value.split(' : ') if isinstance(value, str) else []
    if len(fields) == 2 or (len(fields) == 3 and fields[0] in ('True', 'False')):
        name, raw_weight = fields[-2:]
        enabled = len(fields) == 2 or fields[0] == 'True'
        try:
            weight = float(raw_weight)
        except (ValueError, OverflowError):
            weight = None
        if name and name != performance_filename and weight is not None and math.isfinite(weight):
            results.extend([enabled, name, weight])
            return
        if weight is None or not math.isfinite(weight):
            gr.Warning('An invalid LoRA weight was skipped.')
    results.extend([True, 'None', 1.])


def parse_meta_from_preset(preset_content):
    assert isinstance(preset_content, dict)
    preset_prepared = {}
    items = preset_content

    for settings_key, meta_key in modules.config.possible_preset_keys.items():
        if settings_key == "default_loras":
            loras = getattr(modules.config, settings_key)
            if settings_key in items:
                loras = items[settings_key]
            for index, lora in enumerate(loras[:modules.config.default_max_lora_number]):
                preset_prepared[f'lora_combined_{index + 1}'] = ' : '.join(map(str, lora))
        elif settings_key == "default_aspect_ratio":
            if settings_key in items and items[settings_key] is not None:
                default_aspect_ratio = items[settings_key]
                width, height = default_aspect_ratio.split('*')
            else:
                default_aspect_ratio = getattr(modules.config, settings_key)
                width, height = default_aspect_ratio.split('×')
                height = height[:height.index(" ")]
            preset_prepared[meta_key] = (width, height)
        else:
            preset_prepared[meta_key] = items[settings_key] if settings_key in items and items[settings_key] is not None else getattr(modules.config, settings_key)

        if settings_key == "default_styles" or settings_key == "default_aspect_ratio":
            preset_prepared[meta_key] = str(preset_prepared[meta_key])

    return preset_prepared


def _filename_candidates(names, filenames):
    """Match all requested stems in one pass. Keep the installed spelling of each path."""
    wanted = {name.replace('\\', '/') for name in names}
    matches = {name: [] for name in wanted}
    for filename in filenames:
        path = filename.replace('\\', '/')
        if path in wanted:
            matches[path].append(filename)
        leaf = path.rpartition('/')[2]
        if leaf != path and leaf in wanted:
            matches[leaf].append(filename)
        stem, _, suffix = leaf.rpartition('.')
        if stem and suffix and stem in wanted:
            matches[stem].append(filename)
    return matches


def _resolve_filename(name, filenames, folders=None, digest=None):
    if not isinstance(name, str) or name in ('', 'None'):
        return None
    if name in filenames:
        return name
    candidates = _filename_candidates((name,), filenames)[name.replace('\\', '/')]
    return _select_filename(name, candidates, folders, digest)


def _select_filename(name, candidates, folders, digest):
    if name in candidates:
        return name
    if len(candidates) < 2:
        return candidates[0] if candidates else None

    # Hash only ambiguous local candidates. Never open a path supplied by image metadata.
    if (folders and isinstance(digest, str) and HASH_SHA256_LENGTH <= len(digest) <= 64
            and re.fullmatch(r'[0-9a-fA-F]+', digest)):
        matches = []
        for filename in candidates:
            path = get_file_from_folder_list(filename, folders)
            try:
                if sha256_from_cache(path) == digest[:HASH_SHA256_LENGTH].lower():
                    matches.append(filename)
            except OSError:
                continue
        if len(matches) == 1:
            return matches[0]
    gr.Warning(f'Multiple files match "{name}". Check the model and LoRA selections before generating.')
    return None


def _resolve_models(data, lora_hashes, *, catalog=None):
    config = modules.config
    from modules import sd_cpp_split
    backend = data.get('renderer')
    split = isinstance(backend, str) and backend in sd_cpp_split.BASE_PREFIX
    if split:
        from modules import sd_cpp_finish
        if catalog is None:
            catalog = sd_cpp_split.ImportChoices(config)
        second = None
        if data.get('finish_method') in sd_cpp_finish.DIFFUSION:
            second, _ = sd_cpp_split.base_selection(data.get('finish_model'))
        data.setdefault('split_vae', data.get('vae'))
    for key in ('base_model', 'refiner_model'):
        if key not in data:
            continue
        if key == 'base_model' and split:
            installed = catalog.models(backend, second)[0] if hasattr(config, 'paths_diffusion_models') else []
            prefix, name = sd_cpp_split.base_selection(data[key])
            filename = _resolve_filename(name if prefix in (None, backend) else None, installed,
                                         getattr(config, 'paths_diffusion_models', None), data.get('base_model_hash'))
            data[key] = sd_cpp_split.BASE_PREFIX[backend] + filename if filename else None
            if data.get('scheduler') == 'flux2':
                data.pop('scheduler')
        else:
            filename = _resolve_filename(data[key], config.model_filenames, config.paths_checkpoints,
                                         data.get(f'{key}_hash'))
            data[key] = filename or ('None' if key == 'refiner_model' else None)
    if split:
        data['vae'] = modules.flags.default_vae
    elif 'vae' in data:
        data['vae'] = _resolve_filename(data['vae'], config.vae_filenames) or modules.flags.default_vae

    slots = {}
    for index in range(1, config.default_max_lora_number + 1):
        key = f'lora_combined_{index}'
        if not isinstance(data.get(key), str):
            continue
        parts = data[key].split(' : ')
        if len(parts) in (2, 3) and parts[-2] not in ('', 'None'):
            slots[key] = parts
    if not slots:
        return _with_import_defaults(data)

    lora_files = catalog.loras(backend) if split else config.lora_filenames
    matches = _filename_candidates((parts[-2] for parts in slots.values()), lora_files)
    # A model name can occur more than once. Pair hashes with slots in export order.
    for key, parts in slots.items():
        name = parts[-2]
        hashes = lora_hashes.get(name)
        digest = hashes.popleft() if hashes else None
        filename = _select_filename(name, matches[name.replace('\\', '/')], config.paths_loras, digest)
        if filename:
            parts[-2] = filename
            data[key] = ' : '.join(parts)
        else:
            if split:
                gr.Warning('A saved LoRA is missing or ambiguous and was skipped.')
            del data[key]
    return _with_import_defaults(data)


class MetadataParser(ABC):
    def __init__(self):
        self.raw_prompt: str = ''
        self.full_prompt: str = ''
        self.raw_negative_prompt: str = ''
        self.full_negative_prompt: str = ''
        self.steps: int = Steps.SPEED.value
        self.base_model_name: str = ''
        self.base_model_hash: str = ''
        self.refiner_model_name: str = ''
        self.refiner_model_hash: str = ''
        self.loras: list = []
        self.vae_name: str = ''

    @abstractmethod
    def get_scheme(self) -> MetadataScheme:
        raise NotImplementedError

    @abstractmethod
    def to_json(self, metadata: dict | str, *, catalog=None) -> dict:
        raise NotImplementedError

    @abstractmethod
    def to_string(self, metadata: dict) -> str:
        raise NotImplementedError

    def set_data(self, raw_prompt, full_prompt, raw_negative_prompt, full_negative_prompt, steps, base_model_name,
                 refiner_model_name, loras, vae_name):
        self.raw_prompt = raw_prompt
        self.full_prompt = full_prompt
        self.raw_negative_prompt = raw_negative_prompt
        self.full_negative_prompt = full_negative_prompt
        self.steps = steps
        self.base_model_name = Path(base_model_name).stem

        base_model_path = get_file_from_folder_list(base_model_name, modules.config.paths_checkpoints)
        self.base_model_hash = sha256_from_cache(base_model_path)

        if refiner_model_name not in ['', 'None']:
            self.refiner_model_name = Path(refiner_model_name).stem
            refiner_model_path = get_file_from_folder_list(refiner_model_name, modules.config.paths_checkpoints)
            self.refiner_model_hash = sha256_from_cache(refiner_model_path)

        self.loras = []
        for (lora_name, lora_weight) in loras:
            if lora_name != 'None':
                lora_path = get_file_from_folder_list(lora_name, modules.config.paths_loras)
                lora_hash = sha256_from_cache(lora_path)
                self.loras.append((Path(lora_name).stem, lora_weight, lora_hash))
        self.vae_name = Path(vae_name).stem


CPP_FIELDS = {
    'source_resolution': 'Source resolution',
    'split_vae': 'Split VAE', 'cpp_ucache': 'CPP UCache', 'cpp_tiled_vae': 'CPP tiled VAE',
    'finish_method': 'Finish method', 'finish_model': 'Finish model', 'finish_steps': 'Finish steps',
    'finish_strength': 'Finish strength', 'finish_keep': 'Finish keep',
    'finish_encoder': 'Finish encoder', 'finish_vae': 'Finish VAE',
}


class A1111MetadataParser(MetadataParser):
    def get_scheme(self) -> MetadataScheme:
        return MetadataScheme.A1111

    fooocus_to_a1111 = {
        **CPP_FIELDS,
        'raw_prompt': 'Raw prompt',
        'raw_negative_prompt': 'Raw negative prompt',
        'negative_prompt': 'Negative prompt',
        'styles': 'Styles',
        'performance': 'Performance',
        'steps': 'Steps',
        'sampler': 'Sampler',
        'fooocus_sampler': 'Fooocus sampler',
        'scheduler': 'Scheduler',
        'vae': 'VAE',
        'guidance_scale': 'CFG scale',
        'seed': 'Seed',
        'resolution': 'Size',
        'sharpness': 'Sharpness',
        'guidance_mode': 'Guidance',
        'renderer': 'Generation backend',
        'text_encoder': 'Text encoder',
        'pag_scale': 'PAG Scale',
        'deep_cache_profile': 'DeepCache',
        'tomesd_profile': 'ToMeSD',
        'tiled_detail_upscale': 'Tiled Detail Upscale',
        'composition': 'Compose with boxes',
        'composition_method': 'Composition Method',
        'adm_guidance': 'ADM Guidance',
        'refiner_swap_method': 'Refiner Swap Method',
        'adaptive_cfg': 'Adaptive CFG',
        'clip_skip': 'Clip skip',
        'overwrite_switch': 'Overwrite Switch',
        'freeu': 'FreeU',
        'base_model': 'Model',
        'base_model_hash': 'Model hash',
        'refiner_model': 'Refiner',
        'refiner_model_hash': 'Refiner hash',
        'refiner_switch': 'Refiner switch',
        'lora_hashes': 'Lora hashes',
        'lora_weights': 'Lora weights',
        'created_by': 'User',
        'version': 'Version'
    }

    a1111_to_fooocus = dict(zip(fooocus_to_a1111.values(), fooocus_to_a1111))

    def to_json(self, metadata: str, *, catalog=None) -> dict:
        metadata_prompt = ''
        metadata_negative_prompt = ''

        done_with_prompt = False

        *lines, lastline = metadata.strip().split("\n")
        if len(re_param.findall(lastline)) < 3:
            lines.append(lastline)
            lastline = ''

        for line in lines:
            line = line.strip()
            if line.startswith(f"{self.fooocus_to_a1111['negative_prompt']}:"):
                done_with_prompt = True
                line = line[len(f"{self.fooocus_to_a1111['negative_prompt']}:"):].strip()
            if done_with_prompt:
                metadata_negative_prompt += ('' if metadata_negative_prompt == '' else "\n") + line
            else:
                metadata_prompt += ('' if metadata_prompt == '' else "\n") + line

        found_styles, prompt, negative_prompt = extract_styles_from_prompt(metadata_prompt, metadata_negative_prompt)

        data = {
            'prompt': prompt,
            'negative_prompt': negative_prompt
        }

        for label, value in re_param.findall(lastline):
            key = self.a1111_to_fooocus.get(label)
            if key is None:
                continue
            value = unquote(value)
            # A prompt or model can itself be named "512x512".
            if key == 'resolution':
                size = re_imagesize.fullmatch(value)
                if size:
                    data[key] = str(size.groups())
            else:
                data[key] = value

        # workaround for multiline prompts
        if 'raw_prompt' in data:
            data['prompt'] = data['raw_prompt']
            raw_prompt = data['raw_prompt'].replace("\n", ', ')
            if metadata_prompt != raw_prompt and modules.sdxl_styles.fooocus_expansion not in found_styles:
                found_styles.append(modules.sdxl_styles.fooocus_expansion)

        if 'raw_negative_prompt' in data:
            data['negative_prompt'] = data['raw_negative_prompt']

        data['styles'] = str(found_styles)

        # A step count alone is no reason to activate an LCM LoRA or AYS schedule.
        if 'steps' in data and not data.get('performance'):
            profile = Performance.QUALITY if data['steps'] == str(Steps.QUALITY.value) else Performance.SPEED
            data['performance'] = profile.value

        if 'sampler' in data:
            label = data['sampler']
            if label.endswith(' Karras'):
                label = label.removesuffix(' Karras')
                data.setdefault('scheduler', 'karras')
            # A1111 uses the same label for CPU and GPU noise. Only accept
            # an exact identifier when it agrees with the public sampler label.
            exact = data.pop('fooocus_sampler', None)
            if label and SAMPLERS.get(exact) == label:
                data['sampler'] = exact
            else:
                data['sampler'] = next((key for key, name in SAMPLERS.items() if name and name == label), label)

        hashes = defaultdict(deque)
        for item in data.get('lora_hashes', '').split(','):
            parts = [part.strip() for part in item.split(':')]
            if len(parts) >= 2:
                hashes[parts[0]].append(parts[1])
        # Older images combine name, hash and weight in "Lora hashes".
        weights = data.get('lora_weights') or data.get('lora_hashes', '')
        for index, item in enumerate(weights.split(','), 1):
            parts = [part.strip() for part in item.split(':')]
            if len(parts) == 3 or (len(parts) == 2 and data.get('lora_weights')):
                data[f'lora_combined_{index}'] = f'{parts[0]} : {parts[-1]}'
        return _resolve_models(data, hashes, catalog=catalog)

    def to_string(self, metadata: dict) -> str:
        data = {k: v for _, k, v in metadata}

        width, height = _resolution(data['resolution'])

        method = data['sampler']
        scheduler = data['scheduler']
        label = SAMPLERS.get(method)
        sampler = label or method
        if label and method not in CIVITAI_NO_KARRAS and scheduler == 'karras':
            sampler += ' Karras'

        generation_params = {
            self.fooocus_to_a1111['steps']: self.steps,
            self.fooocus_to_a1111['sampler']: sampler,
            self.fooocus_to_a1111['seed']: data['seed'],
            self.fooocus_to_a1111['resolution']: f'{width}x{height}',
            self.fooocus_to_a1111['guidance_scale']: data['guidance_scale'],
            self.fooocus_to_a1111['base_model']: self.base_model_name,
            self.fooocus_to_a1111['base_model_hash']: self.base_model_hash,

            self.fooocus_to_a1111['performance']: data['performance'],
            self.fooocus_to_a1111['scheduler']: scheduler,
            self.fooocus_to_a1111['vae']: Path(data['vae']).stem,
            # workaround for multiline prompts
            self.fooocus_to_a1111['raw_prompt']: self.raw_prompt,
            self.fooocus_to_a1111['raw_negative_prompt']: self.raw_negative_prompt,
        }

        if label and sum(value == label for value in SAMPLERS.values()) > 1:
            generation_params[self.fooocus_to_a1111['fooocus_sampler']] = method

        if self.refiner_model_name not in ['', 'None']:
            generation_params |= {
                self.fooocus_to_a1111['refiner_model']: self.refiner_model_name,
                self.fooocus_to_a1111['refiner_model_hash']: self.refiner_model_hash
            }

        for key in ['sharpness', 'adm_guidance', 'renderer', 'text_encoder', 'guidance_mode', 'pag_scale', 'deep_cache_profile', 'tomesd_profile',
                    'tiled_detail_upscale', 'adaptive_cfg', 'clip_skip', 'overwrite_switch',
                    'refiner_switch', 'refiner_swap_method', 'freeu', 'composition', 'composition_method', *CPP_FIELDS]:
            if key in data:
                generation_params[self.fooocus_to_a1111[key]] = data[key]

        if len(self.loras) > 0:
            lora_hashes = []
            lora_weights = []
            for index, (lora_name, lora_weight, lora_hash) in enumerate(self.loras):
                # workaround for Fooocus not knowing LoRA name in LoRA metadata
                lora_hashes.append(f'{lora_name}: {lora_hash}')
                lora_weights.append(f'{lora_name}: {lora_weight}')
            lora_hashes_string = ', '.join(lora_hashes)
            lora_weights_string = ', '.join(lora_weights)
            generation_params[self.fooocus_to_a1111['lora_hashes']] = lora_hashes_string
            generation_params[self.fooocus_to_a1111['lora_weights']] = lora_weights_string

        generation_params[self.fooocus_to_a1111['version']] = data['version']

        if modules.config.metadata_created_by != '':
            generation_params[self.fooocus_to_a1111['created_by']] = modules.config.metadata_created_by

        generation_params_text = ", ".join(
            [k if k == v else f'{k}: {quote(v)}' for k, v in generation_params.items() if
             v is not None])
        positive_prompt_resolved = ', '.join(self.full_prompt)
        negative_prompt_resolved = ', '.join(self.full_negative_prompt)
        negative_prompt_text = f"\nNegative prompt: {negative_prompt_resolved}" if negative_prompt_resolved else ""
        return f"{positive_prompt_resolved}{negative_prompt_text}\n{generation_params_text}".strip()


class FooocusMetadataParser(MetadataParser):
    def get_scheme(self) -> MetadataScheme:
        return MetadataScheme.FOOOCUS

    def to_json(self, metadata: dict, *, catalog=None) -> dict:
        hashes = defaultdict(deque)
        loras = metadata.get('loras')
        if isinstance(loras, list):
            for entry in loras:
                if isinstance(entry, (tuple, list)) and len(entry) == 3 and isinstance(entry[0], str):
                    hashes[entry[0]].append(entry[2])
        data = _resolve_models(metadata.copy(), hashes, catalog=catalog)
        if metadata.get('generation_source') == 'External API':
            # Refined Fooocus images store the local checkpoint and its hash as base.
            data['refiner_model'] = data.get('base_model') or 'None'
            data['base_model'] = external_api.API_BASE_MODEL
        return data

    def to_string(self, metadata: list) -> str:
        for li, (label, key, value) in enumerate(metadata):
            # remove model folder paths from metadata
            if key.startswith('lora_combined_'):
                name, weight = value.split(' : ')
                name = Path(name).stem
                value = f'{name} : {weight}'
                metadata[li] = (label, key, value)

        res = {k: v for _, k, v in metadata}

        res['full_prompt'] = self.full_prompt
        res['full_negative_prompt'] = self.full_negative_prompt
        res['steps'] = self.steps
        res['base_model'] = self.base_model_name
        res['base_model_hash'] = self.base_model_hash

        if self.refiner_model_name not in ['', 'None']:
            res['refiner_model'] = self.refiner_model_name
            res['refiner_model_hash'] = self.refiner_model_hash

        res['vae'] = self.vae_name
        res['loras'] = self.loras

        if modules.config.metadata_created_by != '':
            res['created_by'] = modules.config.metadata_created_by

        return json.dumps(dict(sorted(res.items())))


def get_metadata_parser(metadata_scheme: MetadataScheme) -> MetadataParser:
    match metadata_scheme:
        case MetadataScheme.FOOOCUS:
            return FooocusMetadataParser()
        case MetadataScheme.A1111:
            return A1111MetadataParser()
        case _:
            raise NotImplementedError


def _decode_comment(comment):
    if not isinstance(comment, bytes):
        return comment
    if comment.startswith(b'UNICODE\0'):
        payload = comment[8:]
        encoding = 'utf-16' if payload.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-16-be'
        return payload.decode(encoding).rstrip('\0')
    return comment.removeprefix(b'ASCII\0\0\0').decode('utf-8').rstrip('\0')


def read_info_from_image(file) -> tuple[dict | str | None, MetadataScheme | None]:
    if file is None:
        return None, None
    items = file.info or {}
    parameters = items.get('parameters')
    scheme = items.get('fooocus_scheme')
    try:
        if not parameters and items.get('exif'):
            exif = file.getexif()
            # Fooocus historically used the top-level IFD. Other writers use the Exif sub-IFD.
            if 0x9286 not in exif and 0x8769 in exif:
                exif = exif.get_ifd(0x8769)
            parameters = exif.get(0x9286)
            scheme = exif.get(0x927C)
        parameters = _decode_comment(parameters)
    except (OSError, ValueError, TypeError, KeyError):
        return None, None

    if not isinstance(parameters, str) or not parameters.strip():
        return None, None
    try:
        data = json.loads(parameters)
    except (ValueError, RecursionError):
        data = None
    if isinstance(data, dict):
        return data, MetadataScheme.FOOOCUS
    if scheme in ('fooocus', b'fooocus'):
        return None, None
    return parameters, MetadataScheme.A1111


def get_exif(metadata: str | None, metadata_scheme: str):
    exif = Image.Exif()
    # tags see see https://github.com/python-pillow/Pillow/blob/9.2.x/src/PIL/ExifTags.py
    # 0x9286 = UserComment
    if metadata:
        exif[0x9286] = metadata if metadata.isascii() else b'UNICODE\0' + metadata.encode('utf-16-be')
    # 0x0131 = Software
    exif[0x0131] = fooocus_version.full_version
    # 0x927C = MakerNote
    exif[0x927C] = metadata_scheme
    return exif
