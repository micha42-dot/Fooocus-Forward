import hashlib
import json
import os
import platform
import re
import sys
import threading
import time
from datetime import datetime, timezone

from modules.composition import active_boxes
from modules.external_api import API_BASE_MODEL


_state = threading.local()


class ComparisonMemory:
    """Sample the Fooocus process and this render's sd-cli, excluding unrelated children."""
    def __init__(self):
        import psutil
        self.parent = psutil.Process()
        self.child = None
        self.peak = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True, name='SDXL comparison RAM')
        self.thread.start()

    def _sample(self):
        import psutil
        while True:
            try:
                rss = self.parent.memory_info().rss
                child = self.child
                if child and child.poll() is None:
                    rss += psutil.Process(child.pid).memory_info().rss
                self.peak = max(self.peak, rss)
            except (psutil.Error, OSError):
                pass  # The child can exit between poll() and memory_info().
            if self.done.wait(.2):
                return

    def finish(self):
        self.done.set()
        self.thread.join()
        return self.peak / (1024 * 1024)


def _round(value):
    return round(float(value), 6)


def _prompt_hash(prompt: str, negative_prompt: str) -> str:
    text = f'{prompt}\0{negative_prompt}'.encode('utf-8', errors='replace')
    return hashlib.sha256(text).hexdigest()[:16]


def _settings_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def _gpu_details(torch):
    if torch is None:
        return {'device': None, 'cuda': None}
    if not torch.cuda.is_available():
        return {'device': 'cpu', 'cuda': None}
    try:
        device = torch.cuda.current_device()
        return {'device': torch.cuda.get_device_name(device), 'cuda': torch.version.cuda}
    except Exception:
        return {'device': 'cuda', 'cuda': torch.version.cuda}


class GenerationMetrics:
    def __init__(self, task, label: str):
        self.started = time.perf_counter()
        # Observe the worker's runtime. Standalone reports should not initialize torch.
        torch = sys.modules.get('torch')
        self.record = {
            'schema': 2,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'label': label,
            'status': 'running',
            'workload': {
                'prompt_hash': _prompt_hash(task.prompt, task.negative_prompt),
                'styles': list(task.style_selections),
                'composition_hash': _settings_hash(active_boxes(task.composition)),
                'translate': task.translate_prompts,
                'ordered_wildcards': task.read_wildcards_in_order,
                'disable_seed_increment': task.disable_seed_increment,
                'seed': task.seed,
                'model': task.base_model_name,
                'refiner': task.refiner_model_name,
                'refiner_swap': task.refiner_swap_method,
                'performance': task.performance_selection.value,
                'resolution': task.aspect_ratios_selection,
                'images': task.image_number,
                'steps': task.steps,
                'sampler': task.sampler_name,
                'scheduler': task.scheduler_name,
                'cfg': task.cfg_scale,
                'guidance_mode': getattr(task, 'guidance_mode', 'Standard'),
                'pag_scale': getattr(task, 'pag_scale', 3.0),
                'deep_cache_profile': getattr(task, 'deep_cache_profile', 'off'),
                'tomesd_profile': getattr(task, 'tomesd_profile', 'off'),
                'clip_skip': task.clip_skip,
                'vae': task.vae_name,
                'loras': [[str(name), float(weight)] for name, weight in task.loras],
                'input_image': bool(task.input_image_checkbox),
                'uov_method': task.uov_method,
                'enhance': bool(task.enhance_checkbox),
            },
            'environment': {
                'python': platform.python_version(),
                'torch': getattr(torch, '__version__', None),
                **_gpu_details(torch),
            },
            'configuration': {},
            'stages': {},
            'counters': {},
            'images': [],
        }

        workload = self.record['workload']
        if task.base_model_name == API_BASE_MODEL:
            workload.update(api_provider=task.api_provider, api_model=task.api_model,
                            api_enhance_prompt=task.api_enhance_prompt, api_creativity=task.api_creativity)
            if task.refiner_model_name != 'None':
                workload['api_refine_strength'] = task.api_refine_strength
        if task.enhance_checkbox:
            workload['enhance_hash'] = _settings_hash([
                task.enhance_ctrls, task.enhance_uov_method, task.enhance_uov_processing_order,
                task.enhance_uov_prompt_type, task.save_final_enhanced_image_only])

        import args_manager

        args = args_manager.args
        self.record['configuration'] = {
            'renderer': getattr(task, 'renderer', 'Fooocus'),
            'attention_backend': getattr(args, 'attention_backend', 'legacy'),
            'torch_compile': getattr(args, 'torch_compile', False),
            'torch_compile_mode': getattr(args, 'torch_compile_mode', 'default'),
            'torch_compile_profile': getattr(args, 'torch_compile_profile', 'dynamic'),
            'unet_cache': getattr(args, 'unet_cache', 'off'),
            'deep_cache_default': getattr(args, 'unet_cache', 'off'),
            'tomesd_default': getattr(args, 'tomesd', 'off'),
            'vram_policy': getattr(args, 'vram_policy', 'auto'),
        }
        model_management = sys.modules.get('ldm_patched.modules.model_management')
        if model_management is not None and hasattr(model_management, 'active_attention_backend'):
            self.record['configuration']['active_attention_backend'] = model_management.active_attention_backend()
        self._measure_vram = (self.record['configuration']['renderer'] == 'Fooocus'
                              and torch is not None and torch.cuda.is_available())
        if self._measure_vram:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        self._clip_stats_start = None
        if torch is not None:
            try:
                from modules.clip_cache import get_clip_cache
                self._clip_stats_start = get_clip_cache().stats()
            except Exception:
                pass
        self.memory = None
        if getattr(task, 'comparison_id', None):
            self.comparison_times = task.comparison_times
            self.record['comparison_id'] = task.comparison_id
            workload['model_hash'] = task.comparison_model_hash
            suffix = 'native' if task.renderer == 'Fooocus' else 'cpp'
            self.record['label'] = f'{label}/{suffix}'
            self.memory = ComparisonMemory()

    def stage(self, name: str, seconds: float):
        stages = self.record['stages']
        stages[name] = _round(stages.get(name, 0.0) + seconds)

    def counter(self, name: str, value: int = 1):
        counters = self.record['counters']
        counters[name] = int(counters.get(name, 0) + value)

    def image(self, path: str, array):
        pixels = memoryview(array)
        # hashlib accepts contiguous image buffers directly. Cropped/strided
        # views still need the same C-order byte sequence as earlier records.
        digest = hashlib.sha256(pixels if pixels.c_contiguous else pixels.tobytes()).hexdigest()
        self.record['images'].append({
            'path': os.path.abspath(path),
            'sha256': digest,
            'shape': list(array.shape),
        })

    def finish(self, status: str):
        self.record['status'] = status
        self.record['total_seconds'] = _round(time.perf_counter() - self.started)
        if self.memory is not None:
            peak = self.memory.finish()
            if peak:
                self.record['peak_rss_mb'] = _round(peak)
            # Use the same time as the gallery. An optional grid is built after the second pass.
            if self.comparison_times and self.comparison_times[-1][0] == self.record['configuration']['renderer']:
                self.record['total_seconds'] = _round(self.comparison_times[-1][1])
        if self._clip_stats_start is not None:
            try:
                from modules.clip_cache import get_clip_cache
                clip_stats = get_clip_cache().stats()
                self.record['counters']['clip_cache_hits'] = clip_stats['hits'] - self._clip_stats_start['hits']
                self.record['counters']['clip_cache_misses'] = clip_stats['misses'] - self._clip_stats_start['misses']
            except Exception:
                pass
        # PyTorch's allocator cannot observe a separate sd-cli process.
        if self._measure_vram:
            try:
                import torch
                self.record['peak_vram_mb'] = _round(torch.cuda.max_memory_allocated() / (1024 * 1024))
            except Exception:
                pass
        return self.record


def _configured_path():
    import args_manager

    configured = getattr(args_manager.args, 'performance_log', None)
    if configured is None:
        return None
    if os.path.isabs(configured):
        return configured

    import modules.config
    return os.path.join(modules.config.path_outputs, configured)


def begin_generation(task):
    try:
        path = _configured_path()
        if path is None:
            _state.metrics = None
            return None

        import args_manager
        label = getattr(args_manager.args, 'performance_run_label', 'default')
        if hasattr(task, 'split_files'):
            from modules.sd_cpp import FLUX3_KLEIN, FLUX_KLEIN, KREA_TURBO, Z_IMAGE
            prefix = {FLUX3_KLEIN: 'flux3-klein-', FLUX_KLEIN: 'flux2-klein-4b-',
                      Z_IMAGE: 'z-image-turbo-', KREA_TURBO: 'krea2-turbo-'}[task.renderer]
            label = prefix + os.environ.get('FOOOCUS_CPP_DEVICE', 'cpp')
        _state.metrics = GenerationMetrics(task, label)
        return _state.metrics
    except Exception as error:
        _state.metrics = None
        print(f'[Performance] Benchmark logging is unavailable: {error}')
        return None


def current_metrics():
    return getattr(_state, 'metrics', None)


def _inpaint_runtime(executable):
    """Identify the separate Fooocus binary without storing private paths or prompts."""
    from pathlib import Path
    from modules.model_signature import calculate_sha256, inspect_header

    path = Path(executable)
    folder = path.parent.name.lower()
    if not re.fullmatch(r'(?:cuda|vulkan|cpu)(?:-[0-9]+)?', folder):
        folder = 'custom'
    try:
        # The same companion can ship in several versioned runtime folders.
        # Cache the digest only while this executable's file signature matches.
        digest = inspect_header(path, calculate_sha256)
    except OSError:
        digest = 'unavailable'
    return folder, digest


def track_renderer(process, *, inpaint=False):
    metrics = current_metrics()
    if metrics is not None and metrics.memory is not None:
        metrics.memory.child = process
    if inpaint:
        folder, digest = _inpaint_runtime(process.args[0])
        print(f'[CPP inpaint] Separate Fooocus companion, folder={folder}, SHA-256={digest}', flush=True)
    if metrics is None:
        return
    record = metrics.record
    config = record['configuration']
    if inpaint:
        metrics.counter('cpp_inpaint_companion_calls')
        config.setdefault('cpp_launcher_label', record['label'])
        config['cpp_inpaint_companion_folder'] = folder
        config['cpp_inpaint_companion_sha256'] = digest
    else:
        metrics.counter('cpp_main_calls')
    if 'cpp_inpaint_companion_sha256' in config:
        # Mixed jobs can start with either engine, including a main pass
        # followed by Enhance or a companion pass followed by refinement.
        companion = 'fooocus-inpaint-' + config['cpp_inpaint_companion_sha256'][:12]
        if record['counters'].get('cpp_main_calls'):
            record['label'] = f"{config['cpp_launcher_label']}+{companion}"
        else:
            device = config['cpp_inpaint_companion_folder'].split('-')[0]
            record['label'] = f'{device}-{companion}'


def record_stage(name: str, seconds: float):
    metrics = current_metrics()
    if metrics is not None:
        metrics.stage(name, seconds)


def update_workload(**values):
    metrics = current_metrics()
    if metrics is not None:
        metrics.record['workload'].update(values)


def record_prompts(tasks):
    if current_metrics() is not None:
        update_workload(resolved_prompt_hash=_settings_hash([
            (task['task_seed'], task['styles'], task['positive'], task['negative']) for task in tasks
        ]))


def record_composition(composition):
    metrics = current_metrics()
    if metrics is not None:
        metrics.record['workload'].setdefault('resolved_composition_hashes', []).append(
            _settings_hash(active_boxes(composition)))


def record_counter(name: str, value: int = 1):
    metrics = current_metrics()
    if metrics is not None:
        metrics.counter(name, value)


def record_image(path: str, array):
    metrics = current_metrics()
    if metrics is not None:
        metrics.image(path, array)


def finish_generation(status: str = 'complete'):
    metrics = current_metrics()
    _state.metrics = None
    if metrics is None:
        return None

    try:
        record = metrics.finish(status)
        path = _configured_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'a', encoding='utf-8') as output:
            output.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
        print(f'[Performance] Benchmark record appended to {path}')
        return record
    except Exception as error:
        print(f'[Performance] Could not write benchmark record: {error}')
        return None
