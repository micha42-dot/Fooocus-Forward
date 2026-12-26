"""A single, bounded CPP model cache for Fooocus's serial generation worker."""
import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import numpy as np


def _idle_seconds(default=60):
    """Hold the warm context across pauses. Non-CPP tasks release it explicitly."""
    raw = (os.environ.get('FOOOCUS_CPP_IDLE') or '').strip()
    if not raw.isdigit():
        return default
    return min(900, max(15, int(raw)))


IDLE_SECONDS = _idle_seconds()
HELPER = Path(__file__).with_name('sd_cpp_helper.py').resolve()


def helper_python():
    # Windows venv python.exe redirects to a second process. Terminating the
    # redirector can leave that process holding the GPU and working directory.
    # This isolated helper uses only the standard library (-I -S).
    if sys.platform == 'win32' and sys.prefix != sys.base_prefix:
        base = getattr(sys, '_base_executable', None)
        if base and os.path.isfile(base):
            return base
    return sys.executable


class RuntimeUnavailable(Exception):
    """The isolated runtime cannot complete this job. The CLI can retry it."""


def library_for(cli):
    if cli.name.lower() not in ('sd-cli', 'sd-cli.exe') or os.environ.get('FOOOCUS_CPP_REUSE') == '0':
        return None
    names = {'win32': 'stable-diffusion.dll', 'darwin': 'libstable-diffusion.dylib'}
    library = cli.with_name(names.get(sys.platform, 'libstable-diffusion.so'))
    return library if library.is_file() and HELPER.is_file() else None


def identity(path):
    path = path.resolve(strict=True)
    stat = path.stat()
    from modules.model_signature import change_time_ns
    return str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, change_time_ns(path, stat)


def prepare(library, req, preview, mmap):
    from modules.sd_cpp import (BackendError, SAMPLERS, UCACHE_THRESHOLD, UCACHE_START, UCACHE_END,
                                VAE_TILE_SIZE, VAE_TILE_OVERLAP)

    # Resolve each weight once. The loaded path and cache identity must agree.
    checkpoint = identity(req.checkpoint)
    vae = identity(req.vae) if req.vae else None
    llm = identity(req.llm) if req.llm else None
    loras = tuple((identity(path), weight) for path, weight in req.loras)
    context = {'model_path': checkpoint[0], 'run_once': False, 'enable_mmap': mmap}
    if vae:
        context['vae_path'] = vae[0]
    schedule_steps, fraction = req.schedule()
    image = {'width': req.width, 'height': req.height, 'seed': req.seed, 'clip_skip': req.clip_skip,
             'prompt': req.prompt, 'negative_prompt': req.negative, 'sample.method': SAMPLERS[req.sampler],
             'sample.steps': schedule_steps, 'sample.guidance.txt_cfg': float(req.cfg)}
    if req.hires:
        w, h = req.output_size
        image.update({'hires.enabled': True, 'hires.upscaler': 'latent', 'hires.target_width': w,
                      'hires.target_height': h, 'hires.steps': req.hires.steps,
                      'hires.denoising_strength': float(req.hires.strength)})
    if req.llm:
        context['diffusion_model_path'] = context.pop('model_path')
        context['llm_path'] = llm[0]
        if not req.auto_fit:
            context['params_backend'] = '*=cpu'
        image.pop('clip_skip')
        image.pop('negative_prompt')
    if req.init_image is not None:
        image['strength'] = fraction
    if req.ucache:
        image.update({'cache.mode': 'ucache', 'cache.reuse_threshold': UCACHE_THRESHOLD,
                      'cache.start_percent': UCACHE_START, 'cache.end_percent': UCACHE_END})
    if req.vae_tiling:
        image['vae_tiling.enabled'] = True
        if req.init_image is None:
            image.update({'vae_tiling.tile_size_w': VAE_TILE_SIZE, 'vae_tiling.tile_size_h': VAE_TILE_SIZE,
                          'vae_tiling.target_overlap': VAE_TILE_OVERLAP})
    if req.loras:
        image['loras'] = [(stamp[0], weight) for stamp, weight in loras]
    if library.name in ('forward-kv.dll', 'forward-detail.dll'):
        # The host library uses the stock CUDA plugin, but has no CUDA driver
        # probe compiled in. Match automatic SM75+ choices on this launcher.
        context.update(attn_type='flash', conv_direct_mode='on')
    elif attention := req.diffusion_attention:
        context['attn_type'] = 'diffusion=' + attention
    if req.conv_direct and library.name not in ('forward-kv.dll', 'forward-detail.dll'):
        # Explicit A/B override; the probe-free kv/detail hosts keep their fixed mode.
        if req.conv_direct == 'vae-off':
            # VAE-only assignment: diffusion keeps the automatic CUDA selection.
            context['conv_direct_mode'] = 'auto,vae=off'
        else:
            context['conv_direct_mode'] = 'auto,diffusion=' + req.conv_direct
    if req.linear_i8:
        # Runtime INT8 GEMMs for the diffusion projections; the host parses the
        # assignment and enables the Hadamard-rotated requantization path.
        context['linear_type'] = 'diffusion=i8'
    if rules := req.unet_quant_rules():
        # Load-time UNet-only weight quantization; text encoders and VAE keep F16.
        context['tensor_type_rules'] = rules
    if req.unbatch_cfg:
        # Two separate UNet calls beat the batched branch pair on consumer GPUs.
        context['batched_cfg'] = False
    if req.spectrum_enabled:
        settings = req.spectrum_options()
        image.update({'cache.mode': 'spectrum', 'cache.spectrum_warmup_steps': settings['warmup'],
                      'cache.spectrum_window_size': settings['window'], 'cache.spectrum_flex_window': settings['flex'],
                      'cache.spectrum_stop_percent': settings['stop']})
    if sample_args := req.sample_args():
        image['sample.args'] = sample_args
    if req.sampler == 'tcd':
        image['sample.eta'] = .3
    levels = req.sigmas(schedule_steps)
    if levels is None:
        image['sample.scheduler'] = req.cpp_scheduler
    else:
        image['sample.sigmas'] = levels
    # Experimental only: allow multiplier changes on an otherwise identical
    # adapter set. Preserve file identities, order, model and placement in the key.
    # An adapter added, removed or replaced always forces a new context.
    adapter_key = loras
    if os.environ.get('FOOOCUS_CPP_LORA_REUSE') == '1' and req.test_speed is None:
        adapter_key = tuple(stamp for stamp, _ in loras)
    key = (identity(library), checkpoint, vae, adapter_key, mmap, context.get('attn_type'),
           context.get('conv_direct_mode'), context.get('linear_type'), context.get('tensor_type_rules'),
           context.get('batched_cfg'), req.detail, req.test_speed is not None,
           req.split_backend, llm, context.get('params_backend'))
    job = dict(context=context, image=image, preview=req.preview_interval if preview else 0,
               masked=req.mask is not None)
    if req.references:
        # Per-request tensors, never part of the warm model key. The helper
        # consumes raw RGB after the optional init image and grayscale mask.
        if len(req.references) > 4 or any(
                not isinstance(p, np.ndarray) or p.ndim != 3 or p.shape[2] != 3 or p.dtype != np.uint8
                or not all(16 <= n <= 4096 for n in p.shape[:2]) for p in req.references):
            raise BackendError('Use up to four RGB reference images with sides between 16 and 4096 pixels.')
        job['ref_sizes'] = [[p.shape[1], p.shape[0]] for p in req.references]
    return key, job


def exchange(process, payload, first, events, source=None, mask=None, references=()):
    """Keep waiting, reading and large prompt writes cancellable by the worker."""
    try:
        if first:
            ready, devices, _, _ = json.loads(process.stdout.readline(4096))
            if ready != 'ready' or not devices:
                raise ValueError()
            events.put(('ready', devices, None))
        process.stdin.write(payload)
        for pixels in (source, mask, *references):
            if pixels is not None:
                process.stdin.write(memoryview(np.ascontiguousarray(pixels)).cast('B'))
        process.stdin.flush()
        last = time.monotonic()
        while True:
            kind, info, w, h = json.loads(process.stdout.readline(4096))
            arrived = time.monotonic()
            if arrived - last > 10.0:
                # Wall-clock gap on the host pipe while the engine keeps sampling:
                # reader starvation, a blocked pipe or preview handling paused.
                # The engine's own phase timers stay clean; only the benchmark
                # wall clock and the progress display absorb the delay.
                print(f'[CPP stall] {arrived - last:.1f}s without host progress before event '
                      f'"{kind} {info}". Engine timers keep counting; check antivirus, '
                      'open Explorer windows on outputs and background disk activity.',
                      flush=True)
            last = arrived
            if kind == 'error':
                events.put(('failed', info, None))
                return
            if kind not in ('step', 'image') or not (0 <= w <= 4096 and 0 <= h <= 4096) or bool(w) != bool(h):
                raise ValueError()
            pixels = None
            if w and h:
                # The subprocess pipe is buffered. Fill the final allocation
                # directly and reject a short read before exposing any pixels.
                pixels = np.empty((h, w, 3), dtype=np.uint8)
                if process.stdout.readinto(pixels) != pixels.nbytes:
                    raise EOFError('Incomplete CPP output')
                if kind == 'step':
                    pixels.setflags(write=False)
            events.put((kind, info, pixels))
            if kind == 'image':
                return
            last = time.monotonic()
    except Exception:
        events.put(('failed', None, None))


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = self.key = self.timer = None
        self._expansion = None
        self.failed_key = None
        self.retry_after = 0

    def take_expansion(self):
        with self.lock:
            model, self._expansion = self._expansion, None
            return model

    def keep_expansion(self, model):
        # The CPU copy lives only as long as the current CPP model. Never
        # retain GPU weights, generated prompts or the previous job's seed.
        with self.lock:
            if (self.process is not None and os.environ.get('FOOOCUS_CPP_EXPANSION') != '0'
                    and model.patcher.current_device.type == 'cpu'):
                self._expansion = model

    def _close(self):
        self._expansion = None
        if self.timer:
            self.timer.cancel()
            self.timer = None
        child, self.process, self.key = self.process, None, None
        if child:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            try:
                child.stdin.close()
            except BrokenPipeError:
                pass  # The worker may have been stopped during a write.
            child.stdout.close()

    def shutdown(self):
        # The daemon worker may still be rendering with the lock held at exit.
        if self.lock.acquire(blocking=False):
            try:
                self._close()
            finally:
                self.lock.release()
        else:
            child = self.process
            if child and child.poll() is None:
                child.kill()

    def before_expansion(self, patcher, manager):
        """Keep warm CPP weights if the text model and inference reserve both fit."""
        device = patcher.load_device
        if self.process is None or device.type == 'cpu':
            return
        if device.type == 'cuda' and os.environ.get('FOOOCUS_CPP_DEVICE') == 'cuda':
            try:
                # Match load_models_gpu's margin. The CUDA driver sees our separate CPP process.
                required = patcher.model_size() * 1.3 + manager.minimum_inference_memory()
                if manager.get_free_memory(device) > required:
                    return
            except (RuntimeError, OSError):
                pass
        self.release()

    def release(self):
        with self.lock:
            self._close()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._close()
                print('[CPP] Idle model released.', flush=True)

    def render(self, library, req, mmap, cancelled, progress, timeout, on_start, warn, preview, record_stage,
               record_counter=None):
        from modules.sd_cpp import BackendError, Cancelled

        with self.lock:
            key, job = prepare(library, req, preview is not None, mmap)
            if self.key != key or (self.process and self.process.poll() is not None):
                self._close()
            # A build without reference tensor lists can still run normal jobs.
            failure_key = (key, bool(req.references))
            if self.failed_key == failure_key and time.monotonic() < self.retry_after:
                return None
            if self.timer:
                self.timer.cancel()
                self.timer = None
            first = self.process is None
            started = time.monotonic()
            payload = json.dumps(job, allow_nan=False).encode() + b'\n'
            profile = None
            if os.environ.get('FOOOCUS_CPP_PROFILE') == '1':
                from modules.sd_cpp_profile import Profile
                profile = Profile()
            try:
                if first:
                    try:
                        self.process = subprocess.Popen(
                            [helper_python(), '-I', '-S', '-B', str(HELPER), str(library)], cwd=library.parent,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            env=dict(os.environ, FOOOCUS_CPP_DETAIL=str(req.detail or 0)),
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    except OSError as exc:
                        raise RuntimeUnavailable('Cannot start helper') from exc
                    self.key = key
                if on_start:
                    on_start(self.process)
                events = queue.SimpleQueue()
                args = (self.process, payload, first, events, req.init_image, req.mask, req.references)
                threading.Thread(target=exchange, args=args, daemon=True).start()
                print('[CPP] Starting local runtime.' if first else '[CPP] Reusing model context.', flush=True)
                frames = 0
                while True:
                    if cancelled():
                        raise Cancelled()
                    if time.monotonic() - started > timeout:
                        raise BackendError('stable-diffusion.cpp timed out.')
                    try:
                        kind, info, pixels = events.get(timeout=.05)
                    except queue.Empty:
                        continue
                    if kind == 'failed':
                        if info:
                            raise RuntimeUnavailable(f'CPP helper stopped during {info}')
                        try:
                            code = self.process.wait(timeout=.2)
                        except subprocess.TimeoutExpired:
                            raise RuntimeUnavailable('CPP helper stopped responding') from None
                        raise RuntimeUnavailable(f'CPP helper stopped, exit {code} (0x{code & 0xffffffff:08X})')
                    if kind == 'ready':
                        # Do not silently run a GPU package on the CPU if backend loading failed.
                        for device in ('cuda', 'vulkan'):
                            if (library.with_name(f'ggml-{device}.dll').is_file()
                                    and not any(name.lower().startswith(device) for name in info)):
                                raise RuntimeUnavailable('GPU backend unavailable')
                        print('[CPP] Available devices:', ', '.join(info), flush=True)
                    elif kind == 'step':
                        if profile:
                            profile.step(info, req.sampling_steps)
                        if preview and pixels is not None:
                            preview(info, pixels)
                            frames += 1
                        else:
                            progress(info)
                    elif kind == 'image':
                        if pixels is None or pixels.shape != (*req.output_size[::-1], 3):
                            raise RuntimeUnavailable('Invalid CPP output')
                        if info.get('lora_error'):
                            raise BackendError('CPP could not load a selected LoRA. Check the file and refresh the list.')
                        if info.get('lora_warning'):
                            warn('CPP reported a LoRA warning. Check the selected adapters.')
                        if preview and not frames:
                            warn('CPP did not return sampling previews.')
                        elapsed = time.monotonic() - started
                        times = [f'total={elapsed:.2f}s']
                        for phase in ('encode_prompt', 'vae_encode', 'sample', 'vae_decode', 'first'):
                            if phase in info:
                                times.append(f'{phase}={info[phase]:.2f}s')
                                if record_stage and phase != 'first':
                                    record_stage('sd_cpp_' + phase, info[phase])
                        if 'first' in info and record_stage:
                            record_stage('sd_cpp_first_step', info['first'])
                        if 'step_mean' in info:
                            times.append(f"steps 2-{req.sampling_steps} avg={info['step_mean']:.3f}s")
                            if record_stage:
                                record_stage('sd_cpp_step_mean', info['step_mean'])
                        if req.cfg_cutoff:
                            if not info.get('schedule_confirmed'):
                                warn('CPP did not confirm the requested CFG schedule. Check the installed runtime.')
                            if 'guided_mean' in info and 'positive_mean' in info:
                                print(f"[CPP speed] CFG schedule confirmed={bool(info.get('schedule_confirmed'))}, "
                                      f"steps 2-{req.cfg_cutoff} avg={info['guided_mean']:.3f}s, "
                                      f"steps {req.cfg_cutoff + 1}-{req.steps} avg={info['positive_mean']:.3f}s",
                                      flush=True)
                        if req.test_speed is not None:
                            if req.detail is not None:
                                hits = info.get('detail_hits', 0)
                                print(f'[Detail] Filter applications={hits}', flush=True)
                                if bool(hits) != bool(req.detail):
                                    raise BackendError('The CPP detail filter did not match the selected variant.')
                            attention = req.diffusion_attention
                            if first and attention and not info.get(attention):
                                name = {'sage': 'SageAttention', 'int8': 'INT8'}[attention]
                                raise BackendError(f'{name} was not confirmed by the CUDA runtime.')
                            if req.spectrum_enabled and not info.get('spectrum_skipped'):
                                raise BackendError('The runtime did not confirm any Spectrum forecasts.')
                        if first and req.diffusion_attention and req.test_speed is None and not info.get(req.diffusion_attention):
                            warn(f'CPP could not confirm {req.diffusion_attention} attention for this context.')
                        if req.spectrum_enabled:
                            from modules.sd_cpp_helper import report_spectrum
                            report_spectrum(info)
                        if req.ucache and 'ucache_skipped' in info:
                            print(f"[CPP] UCache skipped {info['ucache_skipped']}/{req.steps} steps.", flush=True)
                        if library.name == 'forward-kv.dll':
                            from modules.sd_cpp_helper import report_kv
                            report_kv(info)
                        if profile:
                            profile.report(info, req)
                        print('[CPP] Timings:', ', '.join(times), flush=True)
                        if record_counter:
                            record_counter('cpp_context_start' if first else 'cpp_context_reuse')
                        self.timer = threading.Timer(IDLE_SECONDS, self._expire)
                        self.timer.daemon = True
                        self.timer.start()
                        return pixels
            except RuntimeUnavailable as exc:
                self._close()
                if cancelled():
                    raise Cancelled()
                self.failed_key = failure_key
                self.retry_after = time.monotonic() + 300
                if req.test_speed is not None:
                    raise BackendError(f'Detail comparison stopped ({exc}). Check the CUDA package.') from exc
                warn(f'CPP model reuse unavailable ({exc}). Retrying with sd-cli.')
                return None
            except BaseException:
                self._close()
                raise
            finally:
                if profile:
                    profile.close()


session = Session()
atexit.register(session.shutdown)
