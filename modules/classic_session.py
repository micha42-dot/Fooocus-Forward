"""One optional, serial Advanced process. Forward owns the queue and UI."""
import atexit
from contextlib import suppress
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time

from modules import classic_source
from modules.classic_worker import receive, send
from modules.sd_cpp import BackendError
from modules.sd_cpp_session import IDLE_SECONDS


def payload(job):
    # The Classic worker handles local models only. Never transfer API credentials.
    fields = {k: v for k, v in vars(job).items()
              if k not in ('args', 'warnings', 'results', 'yields', 'processing', 'last_stop',
                           'fal_api_key', 'replicate_api_key', 'renderer', 'cpp_ucache', 'cpp_tiled_vae')}
    fields.update(fal_api_key='', replicate_api_key='')
    return fields


def setup(folder, config, args):
    paths = {key: os.path.abspath(value) for key, value in vars(config).items()
             if key.startswith('path_') and isinstance(value, str) and os.path.isdir(value)}
    for key in ('checkpoints', 'loras'):
        paths['path_' + key] = [os.path.abspath(p) for p in getattr(config, 'paths_' + key)]
    paths['path_outputs'] = os.path.abspath(config.path_outputs)
    paths['default_black_out_nsfw'] = config.default_black_out_nsfw
    paths['temp_path'] = os.path.abspath(config.temp_path)
    paths['default_max_lora_number'] = getattr(config, 'default_max_lora_number', 5)
    # Share parsed style data only. Keep the executable tree pinned.
    from modules import sdxl_styles
    (folder / 'forward-styles.json').write_text(json.dumps(sdxl_styles.styles), encoding='utf-8')
    settings = folder / 'classic.json'
    settings.write_text(json.dumps(paths), encoding='utf-8')
    env = dict(os.environ, config_path=str(settings), config_example_path=str(folder / 'example.txt'),
               path_outputs=paths['path_outputs'], GRADIO_TEMP_DIR=paths['temp_path'])
    for key in ('FAL_KEY', 'FAL_API_KEY', 'REPLICATE_API_TOKEN', 'REPLICATE_API_KEY'):
        env.pop(key, None)
    cmd = [sys.executable, '-I', '-B', str(Path(__file__).with_name('classic_worker.py').resolve()),
           '--disable-model-download', '--disable-analytics']
    for name in ('disable_image_log', 'disable_metadata', 'disable_offload_from_vram',
                 'disable_clip_cache', 'disable_latent_cache', 'torch_compile', 'disable_xformers',
                 'always_gpu', 'always_high_vram', 'always_normal_vram', 'always_low_vram',
                 'always_no_vram', 'pytorch_deterministic', 'vae_in_cpu', 'all_in_fp16', 'all_in_fp32'):
        if getattr(args, name, False):
            cmd.append('--' + name.replace('_', '-'))
    for name in ('always_cpu', 'vram_policy', 'attention_backend', 'tiled_upscale_batch_size',
                 'sam3_url', 'sam3_timeout', 'clip_cache_size', 'latent_cache_size', 'torch_compile_mode',
                 'torch_compile_profile', 'torch_compile_max_profiles', 'unet_cache', 'tomesd'):
        value = getattr(args, name, None)
        if value is not None and value is not False:
            cmd.extend(['--' + name.replace('_', '-'), str(value)])
    if args.performance_log:
        cmd.extend(['--performance-log', args.performance_log, '--performance-run-label', 'advanced-0.9.4'])
    return cmd, env


def listen(stream, events):
    try:
        while True:
            events.put(receive(stream))
    except EOFError:
        pass
    finally:
        events.put(('closed', None))


class Classic:
    def __init__(self):
        self.process = self.directory = self.timer = self.catalog = None
        self.lock = threading.RLock()

    def _cancel_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self.release()
                print('[Classic] Idle model released.', flush=True)

    def shutdown(self):
        if self.lock.acquire(blocking=False):
            try:
                self.release()
            finally:
                self.lock.release()
        else:
            child = self.process
            if child and child.poll() is None:
                child.kill()

    def release(self):
        with self.lock:
            self._cancel_timer()
            self.catalog = None
            self._close()

    def _close(self):
        child, self.process = self.process, None
        try:
            if child is not None:
                try:
                    if child.poll() is None:
                        send(child.stdin, ['close', None])
                        child.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    child.kill()
                    child.wait()
                finally:
                    # Windows may still report a broken pipe when flushing on close.
                    with suppress(OSError):
                        child.stdin.close()
                    child.stdout.close()
        finally:
            if self.directory:
                self.directory.cleanup()
                self.directory = None

    def start(self, config, args):
        self.release()
        self.directory = tempfile.TemporaryDirectory(prefix='forward-classic-')
        folder = Path(self.directory.name).resolve()
        cache = Path('cache').resolve() / 'classic'
        classic_source.install(folder, cache, os.getenv('FOOOCUS_CLASSIC_PATH'))
        cmd, env = setup(folder, config, args)
        env['FOOOCUS_CLASSIC_CACHE'] = str(cache)
        env.pop('PYTHONPATH', None)
        self.process = subprocess.Popen(cmd, cwd=folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.events = queue.Queue()
        threading.Thread(target=listen, args=(self.process.stdout, self.events), daemon=True).start()

    def render(self, job, config, args, manager):
        with self.lock:
            self._cancel_timer()
            self._render(job, config, args, manager)

    def _render(self, job, config, args, manager):
        started = time.perf_counter()
        cold = self.process is None or self.process.poll() is not None
        try:
            if cold:
                job.yields.append(['preview', (0, 'Checking Fooocus Advanced 0.9.4 ...', None)])
                self.start(config, args)
            if job.last_stop == 'stop':
                self.release()
                return
            fields = payload(job)
            # Forward replaces this list on every model refresh, even if the
            # LoRA count stays the same. Avoid rescanning every warm job.
            catalog = getattr(config, 'lora_filenames', None)
            fields['_forward_refresh'] = not cold and self.catalog is not catalog
            self.catalog = catalog
            fields['_forward_started'] = started
            fields['_forward_cold'] = cold
            send(self.process.stdin, ['render', fields])
            failure = None
            deadline = time.monotonic() + 1800
            stopping = False
            while True:
                with manager.interrupt_processing_mutex:
                    control = job.last_stop
                    if control == 'skip':
                        job.last_stop = False
                if control and not stopping:
                    send(self.process.stdin, [control, None])
                    if control == 'stop':
                        stopping = True
                        deadline = time.monotonic() + 5
                if time.monotonic() > deadline:
                    if stopping:
                        self.release()
                        return
                    raise BackendError(failure or 'Fooocus Advanced stopped responding.')
                try:
                    event, value = self.events.get(timeout=.05)
                except queue.Empty:
                    continue
                if not stopping and failure is None:
                    deadline = time.monotonic() + 1800
                if event == 'closed':
                    raise BackendError(failure or 'Fooocus Advanced exited. Check local model files and the console.')
                if event == 'finish':
                    job.results, job.images_to_enhance_count, stats, job.interrupted = value
                    job.enhance_stats = {int(k): v for k, v in stats.items()}
                    if failure is not None:
                        raise BackendError(failure)
                    if stopping:
                        self.release()
                    else:
                        self.timer = threading.Timer(IDLE_SECONDS, self._expire)
                        self.timer.daemon = True
                        self.timer.start()
                    return
                if event == 'results':
                    job.results = value
                if event == 'error':
                    # The pinned queue always sends finish after an error.
                    # Only finish carries hidden results and Enhance ordering.
                    failure = value
                    deadline = min(deadline, time.monotonic() + 10)
                    continue
                job.yields.append([event, value])
        except Exception as exc:
            self.release()
            if isinstance(exc, BackendError):
                raise
            raise BackendError(f'Cannot run Fooocus Advanced 0.9.4: {exc}') from exc


classic = Classic()
atexit.register(classic.shutdown)
