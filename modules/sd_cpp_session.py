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


IDLE_SECONDS = 60
HELPER = Path(__file__).with_name('sd_cpp_helper.py').resolve()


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
    return str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns


def prepare(library, req, preview, mmap):
    from modules.sd_cpp import SAMPLERS, SCHEDULERS, custom_sigmas

    context = {'model_path': str(req.checkpoint.resolve()), 'run_once': False, 'enable_mmap': mmap}
    if req.vae:
        context['vae_path'] = str(req.vae.resolve())
    image = {'width': req.width, 'height': req.height, 'seed': req.seed, 'clip_skip': req.clip_skip,
             'prompt': req.prompt, 'negative_prompt': req.negative, 'sample.method': SAMPLERS[req.sampler],
             'sample.steps': req.steps, 'sample.guidance.txt_cfg': float(req.cfg)}
    if req.loras:
        image['loras'] = [(str(path.resolve()), weight) for path, weight in req.loras]
    if req.sampler == 'dpmpp_2m_sde_gpu':
        image['sample.args'] = 'brownian_tree_rng=cuda'
    if req.sampler == 'tcd':
        image['sample.eta'] = .3
    levels = custom_sigmas(req.scheduler, req.steps, req.sampler)
    if levels is None:
        image['sample.scheduler'] = SCHEDULERS[req.scheduler]
    else:
        image['sample.sigmas'] = levels
    key = (identity(library), identity(req.checkpoint), identity(req.vae) if req.vae else None,
           tuple((identity(path), weight) for path, weight in req.loras), mmap)
    return key, dict(context=context, image=image, preview=preview)


def exchange(process, payload, first, events):
    """Keep waiting, reading and large prompt writes cancellable by the worker."""
    try:
        if first:
            ready, devices, _, _ = json.loads(process.stdout.readline(4096))
            if ready != 'ready' or not devices:
                raise ValueError()
            events.put(('ready', devices, None))
        process.stdin.write(payload)
        process.stdin.flush()
        while True:
            kind, info, w, h = json.loads(process.stdout.readline(4096))
            if kind not in ('step', 'image') or not (0 <= w <= 4096 and 0 <= h <= 4096):
                raise ValueError()
            pixels = None
            if w and h:
                raw = process.stdout.read(w*h*3)
                pixels = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
            events.put((kind, info, pixels))
            if kind == 'image':
                return
    except Exception:
        events.put(('failed', None, None))


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = self.key = self.timer = None
        self.failed_key = None
        self.retry_after = 0

    def _close(self):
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

    def release(self):
        with self.lock:
            self._close()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._close()
                print('[CPP] Idle model released.', flush=True)

    def render(self, library, req, mmap, cancelled, progress, timeout, on_start, warn, preview, record_stage):
        from modules.sd_cpp import BackendError, Cancelled

        with self.lock:
            key, job = prepare(library, req, preview is not None, mmap)
            if self.key != key or (self.process and self.process.poll() is not None):
                self._close()
            if self.failed_key == key and time.monotonic() < self.retry_after:
                return None
            if self.timer:
                self.timer.cancel()
                self.timer = None
            first = self.process is None
            started = time.monotonic()
            payload = json.dumps(job, allow_nan=False).encode() + b'\n'
            try:
                if first:
                    try:
                        self.process = subprocess.Popen(
                            [sys.executable, '-I', '-S', '-B', str(HELPER), str(library)], cwd=library.parent,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    except OSError as exc:
                        raise RuntimeUnavailable('Cannot start helper') from exc
                    self.key = key
                if on_start:
                    on_start(self.process)
                events = queue.SimpleQueue()
                threading.Thread(target=exchange, args=(self.process, payload, first, events), daemon=True).start()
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
                        raise RuntimeUnavailable('CPP helper stopped')
                    if kind == 'ready':
                        # Do not silently run a GPU package on the CPU if backend loading failed.
                        for device in ('cuda', 'vulkan'):
                            if (library.with_name(f'ggml-{device}.dll').is_file()
                                    and not any(name.lower().startswith(device) for name in info)):
                                raise RuntimeUnavailable('GPU backend unavailable')
                        print('[CPP] Available devices:', ', '.join(info), flush=True)
                    elif kind == 'step':
                        if preview and pixels is not None:
                            preview(info, pixels)
                            frames += 1
                        else:
                            progress(info)
                    elif kind == 'image':
                        if pixels is None or pixels.shape != (req.height, req.width, 3):
                            raise RuntimeUnavailable('Invalid CPP output')
                        if info.get('lora_error'):
                            raise BackendError('CPP could not load a selected LoRA. Check the file and refresh the list.')
                        if info.get('lora_warning'):
                            warn('CPP reported a LoRA warning. Check the selected adapters.')
                        if preview and not frames:
                            warn('CPP did not return sampling previews.')
                        elapsed = time.monotonic() - started
                        times = [f'total={elapsed:.2f}s']
                        for phase in ('encode_prompt', 'sample', 'vae_decode', 'first'):
                            if phase in info:
                                times.append(f'{phase}={info[phase]:.2f}s')
                                if record_stage and phase != 'first':
                                    record_stage('sd_cpp_' + phase, info[phase])
                        print('[CPP] Timings:', ', '.join(times), flush=True)
                        self.timer = threading.Timer(IDLE_SECONDS, self._expire)
                        self.timer.daemon = True
                        self.timer.start()
                        return pixels
            except RuntimeUnavailable as exc:
                self._close()
                if cancelled():
                    raise Cancelled()
                self.failed_key = key
                self.retry_after = time.monotonic() + 300
                warn(f'CPP model reuse unavailable ({exc}). Retrying with sd-cli.')
                return None
            except BaseException:
                self._close()
                raise


session = Session()
atexit.register(session.shutdown)
