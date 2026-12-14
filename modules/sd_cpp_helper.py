"""Isolated worker for the 999f489 stable-diffusion.cpp C API. Standard library only."""
import ctypes as c
import json
import os
from pathlib import Path
import re
import sys


Ptr, String, Int, Size = c.c_void_p, c.c_char_p, c.c_int, c.c_size_t


class Lora(c.Structure):
    _fields_ = [('high_noise', c.c_bool), ('multiplier', c.c_float), ('path', String)]


class Frames(c.Structure):
    _fields_ = [('count', Int), ('frames', c.POINTER(Ptr))]


class Sampling(c.Structure):
    _fields_ = [('number', Int), ('seconds', c.c_float), ('denoised', Frames), ('noisy', Frames)]


class Event(c.Structure):
    _fields_ = [('stage', String), ('detail', String), ('unit', String),
                ('completed', c.c_int64), ('total', c.c_int64), ('data', Ptr)]


class Preview(c.Structure):
    _fields_ = [('mode', String), ('interval', Int), ('denoised', c.c_bool), ('noisy', c.c_bool)]


class ProgressOptions(c.Structure):
    _fields_ = [('console', c.c_bool), ('preview', Preview)]


Progress = c.CFUNCTYPE(None, c.POINTER(Event), Ptr)
Logger = c.CFUNCTYPE(None, Int, String, Ptr)


def load(path):
    # The helper's working directory contains the matching ggml backends.
    # On Windows also search PATH for the existing runtime (including torch/lib).
    lib = c.CDLL(str(path), **({'winmode': 8} if os.name == 'nt' else {}))

    def bind(name, result, *args):
        fn = getattr(lib, 'sd_' + name)
        fn.argtypes, fn.restype = args, result
        return fn

    if bind('commit', String)() != b'999f489':
        raise RuntimeError('Unsupported library version')
    bind('list_devices', Size, String, Size)
    bind('set_log_callback', None, Logger, Ptr, c.c_bool)
    bind('ctx_opt_create', Ptr)
    bind('img_gen_opt_create', Ptr)
    bind('opt_free', None, Ptr)
    for kind, tp in [('int', c.c_int64), ('float', c.c_double), ('string', String), ('bool', c.c_bool)]:
        bind('opt_set_' + kind, Int, Ptr, String, tp)
    bind('opt_set_loras', Int, Ptr, String, c.POINTER(Lora), Size)
    bind('opt_set_floats', Int, Ptr, String, c.POINTER(c.c_float), Size)
    bind('ctx_create', Int, Ptr, c.POINTER(Ptr))
    bind('ctx_free', None, Ptr)
    bind('ctx_set_progress_callback', Int, Ptr, Progress, Ptr, c.POINTER(ProgressOptions))
    bind('generate_image', Int, Ptr, Ptr, c.POINTER(Ptr))
    bind('result_free', None, Ptr)
    bind('result_get_image_count', Size, Ptr)
    bind('result_get_image', Ptr, Ptr, Size)
    bind('tensor_rank', Size, Ptr)
    bind('tensor_dim', c.c_int64, Ptr, Size)
    bind('tensor_type', c.c_int32, Ptr)
    bind('tensor_byte_size', Size, Ptr)
    bind('tensor_data', Ptr, Ptr)
    return lib


def check(status):
    if status:
        raise RuntimeError(f'CPP status {status}')


def options(lib, create, values):
    handle = create()
    if not handle:
        raise MemoryError()
    try:
        for key, value in values.items():
            name = key.encode()
            if key == 'loras':
                items = (Lora * len(value))(*(Lora(False, weight, path.encode()) for path, weight in value))
                check(lib.sd_opt_set_loras(handle, name, items, len(items)))
            elif key == 'sample.sigmas':
                levels = (c.c_float * len(value))(*value)
                check(lib.sd_opt_set_floats(handle, name, levels, len(levels)))
            elif isinstance(value, str):
                check(lib.sd_opt_set_string(handle, name, value.encode()))
            elif isinstance(value, bool):
                check(lib.sd_opt_set_bool(handle, name, value))
            elif isinstance(value, int):
                check(lib.sd_opt_set_int(handle, name, value))
            else:
                check(lib.sd_opt_set_float(handle, name, value))
        return handle
    except BaseException:
        lib.sd_opt_free(handle)
        raise


class Engine:
    def __init__(self, path, send):
        self.lib = load(path)
        self.send = send
        self.ctx = Ptr()
        self.progress = Progress(self._progress)
        self.logger = Logger(self._log)
        self.stats = {}
        self.lib.sd_set_log_callback(self.logger, None, False)
        buf = c.create_string_buffer(16384)
        self.lib.sd_list_devices(buf, len(buf))
        self.devices = [line.split(b'\t')[0].decode('ascii') for line in buf.value.splitlines()]

    def _log(self, level, message, _):
        # Return only fixed diagnostics, never the prompt or a model filename.
        if not message or level < 2:
            return
        if level >= 3 and re.search(rb'can not found lora|invalid lora path|failed to load lora', message, re.I):
            self.stats['lora_error'] = True
        elif (level >= 3 and b'lora' in message.lower()) or b'incompatible LoRA tensors' in message or re.search(
                rb'Only \(\d+ / \d+\) LoRA tensors', message):
            self.stats['lora_warning'] = True
        match = re.search(rb'\b(encode_prompt|sample|vae_decode) completed in ([0-9]+(?:\.[0-9]+)?) (ms|s)\b', message)
        if match:
            key = match[1].decode()
            self.stats[key] = self.stats.get(key, 0.) + float(match[2]) / (1000 if match[3] == b'ms' else 1)

    def _pixels(self, tensor):
        lib = self.lib
        if not tensor or lib.sd_tensor_type(tensor) != 1 or lib.sd_tensor_rank(tensor) != 3:
            raise ValueError('Expected U8 image')
        channels, w, h = (lib.sd_tensor_dim(tensor, i) for i in range(3))
        size = lib.sd_tensor_byte_size(tensor)
        data = lib.sd_tensor_data(tensor)
        if not data or channels != 3 or not (0 < w <= 4096 and 0 < h <= 4096) or size != w*h*3:
            raise ValueError('Invalid image dimensions')
        return w, h, c.string_at(data, size)

    def _progress(self, event, _):
        try:
            item = event.contents
            if item.stage != b'sampling' or item.completed <= 0 or not item.data:
                return
            stats = c.cast(item.data, c.POINTER(Sampling)).contents
            if item.completed == 1:
                self.stats['first'] = stats.seconds
            frames = stats.denoised
            if frames.count:
                self.send('step', item.completed, *self._pixels(frames.frames[0]))
            else:
                self.send('step', item.completed)
        except Exception:
            # Exceptions must never propagate through a C callback.
            self.stats['preview_error'] = True

    def generate(self, context, image, preview):
        lib = self.lib
        self.stats = {}
        if not self.ctx:
            opt = options(lib, lib.sd_ctx_opt_create, context)
            try:
                check(lib.sd_ctx_create(opt, c.byref(self.ctx)))
            finally:
                lib.sd_opt_free(opt)
        settings = ProgressOptions(False, Preview(b'proj' if preview else b'none', 1, True, False))
        check(lib.sd_ctx_set_progress_callback(self.ctx, self.progress, None, c.byref(settings)))
        opt = options(lib, lib.sd_img_gen_opt_create, image)
        result = Ptr()
        try:
            check(lib.sd_generate_image(self.ctx, opt, c.byref(result)))
            if not result or lib.sd_result_get_image_count(result) != 1:
                raise ValueError('Expected one image')
            self.send('image', self.stats, *self._pixels(lib.sd_result_get_image(result, 0)))
        finally:
            lib.sd_result_free(result)
            lib.sd_opt_free(opt)

    def close(self):
        if self.ctx:
            self.lib.sd_ctx_free(self.ctx)
            self.ctx = Ptr()
        self.lib.sd_set_log_callback(Logger(), None, False)


def main():
    # Reserve a separate handle so native console output cannot corrupt the pipe.
    with os.fdopen(os.dup(1), 'wb') as wire:
        os.dup2(2, 1)

        def send(kind, info, width=0, height=0, data=b''):
            wire.write(json.dumps([kind, info, width, height]).encode() + b'\n')
            wire.write(data)
            wire.flush()

        engine = Engine(Path(sys.argv[1]), send)
        try:
            send('ready', engine.devices)
            for line in sys.stdin.buffer:
                engine.generate(**json.loads(line))
        finally:
            engine.close()


if __name__ == '__main__':
    main()
