"""Isolated worker for the stable-diffusion.cpp C API (1307, 1265, 1247 and 1243). Standard library only."""
import ctypes as c
import json
import os
from pathlib import Path
import re
import sys


Ptr, String, Int, Size = c.c_void_p, c.c_char_p, c.c_int, c.c_size_t

# Current official runtime pin. Older commits remain accepted for existing
# installations; packaging and workflow checks share these two constants.
CPP_VERSION = '1265'
CPP_COMMIT_BYTES = b'7138cbe'
CPP_COMMIT = CPP_COMMIT_BYTES.decode('ascii')
TEST_VERSION = '1307'
TEST_COMMIT = '0a45f1e'
WORKFLOW_COMMITS = (CPP_COMMIT, TEST_COMMIT)
SUPPORTED_COMMITS = (b'999f489', b'bb5af6a', CPP_COMMIT_BYTES, TEST_COMMIT.encode('ascii'))


class Lora(c.Structure):
    _fields_ = [('high_noise', c.c_bool), ('multiplier', c.c_float), ('path', String)]


class Frames(c.Structure):
    _fields_ = [('count', Int), ('frames', c.POINTER(Ptr))]


class Sampling(c.Structure):
    _fields_ = [('sample_pass', Int), ('seconds', c.c_float), ('denoised', Frames), ('noisy', Frames)]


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

    # 1307 adds optional preload support without changing the existing ABI.
    commit = bind('commit', String)()
    if commit not in SUPPORTED_COMMITS:
        raise RuntimeError('Unsupported library version')
    expected = os.environ.get('FOOOCUS_CPP_RUNTIME_TAG')
    if expected and path.name == 'stable-diffusion.dll' and commit.decode('ascii') != expected:
        raise RuntimeError('The selected CPP runtime and its DLL do not match')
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
    bind('result_get_generation_info', String, Ptr, Size)
    bind('result_get_image', Ptr, Ptr, Size)
    bind('tensor_create', Ptr, c.c_int32, Size, c.POINTER(c.c_int64), Ptr, Size)
    bind('tensor_free', None, Ptr)
    bind('opt_set_tensor', Int, Ptr, String, Ptr)
    if hasattr(lib, 'sd_opt_set_tensors'):
        bind('opt_set_tensors', Int, Ptr, String, c.POINTER(Ptr), Size)
    bind('tensor_rank', Size, Ptr)
    bind('tensor_dim', c.c_int64, Ptr, Size)
    bind('tensor_type', c.c_int32, Ptr)
    bind('tensor_byte_size', Size, Ptr)
    bind('tensor_data', Ptr, Ptr)
    return lib


def check(status):
    if status:
        raise RuntimeError(f'CPP status {status}')


def _set_images(lib, handle, name, images, *, multiple=False):
    # sd_opt_set_tensor(s) retain immutable U8 storage. Release the caller's
    # references even if creating a later tensor or setting the list fails.
    tensors = (Ptr * len(images))()
    try:
        for index, (width, height, channels, raw) in enumerate(images):
            shape = (c.c_int64 * 3)(channels, width, height)
            tensors[index] = lib.sd_tensor_create(1, 3, shape, raw, len(raw))
            if not tensors[index]:
                raise ValueError('Invalid CPP source image')
        if multiple:
            check(lib.sd_opt_set_tensors(handle, name, tensors, len(tensors)))
        else:
            check(lib.sd_opt_set_tensor(handle, name, tensors[0]))
    finally:
        for tensor in tensors:
            if tensor:
                lib.sd_tensor_free(tensor)


def options(lib, create, values):
    handle = create()
    if not handle:
        raise MemoryError()
    try:
        for key, value in values.items():
            name = key.encode()
            if key in ('init_image', 'mask_image'):
                channels = 3 if key == 'init_image' else 1
                _set_images(lib, handle, name, [(values['width'], values['height'], channels, value)])
            elif key == 'ref_images':
                _set_images(lib, handle, name, value, multiple=True)
            elif key == 'loras':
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


def collect_profile(stats, message):
    """Collect only known counters from build 999f489, never free-form messages."""
    if message.startswith(b'batching compatible positive and negative UNet branches'):
        stats['batch'] = True
    elif message.startswith(b'conditioning cache hit'):
        stats['hits'] = stats.get('hits', 0) + 1
    elif message.startswith(b'Using SageAttention in the diffusion model'):
        stats['sage'] = True
    elif message.startswith(b'Using INT8 attention in the diffusion model'):
        stats['int8'] = True
    elif message.startswith(b'LoRA apply mode: '):
        stats['lora_mode'] = 'merge' if b'mode: merge' in message else 'forward'
    elif message.startswith((b'flash attention auto:', b'conv2d direct auto:')):
        match = re.match(rb'(flash attention|conv2d direct) auto: (CUDA\d+) -> (on|off)\b', message)
        if match:
            key = 'flash' if match[1] == b'flash attention' else 'conv2d'
            stats[key] = (match[2] + b' ' + match[3]).decode('ascii')
    elif b'CUDA graph warmup' in message and message.startswith(b'ggml:'):
        key = 'graph_reset' if b'warmup reset' in message else 'graph_warmup'
        stats[key] = stats.get(key, 0) + 1


def collect_sampling(stats, message):
    if b'compute buffer size:' in message:
        match = re.search(rb'compute buffer size: ([0-9.]+) MB\(VRAM\) on CUDA\d+ \(peak across (\d+) segment', message)
        if match:
            stats['workspace_mib'] = max(stats.get('workspace_mib', 0), float(match[1]))
            stats['segments'] = max(stats.get('segments', 0), int(match[2]))
    elif b'segmented execution (first graph' in message:
        match = re.search(rb'first graph, (\d+) segments\), ([0-9.]+) MiB read from model files, ([0-9.]+) MiB uploaded', message)
        if match:
            stats['segments'] = max(stats.get('segments', 0), int(match[1]))
            stats['first_graph_read_mib'] = float(match[2])
            stats['first_graph_upload_mib'] = float(match[3])
    elif message.startswith(b'weight residency staged compute params'):
        match = re.search(rb'params \(\s*([0-9.]+) MB, [^)]+\) to CUDA\d+', message)
        if match:
            stats['staging_mib'] = round(stats.get('staging_mib', 0.) + float(match[1]), 2)
    elif message.startswith(b'weight residency evicted ') and b'on CUDA' in message:
        stats['eviction_events'] = stats.get('eviction_events', 0) + 1


def measure_schedule(stats, image, times, program):
    """Validate the actual CFG call in the generated DGL. Never forward the source or prompts."""
    spec = re.search(r'(?:^|,)guidance_schedule=[^,]+?x(\d+)\+1x(\d+)$', image.get('sample.args', ''))
    if not spec:
        return
    split, tail = map(int, spec.groups())
    if split < 2 or tail < 1 or split + tail != image['sample.steps']:
        return
    match = re.search(rb'(?m)^\s*guided\s*=\s*cfg\([^\n]*?\bschedule\s*=\s*(\[[0-9eE+., \-]+\])', program or b'')
    if match:
        try:
            values = json.loads(match[1])
            stats['schedule_confirmed'] = (
                len(values) == split + tail and values[split:] == [1.] * tail
                and all(abs(v - image['sample.guidance.txt_cfg']) < 1e-4 for v in values[:split]))
        except (ValueError, TypeError):
            pass
    if len(times) == split + tail:
        stats['guided_mean'] = sum(times[1:split]) / (split - 1)
        stats['positive_mean'] = sum(times[split:]) / tail


def collect_spectrum(stats, message):
    # The DGL path in 999f489 reports evaluations, which may differ from
    # logical steps. Older paths report steps. Preserve the native unit.
    if message.startswith(b'Spectrum enabled'):
        stats['spectrum'] = True
    match = re.match(rb'Spectrum reused (\d{1,5})/(\d{1,5}) predictor evaluations\b', message)
    if not match:
        match = re.match(rb'Spectrum skipped (\d{1,5})/(\d{1,5}) steps\b', message)
    if match and 0 <= int(match[1]) <= int(match[2]) and int(match[2]):
        stats['spectrum_skipped'] = int(match[1])
        stats['spectrum_total'] = int(match[2])
        stats['spectrum_unit'] = 'evaluations' if message.startswith(b'Spectrum reused') else 'steps'


def report_spectrum(stats):
    count = 'unavailable'
    if 'spectrum_total' in stats:
        count = f"{stats['spectrum_skipped']}/{stats['spectrum_total']} {stats['spectrum_unit']}"
    print(f"[CPP speed] Spectrum forecasts={count}", flush=True)


def collect_kv(stats, message):
    """Keep only fixed KV counters and lengths, never prompt contents."""
    hit = re.match(rb'Forward KV hit: slot=([01]), projections=(\d{1,4})\b', message)
    if hit:
        count = int(hit[2])
        key = 'kv_hits_' + hit[1].decode('ascii')
        stats[key] = stats.get(key, 0) + count
        stats['kv_reused'] = stats.get('kv_reused', 0) + count
        return
    store = re.match(rb'Forward KV store: slot=([01]), tokens=(\d{1,4})\b', message)
    if store:
        stats['kv_tokens_' + store[1].decode('ascii')] = int(store[2])
        return
    skip = re.match(rb'Forward KV skip: tokens=(\d{1,7}), reason=(budget|slots)\b', message)
    if skip:
        key = 'kv_skip_' + skip[2].decode('ascii')
        stats[key] = stats.get(key, 0) + 1
        stats[key + '_tokens'] = int(skip[1])


def report_kv(stats):
    fields = [f"Reused projections={stats.get('kv_reused', 0)}"]
    for slot in ('0', '1'):
        tokens = stats.get('kv_tokens_' + slot)
        hits = stats.get('kv_hits_' + slot, 0)
        if tokens or hits:
            fields.append(f"slot {slot} ({tokens or '?'} tokens)={hits}")
    for reason in ('budget', 'slots'):
        key = 'kv_skip_' + reason
        if key in stats:
            fields.append(f"skipped ({reason})={stats[key]}, last tokens={stats[key + '_tokens']}")
    print('[CPP KV] ' + ', '.join(fields), flush=True)


class Engine:
    def __init__(self, path, send):
        self.profile = os.environ.get('FOOOCUS_CPP_PROFILE') == '1'
        self.sampling = False
        self.step_times = []
        # Profiling only: load, encode, first, steps, decode.
        self.phase = 'load'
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
        if not message:
            return
        if not getattr(self, 'profile', False) and message.startswith(b'Using '):
            collect_profile(self.stats, message)
        if getattr(self, 'profile', False):
            collect_profile(self.stats, message)
            if self.sampling:
                collect_sampling(self.stats, message)
            # Attribute transfers and segment switches to the current phase:
            # model load, prompt encoding, first UNet call, later steps, VAE decode.
            # A phase without recorded counters stays absent instead of empty.
            phase = getattr(self, 'phase', 'load')
            scratch = {}
            collect_sampling(scratch, message)
            if scratch:
                collect_sampling(self.stats.setdefault('phases', {}).setdefault(phase, {}), message)
            if phase in ('load', 'encode') and message.startswith(b'sampling started:'):
                self.phase = 'first'
        if level < 2:
            return
        if message.startswith(b'Spectrum '):
            collect_spectrum(self.stats, message)
            return
        if message.startswith(b'UCache '):
            skipped = re.match(rb'UCache skipped (\d{1,5})/', message)
            if skipped:
                self.stats['ucache_skipped'] = int(skipped[1])
            elif message.startswith(b'UCache completed without skipping steps'):
                self.stats['ucache_skipped'] = 0
            return
        if message.startswith(b'Forward detail applied'):
            self.stats['detail_hits'] = self.stats.get('detail_hits', 0) + 1
            return
        if message.startswith(b'Forward KV '):
            collect_kv(self.stats, message)
            return
        if level >= 3 and re.search(rb'can not found lora|invalid lora path|failed to load lora', message, re.I):
            self.stats['lora_error'] = True
        elif (level >= 3 and b'lora' in message.lower()) or b'incompatible LoRA tensors' in message or re.search(
                rb'Only \(\d+ / \d+\) LoRA tensors', message):
            self.stats['lora_warning'] = True
        match = re.search(rb'\b(encode_prompt|vae_encode|sample|vae_decode) completed in ([0-9]+(?:\.[0-9]+)?) (ms|s)\b', message)
        if match:
            key = match[1].decode()
            self.stats[key] = self.stats.get(key, 0.) + float(match[2]) / (1000 if match[3] == b'ms' else 1)
            if getattr(self, 'profile', False) and key == 'sample':
                self.phase = 'decode'

    def _pixels(self, tensor):
        lib = self.lib
        if not tensor or lib.sd_tensor_type(tensor) != 1 or lib.sd_tensor_rank(tensor) != 3:
            raise ValueError('Expected U8 image')
        channels, w, h = (lib.sd_tensor_dim(tensor, i) for i in range(3))
        size = lib.sd_tensor_byte_size(tensor)
        data = lib.sd_tensor_data(tensor)
        if not data or channels != 3 or not (0 < w <= 4096 and 0 < h <= 4096) or size != w*h*3:
            raise ValueError('Invalid image dimensions')
        # Native frames are borrowed until the callback returns (or the final
        # result is freed). send() writes and flushes synchronously in that scope.
        pixels = memoryview((c.c_ubyte * size).from_address(data)).cast('B').toreadonly()
        return w, h, pixels

    def _progress(self, event, _):
        try:
            item = event.contents
            if item.stage != b'sampling' or not item.data:
                return
            self.sampling = item.completed < item.total
            stats = c.cast(item.data, c.POINTER(Sampling)).contents
            # CPP numbers passes from 1. Each begins at completed == 0.
            second = stats.sample_pass == 2 and getattr(self, 'hires_base', 0)
            if second and getattr(self, 'profile', False):
                self.phase = 'hires'
            if item.completed <= 0:
                return
            step = item.completed + (self.hires_base if second else 0)
            if step == 1:
                self.step_times = []
                self.stats['first'] = stats.seconds
                if getattr(self, 'profile', False):
                    self.phase = 'steps'
            else:
                self.stats['step_mean'] = (self.stats.get('step_mean', 0.) * (step - 2)
                                           + stats.seconds) / (step - 1)
            self.step_times.append(stats.seconds)
            frames = stats.denoised
            if frames.count:
                self.send('step', step, *self._pixels(frames.frames[0]))
            else:
                self.send('step', step)
        except Exception:
            # Exceptions must never propagate through a C callback.
            self.stats['preview_error'] = True

    def generate(self, context, image, preview):
        lib = self.lib
        self.stats = {}
        self.step_times = []
        self.sampling = False
        if getattr(self, 'profile', False):
            self.phase = 'encode' if self.ctx else 'load'
        if 'ref_images' in image and not hasattr(lib, 'sd_opt_set_tensors'):
            self.operation = 'reference images'
            raise RuntimeError('Missing reference tensor support')
        self.operation = 'model options'
        if not self.ctx:
            opt = options(lib, lib.sd_ctx_opt_create, context)
            try:
                self.operation = 'model loading'
                check(lib.sd_ctx_create(opt, c.byref(self.ctx)))
            finally:
                lib.sd_opt_free(opt)
            if getattr(self, 'profile', False):
                self.phase = 'encode'
        self.hires_base = image['sample.steps'] if image.get('hires.enabled') else 0
        self.operation = 'image options'
        settings = ProgressOptions(False, Preview(b'proj' if preview else b'none', preview or 1, True, False))
        check(lib.sd_ctx_set_progress_callback(self.ctx, self.progress, None, c.byref(settings)))
        opt = options(lib, lib.sd_img_gen_opt_create, image)
        result = Ptr()
        try:
            self.operation = 'generation'
            check(lib.sd_generate_image(self.ctx, opt, c.byref(result)))
            self.operation = 'image output'
            if not result or lib.sd_result_get_image_count(result) != 1:
                raise ValueError('Expected one image')
            if 'guidance_schedule=' in image.get('sample.args', ''):
                measure_schedule(self.stats, image, self.step_times, lib.sd_result_get_generation_info(result, 0))
            self.send('image', self.stats, *self._pixels(lib.sd_result_get_image(result, 0)))
        finally:
            lib.sd_result_free(result)
            lib.sd_opt_free(opt)

    def close(self):
        if self.ctx:
            self.lib.sd_ctx_free(self.ctx)
            self.ctx = Ptr()
        self.lib.sd_set_log_callback(Logger(), None, False)


def read_job(line, stream):
    job = json.loads(line)
    image = job['image']
    masked = job.pop('masked', False)
    if masked and 'strength' not in image:
        raise ValueError('CPP mask requires a source image')
    if 'strength' in image:
        w, h = image['width'], image['height']
        if not (64 <= w <= 4096 and 64 <= h <= 4096):
            raise ValueError('Invalid CPP source dimensions')
        rgb = stream.read(w * h * 3)
        if len(rgb) != w * h * 3:
            raise EOFError('Incomplete CPP source image')
        image['init_image'] = rgb
        if masked:
            mask = stream.read(w * h)
            if len(mask) != w * h:
                raise EOFError('Incomplete CPP mask')
            image['mask_image'] = mask
    sizes = job.pop('ref_sizes', [])
    if not isinstance(sizes, list) or len(sizes) > 4:
        raise ValueError('Invalid CPP reference count')
    if sizes:
        references = []
        for width, height in sizes:
            if not all(type(side) is int and 16 <= side <= 4096 for side in (width, height)):
                raise ValueError('Invalid CPP reference dimensions')
            count = width * height * 3
            data = stream.read(count)
            if len(data) != count:
                raise EOFError('Incomplete CPP reference image')
            references.append((width, height, 3, data))
        image['ref_images'] = references
    return job


def main():
    if len(sys.argv) == 3 and sys.argv[2] == '--check':
        lib = load(Path(sys.argv[1]))
        print('CPP C API:', lib.sd_commit().decode('ascii'), flush=True)
        return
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
                engine.operation = 'request input'
                try:
                    engine.generate(**read_job(line, sys.stdin.buffer))
                except Exception as exc:
                    # Only fixed labels and numeric API statuses may cross the wire.
                    reason = str(exc) if re.fullmatch(r'CPP status -?\d+', str(exc)) else type(exc).__name__
                    send('error', f'{engine.operation}: {reason}')
                    return
        finally:
            engine.close()


if __name__ == '__main__':
    main()
