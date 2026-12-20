"""Opt-in CPP sampling diagnostics. No torch import or external monitoring packages."""
import ctypes as c
import os
import re
import statistics
import threading


def report_weights(weights, keys):
    """Report storage types from the validated header without loading any weights."""
    from collections import Counter
    try:
        counts = Counter(weights.get_slice(k).get_dtype() for k in keys
                         if k.startswith(('model.diffusion_model.', 'diffusion_model.', 'unet.')))
    except (AttributeError, RuntimeError, ValueError):
        return
    if counts:
        print('[CPP profile] UNet tensor storage:', ', '.join(f'{k}={v}' for k, v in sorted(counts.items())),
              flush=True)


class NativeTrace:
    """Count actual UNet forwards. Retain only shapes, dtypes and CFG batch counts."""
    def __init__(self, unet):
        self.calls = 0
        self.joint = 0
        self.shapes = set()
        self.handle = unet.register_forward_pre_hook(self.observe, with_kwargs=True)

    def observe(self, module, args, kwargs):
        self.calls += 1
        x = args[0] if args else kwargs.get('x')
        context = kwargs.get('context')
        branches = kwargs.get('transformer_options', {}).get('cond_or_uncond', ())
        if 0 in branches and 1 in branches:
            self.joint += 1
        if x is not None and context is not None and x.ndim and context.ndim >= 2:
            self.shapes.add((x.shape[0], context.shape[1], str(x.dtype)))

    def close(self):
        self.handle.remove()
        shapes = ', '.join(f'batch={batch} tokens={tokens} input={dtype}'
                           for batch, tokens, dtype in sorted(self.shapes))
        print(f'[Compare] Fooocus UNet calls={self.calls}, joint CFG calls={self.joint}, {shapes}', flush=True)


def trace_native(model, metrics):
    if metrics is None or 'comparison_id' not in metrics.record:
        return None
    try:
        return NativeTrace(model.model.diffusion_model)
    except (AttributeError, TypeError, RuntimeError):
        print('[Compare] UNet hook unavailable.', flush=True)
        return None


class CppTrace:
    """Read only fixed counters from the temporary 999f489 CLI log."""
    def __init__(self):
        self.stats = {}
        self.lora_modes = set()
        self.initial_staging = None

    def observe(self, line, sampling):
        from modules.sd_cpp_helper import collect_profile, collect_sampling

        if sampling and self.initial_staging is None and re.search(rb'\|\s*1/\d+\s*-\s*[\d.]+(?:s/it|it/s)', line):
            self.initial_staging = self.stats.get('staging_mib', 0.)
        prefix = re.search(rb'\[[DIV]\] ', line)
        if not prefix:
            return
        message = line[prefix.end():]
        if message.startswith((b'LoRA apply mode: merge', b'LoRA apply mode: forward')):
            collect_profile(self.stats, message)
            self.lora_modes.add(self.stats['lora_mode'])
        if not sampling:
            return
        start = re.match(rb'unet executing segment 1/(\d+): ', message)
        if start:
            self.stats['calls'] = self.stats.get('calls', 0) + 1
            self.stats['segments'] = max(self.stats.get('segments', 0), int(start[1]))
        if message.startswith(b'unet ') or message.startswith(b'weight residency '):
            collect_sampling(self.stats, message)

    def report(self):
        fields = []
        if self.initial_staging is not None and 'staging_mib' in self.stats:
            self.stats['restaged'] = self.stats['staging_mib'] - self.initial_staging
        if self.lora_modes:
            fields.append('LoRA=' + '/'.join(sorted(self.lora_modes)))
        for key, label in [('calls', 'UNet graph starts'), ('segments', 'max segments'),
                           ('workspace_mib', 'workspace MiB'), ('staging_mib', 'staged MiB'),
                           ('restaged', 'staged after step 1 MiB'), ('eviction_events', 'evictions')]:
            if key in self.stats:
                fields.append(f'{label}={round(self.stats[key], 2)}')
        print('[Compare] CPP', ', '.join(fields) or 'no matching engine counters', flush=True)


class Utilization(c.Structure):
    _fields_ = [('gpu', c.c_uint), ('memory', c.c_uint)]


class Memory(c.Structure):
    _fields_ = [('total', c.c_ulonglong), ('free', c.c_ulonglong), ('used', c.c_ulonglong)]


def probe_nvml(stop, samples):
    """Sample device-wide counters between steps 1 and N. Don't guess on multi-GPU hosts."""
    try:
        # Use only the driver in the Windows system directory.
        lib = c.WinDLL('nvml.dll', winmode=0x800) if os.name == 'nt' else c.CDLL('libnvidia-ml.so.1')
        if lib.nvmlInit_v2():
            return
        try:
            count, handle = c.c_uint(), c.c_void_p()
            if lib.nvmlDeviceGetCount_v2(c.byref(count)) or count.value != 1:
                return
            if lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(handle)):
                return
            while not stop.is_set():
                util, memory = Utilization(), Memory()
                if not lib.nvmlDeviceGetUtilizationRates(handle, c.byref(util)):
                    samples['gpu'].append(util.gpu)
                if not lib.nvmlDeviceGetMemoryInfo(handle, c.byref(memory)) and memory.total:
                    samples['free'].append(memory.free / (1024 ** 2))
                for counter, direction in enumerate(('tx', 'rx')):
                    rate = c.c_uint()
                    if not lib.nvmlDeviceGetPcieThroughput(handle, counter, c.byref(rate)):
                        samples[direction].append(rate.value / 1024)
                stop.wait(.2)
        finally:
            lib.nvmlShutdown()
    except (AttributeError, OSError):
        pass  # Some drivers and virtual GPUs lack NVML or individual counters.


class Profile:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = {k: [] for k in ('gpu', 'free', 'rx', 'tx')}
        self.thread = None

    def step(self, step, count):
        if step >= count:
            self.stop.set()
        elif step == 1 and self.thread is None:
            self.thread = threading.Thread(target=probe_nvml, args=(self.stop, self.samples), daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.thread = None  # Diagnostics must not interrupt generation.

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=.5)

    def report(self, info, req):
        self.stop.set()
        size = f'{req.width} x {req.height}'
        if req.hires:
            width, height = req.output_size
            size += f' -> {width} x {height}'
        print('[CPP profile]', size, req.sampling_steps, 'steps,', len(req.loras),
              'LoRAs, CFG batch:', 'confirmed' if info.get('batch') else 'not observed',
              '| CLIP cache hits:', info.get('hits', 0), flush=True)
        for key in ('flash', 'sage', 'int8', 'conv2d', 'lora_mode', 'segments', 'workspace_mib',
                    'first_graph_read_mib', 'first_graph_upload_mib', 'staging_mib',
                    'eviction_events', 'graph_warmup', 'graph_reset'):
            if key in info:
                print(f'[CPP profile] {key}={info[key]}', flush=True)
        # Per-phase transfers: which stage of the job moves weights over PCIe.
        # Missing counters stay absent instead of appearing as zero.
        phases = info.get('phases') or {}
        for phase, name in (('load', 'load'), ('encode', 'encode'), ('first', 'first step'),
                            ('steps', 'later steps'), ('hires', 'High-Res'), ('decode', 'decode')):
            bucket = phases.get(phase)
            if not bucket:
                continue
            fields = []
            for key, label in (('staging_mib', 'staged MiB'), ('eviction_events', 'evictions'),
                               ('segments', 'segments'), ('workspace_mib', 'workspace MiB'),
                               ('first_graph_read_mib', 'read MiB'),
                               ('first_graph_upload_mib', 'upload MiB')):
                if key in bucket:
                    fields.append(f'{label}={bucket[key]}')
            if fields:
                print(f'[CPP profile] transfers {name}: ' + ', '.join(fields), flush=True)
        stats = []
        for key, label, fn in [('gpu', 'GPU busy % avg', statistics.mean),
                               ('free', 'free MiB min', min),
                               ('rx', 'PCIe RX MiB/s avg', statistics.mean),
                               ('tx', 'PCIe TX MiB/s avg', statistics.mean)]:
            values = self.samples[key][:]
            if values:
                stats.append(f'{label}={fn(values):.1f}')
        print('[CPP profile] Device samples after step 1:', ', '.join(stats) or 'unavailable', flush=True)
