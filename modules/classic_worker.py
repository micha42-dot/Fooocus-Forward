"""Private pipe protocol for the pinned Advanced worker. No network listener or pickle."""
from enum import Enum
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np


def send(stream, packet):
    arrays = []

    def encode(item):
        if isinstance(item, Enum):
            return item.value
        if isinstance(item, (Path, np.str_)):
            return str(item)
        if isinstance(item, np.generic):
            return item.item()
        if hasattr(item, '__array_interface__'):
            array = np.asarray(item)
            if array.dtype.hasobject:
                raise TypeError('Expected numeric image data')
            arrays.append(array)
            return {'__pixels__': len(arrays) - 1}
        raise TypeError(f'Unsupported Classic value {type(item).__name__}')

    body = json.dumps(packet, default=encode, allow_nan=False, separators=(',', ':'))
    header = json.dumps([body, [(a.dtype.str, a.shape) for a in arrays]]).encode()
    stream.write(f'{len(arrays)} {len(header)}\n'.encode() + header)
    for array in arrays:
        # NumPy's tofile/fromfile fast paths require seekable files on Windows.
        stream.write(array.tobytes(order='C'))
    stream.flush()


def receive(stream):
    line = stream.readline(64)
    if not line:
        raise EOFError
    count, size = map(int, line.split())
    if not 0 <= count <= 256 or not 0 <= size <= 16 * 1024**2:
        raise ValueError('Invalid Classic packet')
    header = stream.read(size)
    if len(header) != size:
        raise EOFError
    body, specs = json.loads(header)
    if len(specs) != count:
        raise ValueError('Missing Classic image')
    arrays = []
    for kind, shape in specs:
        dtype = np.dtype(kind)
        if dtype.kind not in 'buif' or not 1 <= len(shape) <= 4 or any(n < 0 for n in shape):
            raise ValueError('Invalid Classic image')
        size = math.prod(shape) * dtype.itemsize
        if size > 1024**3:
            raise ValueError('Classic image too large')
        data = bytearray(size)
        if stream.readinto(data) != size:
            raise EOFError
        arrays.append(np.frombuffer(data, dtype=dtype).reshape(shape))

    def decode(obj):
        if obj.keys() == {'__pixels__'}:
            return arrays[obj['__pixels__']]
        return obj

    return json.loads(body, object_hook=decode)


def configure_metrics(metrics):
    # The pinned worker begins its timer after loading the initial checkpoint.
    # perf_counter uses the same clock in both processes on Python 3.10+.
    original = metrics.begin_generation

    def begin(task):
        result = original(task)
        if result is not None:
            elapsed = result.started - task._forward_started
            result.stage('advanced_startup' if task._forward_cold else 'advanced_dispatch', elapsed)
            result.started = task._forward_started
        return result

    metrics.begin_generation = begin


def configure_cache(cache, directory):
    # Only append to the separate Advanced cache. Forward owns its own file.
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f'[Classic] Persistent hash cache unavailable: {exc}')
        return
    cache.hash_cache_filename = str(directory / 'hash_cache.txt')
    cache.load_cache_from_file()


def bootstrap(first):
    # Embedded Python uses a ._pth file. Explicitly put the verified tree first.
    sys.path[:] = [os.getcwd()] + [p for p in sys.path if not (Path(p) / 'fooocus_version.py').is_file()]
    from modules import config, model_loader, sdxl_styles
    model_loader.set_model_downloads_enabled(False)
    styles = json.loads(Path('forward-styles.json').read_text(encoding='utf-8'))
    sdxl_styles.styles.clear()
    sdxl_styles.styles.update(styles)
    sdxl_styles.style_keys[:] = styles
    sdxl_styles.legal_style_names[:] = [sdxl_styles.fooocus_expansion, sdxl_styles.random_style_name, *styles]
    if directory := os.getenv('FOOOCUS_CLASSIC_CACHE'):
        from modules import hash_cache
        configure_cache(hash_cache, Path(directory))
    if '--performance-log' in sys.argv:
        from modules import performance_metrics
        configure_metrics(performance_metrics)
    config.default_base_model_name = first['base_model_name']
    config.default_refiner_model_name = 'None'
    config.default_loras = []
    config.default_vae = first['vae_name']
    config.update_files()
    # Advanced 0.9.4 normally wraps torch.load and safetensors.load_file
    # to rename files on *any* exception, including OOM. Keep native loaders.
    from modules import patch
    patch.build_loaded = lambda module, loader_name: None
    from modules import async_worker, flags
    from ldm_patched.modules import model_management
    return async_worker, flags, model_management


def serve(incoming, output, initialize=bootstrap):
    runtime = None
    while True:
        action, fields = incoming.get()
        if action == 'close':
            return
        if action in ('stop', 'skip'):  # In flight as the last job completed.
            continue
        if action != 'render':
            raise ValueError('Unknown Classic command')
        refresh = fields.pop('_forward_refresh', False)
        if runtime is None:
            runtime = initialize(fields)
        elif refresh:
            from modules import config
            config.update_files()
        worker, flags, manager = runtime
        task = worker.AsyncTask(args=[])
        task.__dict__.update(fields)
        task.performance_selection = flags.Performance(task.performance_selection)
        task.metadata_scheme = flags.MetadataScheme(task.metadata_scheme)
        worker.async_tasks.submit(task)
        while True:
            try:
                control, _ = incoming.get_nowait()
            except queue.Empty:
                control = None
            if control == 'close':
                return
            if control in ('stop', 'skip'):
                with manager.interrupt_processing_mutex:
                    task.last_stop = control
                    if task.processing:
                        manager.interrupt_current_processing()
            if not task.yields:
                time.sleep(.01)
                continue
            event, value = task.yields.pop(0)
            if event == 'finish':
                send(output, ['finish', [value, task.images_to_enhance_count, task.enhance_stats, task.interrupted]])
                break
            if event == 'preview' and task.yields and task.yields[0][0] == 'preview':
                continue
            send(output, [event, value])
        del task, fields, value


def main():
    # Keep Python prints and native libraries off the binary output channel.
    output = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    # Do not keep sys.stdin locked during interpreter shutdown after an import failure.
    channel = os.fdopen(os.dup(sys.stdin.fileno()), 'rb')
    commands = queue.Queue()

    def read_commands():
        try:
            while True:
                packet = receive(channel)
                commands.put(packet)
                if packet[0] == 'close':
                    return
        except EOFError:
            pass
        finally:
            channel.close()
            commands.put(('close', None))

    threading.Thread(target=read_commands, daemon=True).start()
    try:
        serve(commands, output)
    finally:
        output.close()


if __name__ == '__main__':
    main()
