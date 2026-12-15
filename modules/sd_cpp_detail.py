"""Controlled opt-in comparison. Reuse the resolved prompt, never live conditioning."""
from copy import deepcopy
from dataclasses import replace
import os

from modules.sd_cpp import BackendError
from modules.sd_cpp_session import library_for


def classic_pair(prepared):
    tasks, loras, has_prompt = prepared
    return ([dict(deepcopy(tasks[0]), detail_label=f'Classic sharpness {value}', detail_sharpness=value)
             for value in (2, 0)], deepcopy(loras), has_prompt)


def variants(cli, request, task, capability):
    if (os.environ.get('FOOOCUS_CPP_DEVICE') != 'cuda' or capability < (7, 5)
            or not library_for(cli) or os.environ.get('FOOOCUS_CPP_KV') == '1'):
        raise BackendError('Detail comparison requires the CUDA package, SM75+, and the local runtime.')
    if not request.plain_text or request.cfg <= 1:
        raise BackendError('Detail comparison needs CFG above 1, UCache and tiled VAE off.')
    # The speed variants run on the regular runtime. SageAttention and its
    # Spectrum combination need SM80; the comparison shows the quality ladder
    # from the lossless standard path down to the most aggressive stack, so a
    # per-model decision can pick the fastest acceptable variant.
    plan = [('CPP standard', '', None), ('CPP Spectrum Light', 'spectrum', None),
            ('CPP INT8', 'int8', None), ('CPP INT8 + Spectrum Light', 'int8-spectrum', None)]
    if capability >= (8, 0):
        plan = [('CPP standard', '', None), ('CPP Spectrum Light', 'spectrum', None),
                ('CPP SageAttention', 'sage', None),
                ('CPP SageAttention + Spectrum Light', 'sage-spectrum', None),
                ('CPP INT8', 'int8', None), ('CPP INT8 + Spectrum Light', 'int8-spectrum', None)]
    if cli.with_name('forward-detail.dll').is_file():
        plan += [('CPP Flash sharpness 0', '', 0), ('CPP Flash sharpness 2', '', 2)]
    else:
        print('[CPP detail] cuda/forward-detail.dll not found. Comparing the speed variants '
              'without the Classic sharpness filter.', flush=True)
    tasks, requests = [], []
    for label, mode, sharpness in plan:
        current = replace(request, reuse=True, trace_cfg=False, test_speed=mode, detail=sharpness)
        if not current.can_reuse or (current.speed_mode or '') != mode:
            raise BackendError('Use DPM++ 2M SDE GPU or Euler with at least 12 steps for detail comparison.')
        tasks.append(dict(deepcopy(task), detail_label=label))
        requests.append(current)
    return tasks, requests
