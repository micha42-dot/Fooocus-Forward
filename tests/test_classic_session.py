"""Exercise the actual isolated process and pipes without torch or model weights."""
import ast
from contextlib import nullcontext
import io
import json
import sys
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modules import classic_session, classic_source, classic_worker, sd_cpp


def fake_install(folder, *_):
    modules = folder / 'modules'
    modules.mkdir()
    (modules / '__init__.py').touch()
    (modules / 'config.py').write_text("""
import json, os
updates = 0
def update_files():
    global updates
    updates += 1
    with open(os.environ['config_path']) as f:
        config = json.load(f)
    assert config['path_outputs'] == os.environ['path_outputs']
    assert config['default_black_out_nsfw']
""")
    (modules / 'model_loader.py').write_text('def set_model_downloads_enabled(value): assert not value')
    (modules / 'hash_cache.py').write_text('def load_cache_from_file(): pass')
    (modules / 'sdxl_styles.py').write_text("""
styles = {}
style_keys, legal_style_names = [], []
fooocus_expansion, random_style_name = 'Fooocus V2', 'Random Style'
""")
    (modules / 'patch.py').write_text('def build_loaded(*args): raise AssertionError("unsafe loader")')
    (modules / 'flags.py').write_text('Performance = MetadataScheme = str')
    (modules / 'async_worker.py').write_text("""
import os
from modules import patch
patch.build_loaded(None, 'load')
class AsyncTask:
    def __init__(self, args):
        self.yields = []
        self.interrupted = False
        self.images_to_enhance_count = 1
        self.enhance_stats = {0: 2}

class Queue:
    def submit(self, job):
        assert not job.fal_api_key and not job.replicate_api_key
        print('diagnostic outside protocol')
        if job.prompt == 'exit':
            os._exit(3)
        job.processing = True
        job.yields.append(['preview', [50, 'step', job.image]])
        if job.prompt == 'partial':
            job.yields.append(['error', 'second image failed'])
            job.yields.append(['finish', ['first.png']])
        elif job.prompt == 'catalog':
            from modules import config, sdxl_styles
            job.yields.append(['finish', [config.updates, sdxl_styles.styles['Custom'][0]]])
        elif job.prompt == 'wait':
            from ldm_patched.modules import model_management as manager
            manager.active = job
        else:
            job.yields.append(['results', ['out.png']])
            job.yields.append(['finish', ['out.png']])
async_tasks = Queue()
""")
    manager = folder / 'ldm_patched' / 'modules'
    manager.mkdir(parents=True)
    (manager.parent / '__init__.py').touch()
    (manager / '__init__.py').touch()
    (manager / 'model_management.py').write_text("""
from threading import RLock
interrupt_processing_mutex = RLock()
def interrupt_current_processing():
    active.interrupted = True
    active.yields.append(['finish', [active.last_stop]])
""")


class ClassicTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = SimpleNamespace(path_outputs=tmp.name, temp_path=tmp.name, paths_checkpoints=[tmp.name],
                                      paths_loras=[tmp.name], default_black_out_nsfw=True)
        self.args = SimpleNamespace(performance_log=None)
        self.manager = SimpleNamespace(interrupt_processing_mutex=threading.RLock())
        self.session = classic_session.Classic()
        self.addCleanup(self.session.release)
        install = patch.object(classic_source, 'install', fake_install)
        install.start()
        self.addCleanup(install.stop)

    def job(self, prompt='tree'):
        return SimpleNamespace(base_model_name='base', prompt=prompt, vae_name='Default',
                               last_stop=False, yields=[], fal_api_key='secret', replicate_api_key='secret',
                               performance_selection='Speed', metadata_scheme='fooocus',
                               image=np.arange(1024*768*3, dtype=np.uint8).reshape(768, 1024, 3)[:, ::-1])

    def render(self, job):
        self.session.render(job, self.config, self.args, self.manager)

    def test_roundtrip_reuse_and_shutdown(self):
        job = self.job()
        self.render(job)
        child = self.session.process
        self.assertEqual(job.results, ['out.png'])
        self.assertEqual(job.enhance_stats, {0: 2})
        np.testing.assert_array_equal(job.yields[-2][1][2], job.image)
        self.render(self.job())
        self.assertIs(self.session.process, child)
        self.session.release()
        self.assertEqual(child.poll(), 0)

    def test_cpp_start_defers_embedded_imports_and_patches(self):
        tree = ast.parse((Path(sd_cpp.__file__).parent / 'async_worker.py').read_bytes())
        worker = next(node for node in tree.body if getattr(node, 'name', '') == 'worker')
        # Execute the real loader closure with sentinel modules, without initializing CUDA.
        first = next(i for i, n in enumerate(worker.body) if isinstance(n, ast.ClassDef)
                     and n.name == 'AuxiliaryModels')
        end = next(i for i, n in enumerate(worker.body) if isinstance(n, ast.If)
                   and 'args_manager.args.sd_cpp' in ast.unparse(n.test))
        worker.body = worker.body[first:end + 1] + ast.parse('return load_embedded, lambda: pipeline').body
        apply = Mock()
        native = SimpleNamespace(final_clip='loaded')
        args = SimpleNamespace(sd_cpp='sd-cli')
        env = dict(args_manager=SimpleNamespace(args=args),
                   torch=SimpleNamespace(inference_mode=lambda _: nullcontext()))
        with patch.dict(sys.modules, {
                'modules': SimpleNamespace(core=Mock(), default_pipeline=native),
                'modules.patch': SimpleNamespace(patch_all=apply),
                'modules.upscaler': SimpleNamespace(perform_upscale=Mock()),
                'extras': SimpleNamespace(face_crop=Mock(), ip_adapter=Mock(), preprocessors=Mock())}):
            exec(compile(ast.Module(body=[worker], type_ignores=[]), '<lazy>', 'exec'), env)
            load, current = env['worker'](None)
            apply.assert_not_called()
            self.assertIsNone(current().final_clip)
            load()
            load()
            self.assertIs(current(), native)
            apply.assert_called_once()
            args.sd_cpp = None
            self.assertIs(env['worker'](None)[1](), native)

    def test_dispatch_switches_before_next_generation(self):
        tree = ast.parse((Path(sd_cpp.__file__).parent / 'async_worker.py').read_bytes())
        run = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == 'run_generation')
        run.decorator_list = []
        order = []
        env = dict(sd_cpp=sd_cpp, flags=SimpleNamespace(sampler_list=['euler']),
                   handler=lambda job: order.append('embedded'),
                   sd_cpp_handler=lambda job: order.append('cpp'),
                   ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=self.manager)),
                   args_manager=SimpleNamespace(args=self.args), modules=SimpleNamespace(config=self.config),
                   pipeline=SimpleNamespace(release_models=lambda: order.append('free native')),
                   external_api=SimpleNamespace(API_BASE_MODEL='Other via API'))
        self.manager.interrupt_current_processing = lambda _: None
        exec(compile(ast.Module(body=[run], type_ignores=[]), '<dispatch>', 'exec'), env)
        with patch.object(classic_session, 'classic', self.session), \
                patch.object(sd_cpp.session, 'release', side_effect=lambda: order.append('free cpp')):
            for renderer in (sd_cpp.ADVANCED, sd_cpp.SD_CPP, sd_cpp.NATIVE):
                job = self.job()
                job.renderer, job.sampler_name = renderer, 'euler'
                job.input_image_checkbox = job.enhance_checkbox = job.black_out_nsfw = False
                env['run_generation'](job)
                if renderer == sd_cpp.ADVANCED:
                    child = self.session.process
                    self.assertIsNone(child.poll())
                else:
                    self.assertEqual(child.poll(), 0)
        self.assertEqual(order, ['free cpp', 'free native', 'free cpp', 'cpp', 'free cpp', 'embedded'])

    def test_hidden_results_survive_later_error(self):
        job = self.job('partial')
        job.disable_intermediate_results = True
        with self.assertRaisesRegex(sd_cpp.BackendError, 'second image failed'):
            self.render(job)
        self.assertEqual(job.results, ['first.png'])
        self.assertEqual(job.enhance_stats, {0: 2})
        self.assertIsNone(self.session.process)

    def test_refresh_and_custom_style_in_warm_child(self):
        from modules import sdxl_styles
        self.config.lora_filenames = ['old']
        with patch.dict(sdxl_styles.styles, {'Custom': ('{prompt} test', '')}):
            for count in (1, 1, 2):
                if count == 2:
                    self.config.lora_filenames = ['new']
                job = self.job('catalog')
                self.render(job)
                self.assertEqual(job.results, [count, '{prompt} test'])

    def test_settings_and_api_key_isolation(self):
        self.config.default_max_lora_number = 8
        self.args.vram_policy = 'conservative'
        self.args.tiled_upscale_batch_size = 3
        self.args.sam3_url = 'http://127.0.0.1:7777'
        self.args.always_cpu = 4
        with patch.dict('os.environ', FAL_KEY='unused', REPLICATE_API_TOKEN='unused'):
            cmd, env = classic_session.setup(Path(self.config.path_outputs), self.config, self.args)
        self.assertNotIn('FAL_KEY', env)
        self.assertNotIn('REPLICATE_API_TOKEN', env)
        self.assertEqual(json.loads(Path(env['config_path']).read_text())['default_max_lora_number'], 8)
        for option in ('always_cpu', 'sam3_url', 'vram_policy', 'tiled_upscale_batch_size'):
            self.assertEqual(cmd[cmd.index('--' + option.replace('_', '-')) + 1], str(getattr(self.args, option)))

    def test_timing_includes_initialization(self):
        for cold, key in ((True, 'advanced_startup'), (False, 'advanced_dispatch')):
            record = SimpleNamespace(started=12., stage=Mock())
            metrics = SimpleNamespace(begin_generation=lambda task: record)
            classic_worker.configure_metrics(metrics)
            metrics.begin_generation(SimpleNamespace(_forward_started=8., _forward_cold=cold))
            self.assertEqual(record.started, 8.)
            record.stage.assert_called_once_with(key, 4.)

    def test_expiry_cancel_and_restart(self):
        with patch.object(classic_session, 'IDLE_SECONDS', 60):
            self.render(self.job())
            old = self.session.timer
            child = self.session.process
            self.render(self.job())
            self.assertTrue(old.finished.is_set())
            with patch.object(threading, 'current_thread', return_value=old):
                self.session._expire()
            self.assertIs(self.session.process, child)
            with patch.object(threading, 'current_thread', return_value=self.session.timer):
                self.session._expire()
            self.assertIsNone(self.session.process)
            self.assertEqual(child.poll(), 0)
            self.render(self.job())
            self.assertIsNot(self.session.process, child)

    def test_skip_and_stop(self):
        for control in ('skip', 'stop'):
            job = self.job('wait')
            class Events(list):
                def append(self, item):
                    super().append(item)
                    if item[0] == 'preview' and item[1][1] == 'step':
                        job.last_stop = control
            job.yields = Events()
            self.render(job)
            self.assertEqual(job.results, [control])
            self.assertTrue(job.interrupted)
            self.assertEqual(self.session.process is None, control == 'stop')

    def test_failure_does_not_poison_next_job(self):
        with self.assertRaises(sd_cpp.BackendError):
            self.render(self.job('exit'))
        self.assertIsNone(self.session.process)
        self.render(self.job())

    def test_reject_modified_sources_and_object_arrays(self):
        with self.assertRaises(ValueError):
            classic_source.verify({'modules/async_worker.py': b'changed'})
        with self.assertRaises(TypeError):
            classic_worker.send(io.BytesIO(), np.array([None]))
