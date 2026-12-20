import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from modules import flags, model_families, sd_cpp


class SettingsChoices(unittest.TestCase):
    def test_build_gradio_with_and_without_cpp(self):
        # Build the real event graph. AST checks miss component lists which
        # accidentally contain option strings. No server, worker or downloads.
        import importlib.util
        import os
        import subprocess
        import sys
        import tempfile

        if any(importlib.util.find_spec(m) is None for m in ('gradio', 'torch', 'filelock')):
            self.skipTest('The UI smoke test requires the desktop dependencies.')
        script = """
import sys
from unittest.mock import Mock, patch
sys.modules['launch'] = Mock()
import gradio as gr
from modules.worker_queue import WorkerQueue
with patch.object(gr.Blocks, 'launch') as launch, patch.object(WorkerQueue, 'start'):
    import webui as ui
    launch.assert_called_once()
assert len(ui.ip_types) == ui.modules.config.default_controlnet_image_count
assert all(isinstance(s, str) for s in ui.flags.ip_list)
assert all(isinstance(c, gr.Radio) for c in ui.ip_types)
assert len(ui.ip_advance_checked(True)) == 4 * len(ui.ip_types)
assert (ui.flags.cn_control_map in ui.ip_type_choices) == bool(ui.args_manager.args.sd_cpp)
if ui.args_manager.args.sd_cpp:
    for m in ui.sd_cpp_finish.HIGH_RES:
        assert [v['visible'] for v in ui.show_finish_settings(m)] == [True, True, True, False, False]
        values = [c.value for c in ui.ctrls]
        for c, value in [(ui.renderer, ui.sd_cpp.SD_CPP), (ui.base_model, 'test.safetensors'),
                         (ui.finish_method, m), (ui.finish_steps, 7), (ui.finish_strength, .25),
                         (ui.image_seed, 42)]:
            values[ui.ctrls.index(c)] = value
        assert ui.get_task(*values).cpp_finish[:5] == (m, None, .25, 7, False)
"""
        for extra in ([], ['--sd-cpp', 'sd-cli.exe']):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1',
                           config_path=os.path.join(tmp, 'settings.txt'), config_example_path=os.path.join(tmp, 'example.txt'),
                           path_outputs=os.path.join(tmp, 'outputs'))
                result = subprocess.run([sys.executable, '-B', '-c', script, '--disable-model-download',
                                         '--disable-analytics', '--always-cpu', *extra],
                                        cwd=Path(__file__).resolve().parents[1], env=env,
                                        capture_output=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace')[-1500:])

    def test_performance_labels_are_plain_and_keep_backend_values(self):
        self.assertEqual([value for _, value in flags.performance_selections], flags.Performance.values())
        for label, value in flags.performance_selections:
            self.assertNotIn('<', label)
            self.assertIn(f'{flags.Performance(value).steps()} steps', label)
            self.assertEqual(label.endswith('*'), flags.Performance.has_restricted_features(value))

    def test_resolution_order_keeps_values_and_order_within_each_group(self):
        for ratios in (flags.sdxl_aspect_ratios, flags.sd15_aspect_ratios,
                       ['512*512', '640*1024', '960*512', '768*768', '768*512']):
            with self.subTest(ratios=ratios):
                values = [ratio.replace('*', '×') + ' <span>legacy ratio</span>' for ratio in ratios]
                choices = model_families.resolution_choices(values)
                groups = [[], [], []]
                for ratio, value in zip(ratios, values):
                    width, height = map(int, ratio.split('*'))
                    groups[2 if width == height else int(height > width)].append(value)
                self.assertEqual([value for _, value in choices], sum(groups, []))
                for label, value in choices:
                    self.assertNotIn('<', label)
                    self.assertEqual(label.split()[0], value.split()[0])
        self.assertEqual(choices[0][0], '960×512 · 15:8')
        self.assertEqual(choices[-1][0], '768×768 · 1:1')

    def test_import_replaces_old_cpp_sampler_without_overwriting_native_history(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'webui.py').read_bytes())
        callbacks = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                     and n.name in ('load_recipe', 'backend_sampling', 'change_sampling_backend')]
        parser = Mock()
        controls = ['sampler_name', 'scheduler_name', 'cpp_ucache', 'cpp_tiled_vae', 'renderer', 'sampling_history']
        scope = dict(flags=flags, sd_cpp=sd_cpp, gr=SimpleNamespace(update=lambda **kw: kw, Warning=Mock()),
                     args_manager=SimpleNamespace(args=SimpleNamespace(sd_cpp=True)),
                     modules=SimpleNamespace(meta_parser=parser), load_data_outputs=controls)
        scope.update({name: name for name in controls})
        exec(compile(ast.Module(body=callbacks, type_ignores=[]), 'webui.py', 'exec'), scope)
        native = ('heun', 'exponential')
        old = ('euler', 'normal')
        history = (sd_cpp.NATIVE, {sd_cpp.SD_CPP: old})
        for recipe in [('dpmpp_2m_sde_gpu', 'karras'), ('ipndm', 'normal')]:
            parser.load_parameter_button_click.return_value = [*recipe, False, True, sd_cpp.SD_CPP]
            result = scope['load_recipe']({}, False, '', *native, history)
            self.assertEqual(len(result), len(controls))
            self.assertEqual(tuple(v['value'] for v in result[:2]), recipe)
            self.assertIn(recipe[0], result[0]['choices'])
            self.assertEqual(result[2:4], [dict(value=False, visible=True), dict(value=True, visible=True)])
            switch = scope['change_sampling_backend']
            back = switch(sd_cpp.NATIVE, *recipe, result[-1])
            self.assertEqual(tuple(v['value'] for v in back[:2]), native)
            again = switch(sd_cpp.SD_CPP, *native, back[-1])
            self.assertEqual(tuple(v['value'] for v in again[:2]), recipe)
        parser.load_parameter_button_click.return_value = [{}, {}, False, False, {}]
        self.assertEqual(scope['load_recipe']({}, False, '', *native, history)[-1], history)
        self.assertTrue(any(isinstance(n, ast.Call) and ast.unparse(n.func) == 'renderer.input'
                            and n.args and ast.unparse(n.args[0]) == 'change_sampling_backend'
                            for n in ast.walk(tree)))

    def test_model_settings_collapse_without_hiding_loras(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'webui.py').read_text(encoding='utf8'))
        panel, = [node for node in ast.walk(tree) if isinstance(node, ast.With)
                  and any(isinstance(item.context_expr, ast.Call) and
                          ast.unparse(item.context_expr.func) == 'gr.Accordion' and
                          item.context_expr.args and ast.unparse(item.context_expr.args[0]) == "'Model Settings'"
                          for item in node.items)]
        self.assertIn('open=False', ast.unparse(panel.items[0].context_expr))
        fields = {n.id for n in ast.walk(panel) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.assertTrue({'vae_name', 'renderer', 'cpp_tiled_vae', 'z_models', 'flux_models'} <= fields)
        self.assertFalse({'base_model', 'sd_loras', 'split_lora_groups'} & fields)
