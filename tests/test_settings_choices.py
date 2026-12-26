import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from modules import external_api, flags, model_families, sd_cpp, sd_cpp_split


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
assert ui.current_tab.value == ui.input_tab_name(ui.modules.config.default_selected_image_input_tab_id)
assert ui.ip_advance_checked(True) == (gr.update(visible=True) if len(ui.ip_types) == 1
                                        else [gr.update(visible=True)] * len(ui.ip_types))
assert (ui.flags.cn_control_map in ui.ip_type_choices) == bool(ui.args_manager.args.sd_cpp)
if ui.args_manager.args.sd_cpp:
    for button in (ui.refresh_files, ui.check_models):
        assert any(fn.fn is ui.refresh_files_clicked and button._id in event['targets']
                   and event['outputs'] == [c._id for c in ui.refresh_outputs]
                   for fn, event in zip(ui.shared.gradio_root.fns, ui.shared.gradio_root.dependencies))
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

    def ui_callbacks(self, *names, **kwargs):
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'webui.py').read_bytes())
        callbacks = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
        scope = dict(flags=flags, sd_cpp=sd_cpp, sd_cpp_split=sd_cpp_split, external_api=external_api,
                     model_families=model_families, gr=SimpleNamespace(update=lambda **kw: kw, Warning=Mock()),
                     args_manager=SimpleNamespace(args=SimpleNamespace(sd_cpp=True)), **kwargs)
        exec(compile(ast.Module(body=callbacks, type_ignores=[]), 'webui.py', 'exec'), scope)
        return scope, tree

    def test_input_image_defaults_and_enhance_controls_are_independent(self):
        config = SimpleNamespace(default_inpaint_engine_version='v2.6', example_inpaint_prompts=[])
        scope, _ = self.ui_callbacks('input_tab_name', 'enhance_mode_change', 'inpaint_mode_change',
                                     'ip_advance_checked', modules=SimpleNamespace(config=config), ip_ad_cols=[1, 2])
        scope['gr'].Dataset = scope['gr']
        self.assertEqual(list(map(scope['input_tab_name'], flags.input_image_tab_ids)),
                         ['uov', 'ip', 'inpaint', 'desc', 'enhance', 'metadata'])
        for mode, expected in ((flags.inpaint_option_default, (False, 'v2.6', 1., .618)),
                               (flags.inpaint_option_detail, (False, 'None', .5, 0.)),
                               (flags.inpaint_option_modify, (True, 'v2.6', 1., 0.))):
            self.assertEqual(scope['enhance_mode_change'](mode, 'empty'), expected)
            main = scope['inpaint_mode_change'](mode, 'empty')
            self.assertEqual(tuple(main[3:]), expected)
            self.assertEqual(main[1]['visible'], mode == flags.inpaint_option_default)
            self.assertEqual(main[2]['visible'], mode == flags.inpaint_option_detail)
        for visible in (False, True):
            self.assertEqual(scope['ip_advance_checked'](visible), [dict(visible=visible)] * 2)
        scope['ip_ad_cols'] = [1]
        self.assertEqual(scope['ip_advance_checked'](True), dict(visible=True))

    def test_switch_from_sd15_to_split_restores_large_resolutions(self):
        square = '1024\u00d71024'
        config = SimpleNamespace(model_filenames=['sd15.safetensors'], default_aspect_ratio=square,
                                 available_aspect_ratios_labels=[square], add_ratio=lambda x: x.replace('*', '\u00d7'))
        scope, tree = self.ui_callbacks('base_model_changed', 'get_aspect_ratio_state', 'is_sd1_base',
                                        modules=SimpleNamespace(config=config))
        for prefix in sd_cpp_split.BASE_PREFIX.values():
            updates = scope['base_model_changed'](prefix + 'model.gguf', 'None', '512\u00d7768', 'Speed')
            self.assertEqual(updates[4]['value'], square)
            self.assertEqual(updates[4]['choices'], model_families.resolution_choices([square]))
        binding, = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) == 'aspect_ratios_selection.input']
        self.assertEqual(ast.literal_eval(binding.args[0].body), (-1, -1))
        self.assertEqual(ast.unparse(next(k.value for k in binding.keywords if k.arg == 'outputs')),
                         '[overwrite_width, overwrite_height]')

    def test_api_backend_requires_manual_selection_and_preserves_cpp_history(self):
        controls = ['base_model', 'sampler_name', 'scheduler_name', 'cpp_ucache', 'cpp_tiled_vae', 'renderer']
        parser = Mock()
        scope, _ = self.ui_callbacks('load_recipe', 'backend_sampling', 'change_sampling_backend',
                                     'select_api_backend', 'show_model_controls', 'select_base_model',
                                     split_lora_groups={}, base_model_changed=Mock(return_value=({},) * 6),
                                     modules=SimpleNamespace(meta_parser=parser), load_data_outputs=controls)
        scope.update({name: name for name in controls})
        native, cpp = ('heun', 'exponential'), ('ipndm', 'normal')
        history = (sd_cpp.SD_CPP, {sd_cpp.NATIVE: native})
        for sampling in ((), (*cpp, history)):
            parser.load_parameter_button_click.return_value = [external_api.API_BASE_MODEL, {}, {}, False, False, {}]
            result = scope['load_recipe']({}, False, '', *sampling)
            self.assertEqual(result[0], dict(value=None))
            self.assertEqual(result[5], {})
        self.assertEqual(scope['gr'].Warning.call_count, 2)
        select = scope['select_base_model']
        args = ('None', 'square', 'Speed')
        self.assertEqual(select('local.safetensors', *args), ({},) * 6)
        self.assertEqual(select('local.safetensors', *args, *cpp, history), ({},) * 11 + (history,))
        outputs = select(external_api.API_BASE_MODEL, *args, *cpp, history)[6:]
        self.assertEqual([x['value'] for x in outputs[:3]], [sd_cpp.NATIVE, *native])
        self.assertEqual(outputs[3:5], (dict(visible=False),) * 2)
        self.assertEqual(outputs[-1][1][sd_cpp.SD_CPP], cpp)
        shown = scope['show_model_controls'](external_api.API_BASE_MODEL, sd_cpp.SD_CPP, 'Speed')
        self.assertEqual(shown[6:9], (dict(visible=False),) * 3)

    def test_import_replaces_old_cpp_sampler_without_overwriting_native_history(self):
        parser = Mock()
        controls = ['sampler_name', 'scheduler_name', 'cpp_ucache', 'cpp_tiled_vae', 'renderer',
                    'base_model', 'sampling_history']
        scope, tree = self.ui_callbacks('load_recipe', 'backend_sampling', 'change_sampling_backend',
                                        modules=SimpleNamespace(meta_parser=parser), load_data_outputs=controls)
        scope.update({name: name for name in controls})
        native = ('heun', 'exponential')
        old = ('euler', 'normal')
        history = (sd_cpp.NATIVE, {sd_cpp.SD_CPP: old})
        for recipe in [('dpmpp_2m_sde_gpu', 'karras'), ('ipndm', 'normal')]:
            parser.load_parameter_button_click.return_value = [*recipe, False, True, sd_cpp.SD_CPP, 'local.safetensors']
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
        parser.load_parameter_button_click.return_value = [{}, {}, False, False, {}, {}]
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
