"""Exercise the template adapter even on machines without the desktop dependencies."""
import ast
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from modules import launch_util


ROOT = Path(__file__).resolve().parents[1]


class WebBootstrap(unittest.TestCase):
    def test_required_dependency_failure_is_propagated(self):
        with patch.object(launch_util, 'run', side_effect=RuntimeError('pip failed')), patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError, 'pip failed'):
                launch_util.run_pip('install -r requirements_versions.txt', required=True)
            self.assertIsNone(launch_util.run_pip('install optional'))

    def test_asset_links_are_relative_urls(self):
        path = ROOT / 'modules/ui_gradio_extensions.py'
        node = next(n for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'webpath')
        namespace = dict(os=os, script_path=str(ROOT))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        for asset in ('javascript/composition.js', 'javascript/credits.js', 'css/style.css'):
            link = namespace['webpath'](asset)
            self.assertTrue(link.startswith(f'file={asset}?'), link)
            self.assertEqual(link, namespace['webpath'](str(ROOT / asset)))

    def test_template_accepts_old_and_request_first_signatures(self):
        path = ROOT / 'modules/ui_gradio_extensions.py'
        node = next(n for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'reload_javascript')
        request = object()
        context = {'request': request}
        def legacy(name, context):
            self.assertEqual(name, 'index.html')
            self.assertIs(context['request'], request)
            return Mock(body=b'<head></head><body></body>')

        def current(request, name, context):
            self.assertIs(request, context['request'])
            return legacy(name, context)

        for original in (legacy, current):
            templates = SimpleNamespace(TemplateResponse=original)
            namespace = dict(inspect=inspect, GradioTemplateResponseOriginal=original,
                             gr=SimpleNamespace(routes=SimpleNamespace(templates=templates)),
                             javascript_html=lambda: 'script.js', css_html=lambda: 'style.css')
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
            namespace['reload_javascript']()
            response = templates.TemplateResponse('index.html', context)
            self.assertEqual(response.body, b'<head>script.js</head><body>style.css</body>')
            response.init_headers.assert_called_once()
            if original is current:
                templates.TemplateResponse(request, 'index.html', context)

    @unittest.skipUnless(importlib.util.find_spec('gradio'), 'Gradio is required for HTTP integration')
    def test_gradio_homepage(self):
        script = """
import gradio as gr
from fastapi.testclient import TestClient
from modules.ui_gradio_extensions import reload_javascript
with gr.Blocks(analytics_enabled=False) as blocks:
    gr.Textbox(label='Forward')
reload_javascript()
with TestClient(gr.routes.App.create_app(blocks)) as client:
    page = client.get('/')
    assert page.status_code == 200, page.status_code
    for asset in ('javascript/composition.js', 'javascript/credits.js', 'css/style.css'):
        assert asset in page.text, asset
"""
        subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, timeout=90, check=True,
                       env=dict(os.environ, GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1'))
