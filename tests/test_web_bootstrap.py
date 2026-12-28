"""Exercise the gallery and template adapters with and without desktop dependencies."""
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


class OutputGallery(unittest.TestCase):
    def setUp(self):
        import modules
        import tempfile

        class BaseGallery:
            def make_temp_copy_if_needed(self, filename):
                return copy_image(filename)

            def postprocess(self, items):
                result = []
                for item in items:
                    photo = item[0] if isinstance(item, (list, tuple)) else item
                    name = self.make_temp_copy_if_needed(photo) if isinstance(photo, (str, Path)) else photo
                    result.append((name, item[1]) if isinstance(item, (list, tuple)) else name)
                return result

        copy_image = self.copy_image = Mock(return_value='temporary image')
        path = ROOT / 'modules/gradio_hijack.py'
        node = next(n for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'Gallery')
        namespace = dict(gradio=SimpleNamespace(Gallery=BaseGallery), Path=Path, os=os)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        self.gallery = namespace['Gallery']()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / 'outputs'
        self.session = self.root / 'temp' / 'fooocus-session-test'
        self.output.mkdir()
        self.session.mkdir(parents=True)
        self.config = SimpleNamespace(path_outputs=str(self.output), temp_path=str(self.session))
        override = patch.object(modules, 'config', self.config, create=True)
        override.start()
        self.addCleanup(override.stop)

    def test_progress_final_and_comparison_reuse_saved_files(self):
        folder = self.output / '2026-12-27'
        folder.mkdir()
        files = [folder / ('image 1.' + ext) for ext in ('png', 'jpeg', 'webp', 'JPG')]
        for file in files:
            file.touch()
        paths = list(map(str, files))
        grid = object()
        self.assertEqual(self.gallery.postprocess(paths), paths)
        self.assertEqual(self.gallery.postprocess([*files, (files[0], 'CPP'), grid]),
                         [*paths, (paths[0], 'CPP'), grid])
        self.assertEqual(self.gallery.postprocess(None), [])
        self.copy_image.assert_not_called()
        self.assertEqual(list(self.session.iterdir()), [])

    def test_deleted_earlier_result_is_omitted_from_the_next_batch_update(self):
        first, second = self.output / 'a.png', self.output / 'b.png'
        first.touch()
        second.touch()
        self.assertEqual(self.gallery.postprocess([first]), [str(first)])
        first.unlink()
        self.assertEqual(self.gallery.postprocess([(str(first), 'gone'), (second, 'keep')]),
                         [(str(second), 'keep')])
        self.copy_image.assert_not_called()

    def test_disabled_logging_keeps_gradio_handling_even_for_nested_temp(self):
        self.session = self.output / 'Temp' / 'fooocus-session-123'
        self.session.mkdir(parents=True)
        self.config.temp_path = str(self.session)
        transient = self.session / 'unsaved.png'
        transient.touch()
        self.assertEqual(self.gallery.postprocess([transient]), ['temporary image'])
        self.copy_image.assert_called_once_with(transient)

    def test_unrelated_or_non_image_files_are_not_published_or_copied(self):
        sibling = self.output.with_name('outputs-backup')
        sibling.mkdir()
        private = sibling / 'a.png'
        private.touch()
        history = self.output / 'log.html'
        history.touch()
        for file in (private, history, self.output / '..' / sibling.name / 'a.png'):
            with self.subTest(file=file), self.assertRaises(ValueError):
                self.gallery.postprocess([file])
        self.copy_image.assert_not_called()

    def test_image_link_cannot_leave_the_output_folder(self):
        folder = self.root / 'elsewhere'
        folder.mkdir()
        (folder / 'image.png').touch()
        link = self.output / 'linked'
        try:
            if os.name == 'nt':
                import _winapi
                _winapi.CreateJunction(str(folder), str(link))
            else:
                link.symlink_to(folder, target_is_directory=True)
        except PermissionError as exc:
            self.skipTest(f'Directory links are unavailable: {exc}')
        with self.assertRaises(ValueError):
            self.gallery.postprocess([link / 'image.png'])
        # A link configured as the output root itself is allowed.
        self.config.path_outputs = str(link)
        self.assertEqual(self.gallery.postprocess([link / 'image.png']), [str(link / 'image.png')])
        self.copy_image.assert_not_called()

    def test_reserved_url_characters_in_output_path(self):
        from urllib.parse import unquote
        folder = self.output / 'Portraits #1 100%23'
        folder.mkdir()
        photo = folder / 'output.png'
        photo.touch()
        url, = self.gallery.postprocess([str(photo)])
        self.assertNotIn('#', url)
        self.assertEqual(unquote(url), str(photo))
        self.copy_image.assert_not_called()


class WebBootstrap(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('gradio'), 'Gradio is required for HTTP integration')
    def test_gallery_serves_originals_without_creating_session_files(self):
        script = """
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import modules
from PIL import Image
with tempfile.TemporaryDirectory() as root:
    session = Path(root) / 'session'
    outputs = Path(root) / 'outputs #1'
    session.mkdir()
    outputs.mkdir()
    os.environ['GRADIO_TEMP_DIR'] = str(session)
    import gradio as gr
    from fastapi.testclient import TestClient
    from modules.gradio_hijack import Gallery
    modules.config = SimpleNamespace(path_outputs=str(outputs), temp_path=str(session))
    with gr.Blocks(analytics_enabled=False) as blocks:
        gallery = Gallery()
    blocks.allowed_paths = [str(outputs)]
    file = outputs / 'picture.png'
    Image.new('RGB', (4, 4), 'red').save(file)
    with TestClient(gr.routes.App.create_app(blocks)) as client:
        assert gallery.get_block_name() == 'gallery'
        for _ in range(2):
            data, caption = gallery.postprocess([(str(file), 'CPP')])[0]
            assert caption == 'CPP' and data['is_file']
            url = '/file=' + Path(data['name']).as_posix()
            response = client.get(url)
            assert response.status_code == 200 and response.content == file.read_bytes()
        assert not gallery.temp_files and not any(session.rglob('*.png'))
        file.unlink()
        assert client.get(url).status_code == 404
        assert gallery.postprocess([str(file)]) == []
        temp = session / 'unsaved.png'
        Image.new('RGB', (4, 4), 'blue').save(temp)
        cached = Path(gallery.postprocess([str(temp)])[0]['name'])
        temp.unlink()
        assert cached.is_file() and cached.is_relative_to(session)
"""
        subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, timeout=90, check=True,
                       env=dict(os.environ, GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1'))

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
