import os
import multiprocessing
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules import external_api
from modules import private_logger


def _append_child_history(directory, ready, proceed):
    def append(index):
        path = os.path.join(directory, f'child-{index}.png')
        private_logger.write_history('day', path, os.path.basename(path), [], None)

    append(0)
    ready.set()
    if not proceed.wait(60):
        raise RuntimeError('Timed out waiting for the second writer')
    for index in range(1, 5):
        append(index)


class TestExternalAPILog(unittest.TestCase):
    def test_unavailable_history_keeps_saved_images_and_fallback_copies(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(private_logger.modules.config, 'path_outputs', directory), \
                patch.object(private_logger.args_manager.args, 'disable_image_log', False), \
                patch.object(private_logger, 'write_history', side_effect=PermissionError('locked')), \
                patch('builtins.print') as report:
            pixels = np.full((8, 8, 3), 123, dtype=np.uint8)
            image = private_logger.log(pixels, [], output_format='png')
            copy = private_logger.persist_image_copy(image, 'png', [], None)
            self.assertNotEqual(image, copy)
            for path in (image, copy):
                with Image.open(path) as saved:
                    np.testing.assert_array_equal(saved, pixels)
            self.assertIn('could not update log.html', str(report.call_args))
            with patch.object(Image.Image, 'save', side_effect=OSError('disk full')), \
                    self.assertRaisesRegex(OSError, 'disk full'):
                private_logger.log(pixels, [], output_format='png')
            self.assertEqual(len(list(Path(directory).rglob('*.png'))), 2)

    def test_image_and_fallback_copies_survive_repeated_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for extension in ('png', 'jpeg', 'webp'):
                with self.subTest(format=extension):
                    name = f'image.{extension}'
                    candidate = ('day', str(root / name), name)
                    with patch.object(private_logger, 'generate_temp_filename', return_value=candidate), \
                         patch.object(private_logger.args_manager.args, 'disable_image_log', False):
                        black = np.zeros((8, 8, 3), dtype=np.uint8)
                        first = Path(private_logger.log(black, [], output_format=extension))
                        original = first.read_bytes()
                        second = Path(private_logger.log(black + 255, [], output_format=extension))
                        copy = Path(private_logger.persist_image_copy(first, extension, [], None))
                    self.assertEqual(len({first, second, copy}), 3)
                    self.assertEqual(first.read_bytes(), original)
                    self.assertEqual(copy.read_bytes(), original)
                    with Image.open(second) as image:
                        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_two_processes_preserve_every_history_entry(self):
        ctx = multiprocessing.get_context('spawn')
        ready, proceed = ctx.Event(), ctx.Event()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'log.html'
            log.write_text('legacy entry', encoding='utf-8')
            child = ctx.Process(target=_append_child_history, args=(directory, ready, proceed))
            child.start()
            try:
                self.assertTrue(ready.wait(90))
                proceed.set()
                for index in range(5):
                    name = f'parent-{index}.png'
                    private_logger.write_history('day', os.path.join(directory, name), name, [], None)
                child.join(60)
                self.assertEqual(child.exitcode, 0)
            finally:
                if child.is_alive():
                    child.terminate()
                child.join()
                child.close()
            text = log.read_text(encoding='utf-8')
            self.assertEqual(text.count('legacy entry'), 1)
            for owner in ('parent', 'child'):
                for index in range(5):
                    self.assertEqual(text.count(f'id="{owner}-{index}_png"'), 1)

    @staticmethod
    def _append(root, index):
        name = f'image-{index}.png'
        private_logger.write_history('day', str(root / name), name, [], None)

    def _older(self, page):
        match = re.search(r'href="(log-[0-9a-f]{32}\.html)">Older</a>', page.read_text(encoding='utf-8'))
        self.assertIsNotNone(match)
        return page.with_name(match[1])

    def test_history_rolls_over_and_preserves_every_link_across_appends(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(private_logger, '_HISTORY_MAX_ENTRIES', 2):
            root = Path(directory)
            latest = root / 'log.html'
            for index in range(2):
                self._append(root, index)
            first = latest.read_bytes()
            self.assertNotIn(b'>Older</a>', first)
            for index in range(2, 6):
                self._append(root, index)
            middle = self._older(latest)
            oldest = self._older(middle)
            self.assertEqual(oldest.read_bytes(), first)
            for page, indices in ((latest, [5, 4]), (middle, [3, 2]), (oldest, [1, 0])):
                html = page.read_text(encoding='utf-8')
                self.assertIn('href="log.html">Latest</a>', html)
                self.assertEqual(re.findall(r'id="image-(\d+)_png"', html), list(map(str, indices)))
                self.assertEqual(html.count('<!--fooocus-log-split-->'), 2)
            self.assertEqual(len(list(root.glob('log*.html'))), 3)

    def test_oversized_legacy_log_streams_to_archive_without_hard_links(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(private_logger.os, 'link', side_effect=OSError):
            root = Path(directory)
            latest = root / 'log.html'
            original = b'<html><body>' + b'x' * (1024 * 1024) + b'</body></html>'
            latest.write_bytes(original)
            self._append(root, 1)
            self._append(root, 2)
            self.assertEqual(self._older(latest).read_bytes(), original)
            self.assertLess(latest.stat().st_size, 16384)
            self.assertEqual(list(root.glob('*.tmp')), [])

    def test_legacy_split_history_and_unrecognized_documents_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            latest = root / 'log.html'
            latest.write_bytes(b'<html><!--fooocus-log-split-->old entry<!--fooocus-log-split--></html>')
            self._append(root, 1)
            self.assertEqual(latest.read_bytes().count(b'old entry'), 1)
            self.assertNotIn(b'>Older</a>', latest.read_bytes())
            for original in (b'<HTML><body>legacy</body></HTML>',
                             b'old<!--fooocus-log-split-->partial<!--fooocus-log-split-->end<!--fooocus-log-split-->'):
                latest.write_bytes(original)
                self._append(root, 2)
                self.assertEqual(self._older(latest).read_bytes(), original)

    def test_rollover_replace_failure_leaves_the_entire_previous_chain_intact(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(private_logger, '_HISTORY_MAX_ENTRIES', 1):
            root = Path(directory)
            latest = root / 'log.html'
            self._append(root, 0)
            self._append(root, 1)
            before = {path.name: path.read_bytes() for path in root.glob('*.html')}
            replace = os.replace

            def fail_latest(source, target):
                if Path(target) == latest:
                    raise PermissionError('busy')
                replace(source, target)

            for hard_links in (True, False):
                link = os.link if hard_links else None
                with (patch.object(private_logger.os, 'replace', side_effect=fail_latest),
                      patch.object(private_logger.os, 'link', side_effect=link or OSError),
                      self.assertRaisesRegex(PermissionError, 'busy')):
                    self._append(root, 2)
                self.assertEqual({path.name: path.read_bytes() for path in root.glob('*.html')}, before)
                self.assertEqual(list(root.glob('*.tmp')), [])
            self._append(root, 2)
            self.assertEqual(self._older(latest).read_bytes(), before['log.html'])

    def test_failed_history_replace_keeps_the_previous_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = root / 'log.html'
            history.write_text('previous', encoding='utf-8')
            with patch.object(private_logger.os, 'replace', side_effect=OSError('busy')), self.assertRaises(OSError):
                private_logger.write_history('day', str(root / 'new.png'), 'new.png', [], None)
            self.assertEqual(history.read_text(encoding='utf-8'), 'previous')
            self.assertEqual(list(root.glob('*.tmp')), [])

    def test_direct_api_image_is_written_to_daily_html_log(self):
        metadata = [
            ('Prompt', 'prompt', 'a glass city at sunrise & <blue>'),
            ('Negative Prompt', 'negative_prompt', 'fog'),
        ]
        metadata.extend(external_api.get_generation_metadata(
            external_api.PROVIDER_FAL,
            'fal:nano-banana-2'))
        task = {
            'positive': ['a glass city at sunrise & <blue>'],
            'negative': ['fog'],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            day_dir = os.path.join(temp_dir, '2026-07-27')
            image_path = os.path.join(day_dir, 'api-image.png')
            with patch.object(
                    private_logger.args_manager.args, 'disable_image_log', False), \
                    patch.object(private_logger.modules.config, 'path_outputs', temp_dir), \
                    patch.object(
                        private_logger,
                        'generate_temp_filename',
                        return_value=('2026-07-27', image_path, 'api-image.png')):
                saved_path = private_logger.log(
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    metadata,
                    output_format='png',
                    task=task)

            with open(os.path.join(day_dir, 'log.html'), encoding='utf-8') as log_file:
                html = log_file.read()

        self.assertEqual(saved_path, image_path)
        self.assertEqual(2, html.count('a glass city at sunrise &amp; &lt;blue&gt;'))
        self.assertNotIn('<blue>', html)
        self.assertIn('Nano Banana 2', html)
        self.assertIn('Local Refinement', html)
        self.assertIn('Disabled', html)


if __name__ == '__main__':
    unittest.main()
