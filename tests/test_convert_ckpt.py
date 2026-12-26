"""The portable .ckpt converter must validate inputs without torch available."""
import tempfile
import unittest
from pathlib import Path

from tools.sd_cpp import convert_ckpt_standalone as ckpt

HERE = Path(__file__).resolve().parent.parent / 'tools' / 'sd_cpp'


class FakeTensor:
    def __init__(self):
        self.detached = self.cloned = self.made_contiguous = False

    def detach(self):
        self.detached = True
        return self

    def untyped_storage(self):
        return self

    def data_ptr(self):
        return id(self)

    def clone(self):
        self.cloned = True
        return self

    def contiguous(self):
        self.made_contiguous = True
        return self


class ConvertCkptTest(unittest.TestCase):
    def test_prepare_unwraps_state_dict_and_keeps_only_tensors(self):
        tensor, wrapped = FakeTensor(), FakeTensor()
        data = {'state_dict': {'model.weight': tensor, 'meta': 7, 'loss': [1.]},
                'format': 'pt'}

        cleaned = ckpt.prepare(data)

        self.assertEqual(list(cleaned), ['model.weight'])
        self.assertIs(cleaned['model.weight'], tensor)
        self.assertTrue(tensor.detached and tensor.made_contiguous)
        self.assertFalse(tensor.cloned)
        # A plain tensor dict passes through without the state_dict hop.
        direct = ckpt.prepare({'a.weight': wrapped})
        self.assertEqual(list(direct), ['a.weight'])
        self.assertEqual(ckpt.prepare([1, 2, 3]), {})

    def test_shared_storage_and_existing_output(self):
        tensor = FakeTensor()
        ckpt.prepare({'a': tensor, 'b': tensor})
        self.assertTrue(tensor.cloned)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'a.ckpt'
            src.touch()
            dest = src.with_suffix('.safetensors')
            dest.write_bytes(b'keep')
            self.assertEqual(ckpt.main(['x', str(src)]), 1)
            self.assertEqual(dest.read_bytes(), b'keep')

    def test_legacy_zip_retries_without_mmap(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from zipfile import ZipFile

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'legacy.ckpt'
            with ZipFile(source, 'w') as archive:
                archive.writestr('data.pkl', b'fixture')
            calls = []

            def load(path, map_location=None, weights_only=False, mmap=None, **kwargs):
                record = dict(map_location=map_location, weights_only=weights_only, **kwargs)
                if mmap is not None:
                    record['mmap'] = mmap
                calls.append(record)
                if mmap:
                    raise RuntimeError('mmap is unavailable for this legacy archive')
                return {'weight': FakeTensor()}

            def save_file(tensors, target):
                Path(target).write_bytes(b'converted')

            fake_torch = SimpleNamespace(load=load)
            fake_safetensors = SimpleNamespace(save_file=save_file)
            with patch.dict(sys.modules, {'torch': fake_torch, 'safetensors.torch': fake_safetensors}):
                self.assertEqual(ckpt.main(['x', str(source)]), 0)
            self.assertTrue(calls[0].get('mmap'))
            self.assertNotIn('mmap', calls[1])
            self.assertEqual(source.with_suffix('.safetensors').read_bytes(), b'converted')

    def test_main_rejects_unsupported_names_before_torch_imports(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / 'modell.bin').write_bytes(b'x')
            (folder / 'modell.safetensors').write_bytes(b'already converted')
            (folder / 'modell.xyz').write_bytes(b'x')
            self.assertEqual(ckpt.main(['x', str(folder / 'modell.safetensors')]), 0)
            self.assertEqual(ckpt.main(['x', str(folder / 'modell.xyz')]), 2)
            self.assertEqual(ckpt.main(['x', str(folder / 'fehlt.ckpt')]), 1)
            self.assertEqual(ckpt.main(['x', str(folder / 'fehlt.safetensors')]), 1)
            self.assertEqual(ckpt.main(['x', str(folder / 'fehlt.xyz')]), 2)
            # A real pickle suffix reaches the torch import; without torch it
            # reports the missing dependency instead of crashing.
            self.assertEqual(ckpt.main(['x', str(folder / 'modell.bin')]), 1)

    def test_portable_bat_pair_ships_crlf_and_wires_the_standalone(self):
        bat = (HERE / 'Konvertiere-ckpt.bat').read_bytes()
        self.assertNotIn(b'\n', bat.replace(b'\r\n', b''))
        self.assertIn(b'convert_ckpt_standalone.py', bat)
        self.assertIn(b'python_embeded', bat)
        self.assertIn(b'set /p', bat)
        self.assertTrue((HERE / 'convert_ckpt_standalone.py').is_file())


if __name__ == '__main__':
    unittest.main()
