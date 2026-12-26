"""Every modules.* import must resolve to a file in this repository.

Catches packaging and refactor mistakes where a shipped module imports a
module that no longer exists, before they reach a machine without torch.
"""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent


def module_files():
    yield from (ROOT / 'modules').glob('*.py')
    yield from (ROOT / 'tools').rglob('*.py')
    yield from (ROOT / 'tests').glob('*.py')


class TestModuleGraph(unittest.TestCase):
    def test_modules_imports_resolve_to_repository_files(self):
        checked = 0
        for path in module_files():
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('modules'):
                    checked += 1
                    parts = node.module.split('.')
                    target = ROOT.joinpath(*parts)
                    self.assertTrue(target.with_suffix('.py').is_file()
                                    or (target / '__init__.py').is_file(),
                                    f'{path.relative_to(ROOT)} imports missing {node.module}')
                    if node.module == 'modules':
                        for alias in node.names:
                            self.assertTrue((ROOT / 'modules' / (alias.name + '.py')).is_file()
                                            or (ROOT / 'modules' / alias.name / '__init__.py').is_file(),
                                            f'{path.relative_to(ROOT)} imports missing modules.{alias.name}')
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == 'modules' or alias.name.startswith('modules.'):
                            checked += 1
                            parts = alias.name.split('.')
                            target = ROOT.joinpath(*parts)
                            self.assertTrue(target.with_suffix('.py').is_file()
                                            or (target / '__init__.py').is_file(),
                                            f'{path.relative_to(ROOT)} imports missing {alias.name}')
        self.assertGreater(checked, 20)

    def test_standalone_demo_imports_resolve(self):
        for relative in ('experiments_expansion.py', 'extras/facexlib/utils/face_utils.py'):
            path = ROOT / relative
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if node.module == 'extras.expansion' or node.module.startswith('extras.facexlib'):
                    target = ROOT.joinpath(*node.module.split('.'))
                    self.assertTrue(target.with_suffix('.py').is_file()
                                    or (target / '__init__.py').is_file(),
                                    f'{relative} imports missing {node.module}')
