from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class TestDockerConfig(unittest.TestCase):
    def test_docker_and_podman_run_the_image_built_from_this_checkout(self):
        image = yaml.safe_load((ROOT / 'docker-compose.yml').read_text())['services']['app']['image']
        self.assertEqual(image, 'fooocus-forward:edge')
        guide = (ROOT / 'docker.md').read_text(encoding='utf-8')
        for engine in ('docker', 'podman'):
            commands = guide.split(f'{engine} build -t {image} .\n', 1)[1].split('```', 1)[0].strip()
            self.assertTrue(commands.startswith(f'{engine} run '))
            self.assertEqual(commands.splitlines()[-1], image)

    def test_gradio_compatibility_is_resolved_in_one_install(self):
        dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
        requirements = (ROOT / 'requirements_versions.txt').read_text(encoding='utf-8').splitlines()
        for value in ('gradio==3.41.2', 'starlette<1.0.0', 'fastapi<1', 'Jinja2>=3.1,<4'):
            self.assertIn(value, requirements)
        self.assertIn('-r /tmp/requirements_docker.txt -r /tmp/requirements_versions.txt', dockerfile)
        self.assertNotIn('--force-reinstall', dockerfile)
        self.assertIn('python -m pip check', dockerfile)

    def test_large_models_are_excluded_from_nested_build_folders(self):
        for name in ('gguf', 'sft', 'part', 'safetensors', 'ckpt'):
            self.assertIn('*.' + name, (ROOT / '.gitignore').read_text().splitlines())
            self.assertIn('**/*.' + name, (ROOT / '.dockerignore').read_text().splitlines())

    def test_compose_bypasses_proxies_for_gradio_self_check(self):
        compose = yaml.safe_load(
            (ROOT / 'docker-compose.yml').read_text(encoding='utf-8')
        )
        environment = compose['services']['app']['environment']

        self.assertIn('NO_PROXY=localhost,127.0.0.1,::1', environment)
        self.assertIn('HTTP_PROXY=', environment)
        self.assertIn('HTTPS_PROXY=', environment)

    def test_entrypoint_repairs_mounts_and_drops_root(self):
        entrypoint = (ROOT / 'entrypoint.sh').read_text(encoding='utf-8')

        self.assertIn('ln -sfn "$DATADIR/$1" "$ORIGINALDIR/$1"', entrypoint)
        self.assertIn('chown -R "$APP_USER:$APP_GROUP"', entrypoint)
        self.assertIn(
            'exec gosu "$APP_USER:$APP_GROUP" python launch.py "$@"',
            entrypoint,
        )


if __name__ == '__main__':
    unittest.main()
