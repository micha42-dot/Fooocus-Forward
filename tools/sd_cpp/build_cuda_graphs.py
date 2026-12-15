"""Build the pinned CUDA backend with Graphs enabled, alongside the normal portable runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

GGML = '5db9ef67837ac4595b7d1470ef8070bf6c69b0f3'
SOURCE_HASH = '23778137f6a47030f08661178c8898fa050ac6fd7e905236b0956a0b66520c10'
PACKAGE_HASH = 'bf7bf13990380f3c92289b37deb0bf2281609ad7a1ff5d404c89e6a3fbdc2a53'
ARCHITECTURES = '61;70;75;80;86;89;90;100;120'


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')


def cmake_args(source, build, architectures=ARCHITECTURES):
    # Match the sd.cpp ggml ABI. ggml standalone otherwise uses shorter tensor names.
    return ['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=cl.exe', '-DCMAKE_CXX_COMPILER=cl.exe',
            '-DCMAKE_C_FLAGS=/DGGML_MAX_NAME=160', '-DCMAKE_CXX_FLAGS=/bigobj /DGGML_MAX_NAME=160',
            '-DCMAKE_CUDA_FLAGS=-DGGML_MAX_NAME=160', '-DGGML_NATIVE=OFF',
            '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_CUDA=ON',
            '-DGGML_CUDA_GRAPHS=ON', '-DCMAKE_CUDA_ARCHITECTURES=' + architectures,
            '-DGGML_BUILD_EXAMPLES=OFF', '-DGGML_BUILD_TESTS=OFF']


def stage(package, backend, folder):
    folder.mkdir()
    with ZipFile(package) as archive:
        for entry in archive.infolist():
            name = Path(entry.filename)
            if name.parent != Path('cuda') or name.name == 'ggml-cuda.dll':
                continue
            with archive.open(entry) as src, (folder / name.name).open('xb') as out:
                shutil.copyfileobj(src, out)
    shutil.copyfile(backend, folder / 'ggml-cuda.dll')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_zip', type=Path)
    parser.add_argument('cuda_zip', type=Path)
    parser.add_argument('portable_root', type=Path)
    parser.add_argument('--check', action='store_true', help='Verify inputs and report missing tools without building.')
    parser.add_argument('--arch', choices=ARCHITECTURES.split(';'), help='Build only one SM, e.g. 89 for Ada.')
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 2), help='Parallel NVCC jobs.')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    verify(args.source_zip, SOURCE_HASH)
    verify(args.cuda_zip, PACKAGE_HASH)
    print('Both pinned archives verified.')
    missing = [tool for tool in ('cmake', 'ninja', 'cl.exe', 'nvcc') if not shutil.which(tool)]
    if missing:
        print('Missing build tools:', ', '.join(missing))
    if args.check:
        return
    if missing:
        raise SystemExit('Run from a Visual Studio x64 developer prompt with the CUDA 12.8 toolkit.')
    root = args.portable_root.resolve(strict=True)
    target = root / 'cuda-graphs'
    if target.exists() or not (root / 'cuda/sd-cli.exe').is_file():
        raise SystemExit('Expected an existing portable CUDA installation and an unused cuda-graphs folder.')
    with tempfile.TemporaryDirectory(prefix='forward-build-') as name:
        work = Path(name)
        with ZipFile(args.source_zip) as archive:
            archive.extractall(work)
        build = work / 'build'
        subprocess.run(cmake_args(work / ('ggml-' + GGML), build, args.arch or ARCHITECTURES), check=True)
        subprocess.run(['cmake', '--build', str(build), '--target', 'ggml-cuda', '--parallel', str(args.jobs)], check=True)
        backend = build / 'bin/ggml-cuda.dll'
        with backend.open('rb') as dll:
            if b'GGML_CUDA_GRAPH_DEBUG' not in dll.read():
                raise RuntimeError('Built backend lacks Graphs support.')
        with tempfile.TemporaryDirectory(dir=root, prefix='forward-stage-') as staging:
            candidate = Path(staging) / 'cuda-graphs'
            stage(args.cuda_zip, backend, candidate)
            probe = subprocess.run([str(candidate / 'sd-cli.exe'), '--list-devices'], cwd=candidate,
                                   capture_output=True, timeout=60, check=True)
            if not any(line.split()[:1] == [b'CUDA0'] for line in probe.stdout.splitlines()):
                raise RuntimeError('CUDA probe failed. Expose torch/lib or the CUDA 12 runtime on PATH.')
            candidate.rename(target)
    print('Built isolated runtime:', target)


if __name__ == '__main__':
    main()
