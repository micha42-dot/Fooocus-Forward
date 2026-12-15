"""Build the Fooocus edit companion using pinned local archives. See docs/local-backends.md."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile


PATCH = Path(__file__).with_name('fooocus-inpaint.patch').resolve()
SD = '999f489'
GGML = '5db9ef67837ac4595b7d1470ef8070bf6c69b0f3'


def verified(path, digest):
    checksum = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    if checksum.hexdigest() != digest:
        raise ValueError(f'Unexpected SHA-256 for {path}')
    return ZipFile(path)


def build(sd, ggml, package, work, kv=False, detail=False):
    work.mkdir(parents=True, exist_ok=False)
    work = work.resolve()
    with verified(sd, '6bbceda2171d1e2d8e948453ca9735aeffe9eae948a5abcd360b9d1e29066576') as archive:
        archive.extractall(work)
    with verified(ggml, '23778137f6a47030f08661178c8898fa050ac6fd7e905236b0956a0b66520c10') as archive:
        archive.extractall(work)
    source = work / ('stable-diffusion.cpp-' + SD)
    host = 'forward-detail' if detail else 'forward-kv' if kv else None
    patch = PATCH.with_name(host + '.patch') if host else PATCH
    subprocess.run(['git', 'apply', '--no-index', str(patch)], cwd=source, check=True)
    lib = work / 'lib'
    lib.mkdir()
    with verified(package, '99bd2be11526ea4f9d733af20c65ce0ce0ad02dc2aa0786a4bd323f26562257d') as archive:
        for name in ('ggml', 'ggml-base'):
            dll = name + '.dll'
            (lib / dll).write_bytes(archive.read('SDXL-Test/cpu/' + dll))
            symbols = subprocess.check_output(['llvm-readobj', '--coff-exports', dll], cwd=lib, text=True)
            exports = re.findall(r'^  Name: (\w+)$', symbols, re.M)
            if not exports:
                raise RuntimeError(f'Missing exports from {dll}')
            (lib / (name + '.def')).write_text(f'LIBRARY {dll}\nEXPORTS\n' + '\n'.join(exports) + '\n', 'ascii')
            subprocess.run(['llvm-dlltool', '-m', 'i386:x86-64', '-d', name + '.def',
                            '-l', 'lib' + name + '.a'], cwd=lib, check=True)
    (lib / 'ggml-config.cmake').write_text(
        'add_library(ggml INTERFACE IMPORTED GLOBAL)\n'
        'set_target_properties(ggml PROPERTIES INTERFACE_INCLUDE_DIRECTORIES '
        '"${CMAKE_CURRENT_LIST_DIR}/../ggml-' + GGML + '/include" INTERFACE_LINK_LIBRARIES '
        '"${CMAKE_CURRENT_LIST_DIR}/libggml.a;${CMAKE_CURRENT_LIST_DIR}/libggml-base.a" '
        'INTERFACE_COMPILE_DEFINITIONS "GGML_SHARED;GGML_BACKEND_DL")\n', 'utf-8')
    binary = work / 'build'
    optimization = '-O2' if host else '-O1'
    version = 'forward-detail-1' if detail else 'forward-kv-2' if kv else 'fooocus-inpaint-1'
    subprocess.run(['cmake', '-S', str(source), '-B', str(binary), '-G', 'Ninja',
                    '-DCMAKE_C_COMPILER=clang', '-DCMAKE_CXX_COMPILER=clang++', f'-Dggml_DIR={lib}',
                    '-DSD_USE_SYSTEM_GGML=ON', '-DCMAKE_CXX_FLAGS=-DGGML_MAX_NAME=160',
                    '-DSD_BUILD_EXAMPLES=ON', '-DSD_OPENSSL=OFF', '-DSD_WEBP=OFF', '-DSD_WEBM=OFF',
                    '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_CXX_FLAGS_RELEASE={optimization} -DNDEBUG -Wno-deprecated-declarations',
                    '-DCMAKE_EXE_LINKER_FLAGS=-static -s', '-DGIT_EXE=OFF', '-DSDCPP_BUILD_COMMIT=' + SD,
                    '-DSDCPP_BUILD_VERSION=' + version,
                    *(['-DSD_BUILD_SHARED_LIBS=ON', '-DCMAKE_SHARED_LINKER_FLAGS=-static -s'] if host else [])], check=True)
    subprocess.run(['cmake', '--build', str(binary), '--target', 'sd-cli', '--parallel', '5'], check=True)
    if host:
        shutil.copyfile(binary / 'bin' / (host + '.dll'), lib / (host + '.dll'))
        shutil.copyfile(source / 'LICENSE', lib / (host + '-LICENSE.txt'))
    exe = host + '.exe' if host else 'fooocus-cli.exe'
    shutil.copyfile(binary / 'bin/sd-cli.exe', lib / exe)
    print(lib / exe)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('sd', 'ggml', 'package', 'work'):
        parser.add_argument(argument, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--detail', action='store_true', help='Build the experimental SDXL detail filter.')
    group.add_argument('--kv', action='store_true', help='Build the SDXL text cache instead of the inpaint companion.')
    build(**vars(parser.parse_args()))
