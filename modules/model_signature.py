"""Model cache invalidation for POSIX and Windows filesystems."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class _BasicInfo(ctypes.Structure):
        _fields_ = [('creation', ctypes.c_longlong), ('access', ctypes.c_longlong),
                    ('write', ctypes.c_longlong), ('change', ctypes.c_longlong),
                    ('attributes', wintypes.DWORD)]

    _basic_info = ctypes.WinDLL('kernel32').GetFileInformationByHandleEx
    _basic_info.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.POINTER(_BasicInfo), wintypes.DWORD)
    _basic_info.restype = wintypes.BOOL


def change_time_ns(path, stat):
    # Windows st_ctime records creation. In-place copies can retain the original
    # last-write time, but NTFS still updates FILE_BASIC_INFO.ChangeTime.
    if os.name == 'nt':
        info = _BasicInfo()
        try:
            with open(path, 'rb', buffering=0) as stream:
                handle = msvcrt.get_osfhandle(stream.fileno())
                if _basic_info(handle, 0, ctypes.byref(info), ctypes.sizeof(info)) and info.change:
                    return info.change * 100
        except OSError:
            pass  # Some shared libraries only allow stat while a model is open.
    return stat.st_ctime_ns


def file_signature(path, stat=None):
    if stat is None:
        stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns, change_time_ns(path, stat), stat.st_dev, stat.st_ino


def inspect_header(path, inspect, *args):
    """Reuse lightweight header checks only while the same model is on disk."""
    stat = path.stat()
    if stat.st_size < 1024 * 1024:
        # Tiny files may be rewritten more than once per filesystem clock tick.
        return inspect(path, *args)
    return _header_result(path, file_signature(path, stat), inspect, args)


@lru_cache(maxsize=256)
def _header_result(path, signature, inspect, args):
    # Cache only the validation result, never a mapping, tensor or file handle.
    result = inspect(path, *args)
    if signature != file_signature(path):
        raise OSError('Model changed during header validation')
    return result


def digest_path(path):
    key = hashlib.sha256(os.fsencode(str(path))).hexdigest()
    return Path(__file__).resolve().parents[1] / 'cache' / 'model-digests' / key


def cached_digest(path, signature):
    """Reuse a full weight hash for both catalog checks and image metadata."""
    if signature[0] < 1024 * 1024:
        return None
    try:
        stamp, digest = digest_path(path).read_text(encoding='ascii').rsplit(' ', 1)
        if stamp == str(signature) and re.fullmatch('[0-9a-f]{64}', digest):
            return digest
    except (OSError, ValueError):
        pass
    return None


HASH_SHA256_LENGTH = 10


def sha256(filename, use_addnet_hash=False, length=HASH_SHA256_LENGTH):
    if use_addnet_hash:
        with open(filename, "rb") as file:
            sha256_value = addnet_hash_safetensors(file)
    else:
        sha256_value = calculate_sha256(filename)

    return sha256_value[:length] if length is not None else sha256_value


def addnet_hash_safetensors(b):
    """kohya-ss hash for safetensors from https://github.com/kohya-ss/sd-scripts/blob/main/library/train_util.py"""
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    b.seek(0)
    header = b.read(8)
    n = int.from_bytes(header, "little")

    offset = n + 8
    b.seek(offset)
    for chunk in iter(lambda: b.read(blksize), b""):
        hash_sha256.update(chunk)

    return hash_sha256.hexdigest()


def calculate_sha256(filename) -> str:
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(blksize), b""):
            hash_sha256.update(chunk)

    return hash_sha256.hexdigest()
