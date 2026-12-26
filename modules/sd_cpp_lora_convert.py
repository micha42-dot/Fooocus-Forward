"""Local fal.ai adapter selection. The portable tool owns the conversion logic."""
import os
from functools import lru_cache
from pathlib import Path

from tools.sd_cpp.convert_fal_lora_standalone import CPP_PREFIX, FAL_PREFIX, SDCPP_SUFFIX, convert


def _candidate(root, relative):
    from modules.sd_cpp_split import LORA_FOLDERS

    if (relative.anchor or len(relative.parts) < 2 or '..' in relative.parts
            or relative.parts[0] not in LORA_FOLDERS.values()
            or relative.suffix.lower() != '.safetensors'
            or any(':' in part or part.endswith((' ', '.')) for part in relative.parts)):
        return None
    family = (root / relative.parts[0]).resolve()
    path = (root / relative).resolve()
    if (family.is_relative_to(root) and family != root and path.is_relative_to(family)
            and path.suffix.lower() == '.safetensors' and path.is_file()):
        return path


@lru_cache(maxsize=4096)
def _cached_candidate(root, relative, signature):
    """Cache only path validation; directory entries are always read fresh."""
    return _candidate(root, relative)


def _scan_directory(root, directory, relative):
    """Read one directory without hiding same-timestamp file changes."""
    files, folders = [], []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        folders.append(entry.name)
                        continue
                    if not entry.is_file(follow_symlinks=True):
                        continue
                    path = Path(entry.name)
                    if path.suffix.lower() != '.safetensors':
                        continue
                    if path.stem.casefold().endswith(SDCPP_SUFFIX.casefold()):
                        continue
                    child = relative / path
                    stat = entry.stat(follow_symlinks=True)
                    signature = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
                    if _cached_candidate(root, child, signature):
                        files.append(child.as_posix())
                except (OSError, RuntimeError):
                    continue
    except OSError:
        return (), ()
    return tuple(files), tuple(folders)


def clear_lora_cache():
    """Explicit invalidation for callers that replace a whole model library."""
    _cached_candidate.cache_clear()


def split_lora_files(config) -> list:
    from modules.sd_cpp_split import LORA_FOLDERS

    names = set()

    def walk(root, directory, relative):
        files, folders = _scan_directory(root, directory, relative)
        names.update(files)
        for folder in folders:
            walk(root, directory / folder, relative / folder)

    for folder in config.paths_loras:
        try:
            root = Path(folder).resolve()
        except (OSError, RuntimeError):
            continue
        for family in LORA_FOLDERS.values():
            base = root / family
            try:
                if not base.is_dir() or not base.resolve().is_relative_to(root):
                    continue
                walk(root, base.resolve(), Path(family))
            except (OSError, RuntimeError):
                continue
    return sorted(names)


def resolve(config, name: str) -> Path:
    if isinstance(name, str) and name and chr(0) not in name:
        for folder in config.paths_loras:
            try:
                path = _candidate(Path(folder).resolve(), Path(name))
            except (OSError, RuntimeError):
                continue
            if path:
                return path
    raise FileNotFoundError('Select an existing LoRA inside a supported model folder.')
