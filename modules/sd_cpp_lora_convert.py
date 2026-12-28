"""Local fal.ai adapter selection. The portable tool owns the conversion logic."""
import os
from functools import lru_cache
from pathlib import Path

from tools.sd_cpp.convert_fal_lora_standalone import CPP_PREFIX, FAL_PREFIX, SDCPP_SUFFIX, convert


# Gradio 3 dropdowns return strings. The suffix identifies one configured
# library when several contain the same relative name. Never open it as a path.
_ROOT_SEPARATOR = '  |  '


def _candidate(root, relative):
    from modules.sd_cpp_split import LORA_FOLDERS

    if (relative.anchor or len(relative.parts) < 2 or '..' in relative.parts
            or relative.parts[0].casefold() not in {name.casefold() for name in LORA_FOLDERS.values()}
            or relative.suffix.lower() != '.safetensors'
            or any('|' in part or ':' in part or part.endswith((' ', '.')) for part in relative.parts)):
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
    families = {name.casefold() for name in LORA_FOLDERS.values()}

    def walk(root, directory, relative):
        files, folders = _scan_directory(root, directory, relative)
        if len(config.paths_loras) > 1:
            names.update(name + _ROOT_SEPARATOR + str(root) for name in files)
        else:
            names.update(files)
        for folder in folders:
            walk(root, directory / folder, relative / folder)

    for folder in config.paths_loras:
        try:
            root = Path(folder).resolve()
            with os.scandir(root) as entries:
                folders = [e.name for e in entries if e.name.casefold() in families]
        except (OSError, RuntimeError):
            continue
        for family in folders:
            base = root / family
            try:
                if not base.is_dir() or not base.resolve().is_relative_to(root):
                    continue
                walk(root, base.resolve(), Path(family))
            except (OSError, RuntimeError):
                continue
    return sorted(names)


def _selection(config, name):
    if isinstance(name, str) and name and chr(0) not in name:
        relative, separator, label = name.partition(_ROOT_SEPARATOR)
        for folder in config.paths_loras:
            try:
                root = Path(folder).resolve()
                if separator and label != str(root):
                    continue
                source = _candidate(root, Path(relative))
            except (OSError, RuntimeError):
                continue
            if source:
                return root, source
    raise FileNotFoundError('Select an existing LoRA inside a supported model folder.')


def resolve(config, name: str) -> Path:
    return _selection(config, name)[1]


def convert_selected(config, name):
    """Report a saved path only after checking the published file and the LoRA lookup."""
    from modules import sd_cpp, sd_cpp_split

    if not name:
        return 'Select a LoRA first.', None
    root, source = _selection(config, name)
    target = source.with_name(source.stem + SDCPP_SUFFIX + source.suffix)
    relative = target.relative_to(root)
    backend = next((key for key, family in sd_cpp_split.LORA_FOLDERS.items()
                    if relative.parts[0].casefold() == family.casefold()), None)
    if backend is None or source.stem.casefold().endswith(SDCPP_SUFFIX.casefold()):
        raise ValueError('Select an original LoRA inside its model family folder.')
    # The renderer looks up a relative name in configured folder order.
    # A different file earlier in that order would silently win.
    for folder in config.paths_loras:
        library = Path(folder).resolve()
        if library == root:
            break
        other = library / relative
        if other.is_file():
            raise ValueError(f'The LoRA menu would load {other} instead. '
                             'Give the source a unique filename first.')
    if target.is_symlink() or target.resolve() != target:
        raise ValueError(f'The output path is a link. Nothing was overwritten: {target}')
    try:
        report = convert(source, target)
    except FileExistsError:
        if not target.is_file():
            raise
        message = 'File already exists. Nothing was overwritten.'
    else:
        if not report['mapped']:
            sample = ', '.join(repr(key[:120]) for key in report['unmapped'][:2])
            return (f'No copy created. No {FAL_PREFIX} keys in {source}. '
                    f'Example keys: {sample or "(none)"}.', None)
        message = (f'Created a copy. Renamed {report["mapped"]} keys, including '
                   f'{report["layerwise"]} text fusion keys. Left {len(report["unmapped"])} unchanged.')

    if not target.is_file() or target.is_symlink() or target.resolve() != target:
        raise OSError(f'Cannot confirm the output file at {target}. Check the folder and try again.')

    # Scan only LoRAs. Offline checkpoint folders must not break this update.
    try:
        folders = [folder for folder in config.paths_loras if Path(folder).is_dir()]
        filenames = config.get_model_filenames(folders)
        entry = next((item for item in sd_cpp_split.lora_choices(filenames, backend)
                      if Path(item) == relative), None)
        if entry is None:
            raise ValueError('File missing from the LoRA menu. Check the folder and refresh.')
        (loaded, _), = sd_cpp.resolve_loras([(entry, 1.0)], folders)
        if loaded != target:
            raise ValueError(f'The LoRA menu resolves to a different file: {loaded}')
    except (OSError, ValueError, sd_cpp.BackendError) as error:
        return f'File found at {target}, but unavailable in Models > LoRAs. {error}', None
    config.lora_filenames = filenames
    return f'{message} Select {backend.removesuffix(" (CPP)")} under Base Model, then Models > LoRAs > {entry}.', target
