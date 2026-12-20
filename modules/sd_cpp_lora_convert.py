"""Local fal.ai adapter selection. The portable tool owns the conversion logic."""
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


def split_lora_files(config) -> list:
    from modules.sd_cpp_split import LORA_FOLDERS

    names = set()
    for folder in config.paths_loras:
        root = Path(folder).resolve()
        for family in LORA_FOLDERS.values():
            base = root / family
            if not base.is_dir() or not base.resolve().is_relative_to(root):
                continue
            for path in base.rglob('*'):
                if path.suffix.lower() != '.safetensors':
                    continue
                if path.stem.casefold().endswith(SDCPP_SUFFIX.casefold()):
                    continue
                relative = path.relative_to(root)
                try:
                    if _candidate(root, relative):
                        names.add(relative.as_posix())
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
