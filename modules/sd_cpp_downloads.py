"""Catalog and explicit downloads for local CPP models."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile
from threading import Lock
from urllib.request import urlopen

from modules import sd_cpp, sd_cpp_split


@dataclass(frozen=True)
class Download:
    repo: str
    revision: str
    path: str
    size: int
    sha256: str

    @property
    def filename(self):
        return self.path.rsplit('/', 1)[-1]

    @property
    def url(self):
        return f'https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.path}'


QWEN3_4B = Download('unsloth/Qwen3-4B-GGUF', '22c9fc8a8c7700b76a1789366280a6a5a1ad1120',
    'Qwen3-4B-Q4_K_M.gguf', 2497281312, 'f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a')
QWEN3_INSTRUCT = Download('unsloth/Qwen3-4B-Instruct-2507-GGUF', 'a06e946bb6b655725eafa393f4a9745d460374c9',
    'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', 2497281120, '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597')
QWEN3_VL_4B = Download(
    'Qwen/Qwen3-VL-4B-Instruct-GGUF', '1cd86afb9a95c410a6038ab3b40d8b578c892266',
    'Qwen3VL-4B-Instruct-Q4_K_M.gguf', 2497281664, '66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a',
)
ATOMICCHAT_ENCODERS = {
    variant: Download('AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF',
                      '84746e03e397cb042bd264c0cb9e40db9398c001',
                      f'Qwen3-VL-4B-Instruct-Uncensored-{variant}.gguf', size, digest)
    for variant, size, digest in (
        ('AD-Q4_K', 2488824256, '6839783f1d21a9f45ec0aa652749185c082f0bf6ba6d00c230307fd9055cec68'),
        ('AD-Q6_K', 3677270976, '5e2345e245407d574dc3358f1dd54345d3cab8077c11ecae06d511e53d847628'),
        ('Q8_0', 4280406688, '6440e871673bb414c0e026c39147ca2f453d3a8a7492cf53230693b02ee7ad8e'),
        ('BF16', 8051286688, 'aab54af86ba60d821b4f61a074544c3a4eee2523abcb04c105741efebe6995d1'),
    )
}
FOOOCUS_UPSCALER = Download(
    'lllyasviel/misc', '71f7a66a7affe631c64af469fe647217d422cac0',
    'fooocus_upscaler_s409985e5.bin', 33636613, 'b2a66d21d2e44d2b59c53414419279763a423a61f05bc43d7c24e0489aeca5a3',
)
KREA_VISION = Download(
    QWEN3_VL_4B.repo, QWEN3_VL_4B.revision, 'mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf',
    453974304, '30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d',
)

CHECKPOINTS = {
    'SDXL': (
        ('Stable Diffusion XL 1.0', Download(
            'stabilityai/stable-diffusion-xl-base-1.0', '462165984030d82259a11f4367a4eed129e94a7b',
            'sd_xl_base_1.0.safetensors', 6938078334, '31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b')),
        ('RealVisXL V5.0 FP16', Download(
            'SG161222/RealVisXL_V5.0', 'ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc',
            'RealVisXL_V5.0_fp16.safetensors', 6938065488, '6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e5643b80')),
        ('Realism Engine SDXL v3.0 VAE', Download(
            'misri/realismEngineSDXL_v30VAE', '7d2f2de544b4aa26148b3a16b3469ed6dbb38a5c',
            'realismEngineSDXL_v30VAE.safetensors', 6938040682, '2d5af237268a912185c0d69ee179b4b1377dd25b01c638ff08f9f6665e68b410')),
    ),
    'SD15': (
        ('Stable Diffusion 1.5', Download(
            'stable-diffusion-v1-5/stable-diffusion-v1-5', '451f4fe16113bff5a5d2269ed5ad43b0592e9a14',
            'v1-5-pruned-emaonly.safetensors', 4265146304, '6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa')),
        ('Realistic Vision V5.1 VAE (FP16)', Download(
            'casque/realisticVisionV51_v51VAE', '3e2348af7fa174112b9df2291a8baa1e34b3bb52',
            'realisticVisionV51_v51VAE.safetensors', 2132625894, '15012c538f503ce2ebfc2c8547b268c75ccdaff7a281db55399940ff1d70e21d')),
    ),
}

IP_ADAPTER_REPO = 'h94/IP-Adapter'
IP_ADAPTER_REVISION = '018e402774aeeddd60609b4ecdb7e298259dc729'
SD_REFERENCE_FILES = (
    ('clip_vision', 'clip_vision_vit_h.safetensors', Download(
        IP_ADAPTER_REPO, IP_ADAPTER_REVISION, 'models/image_encoder/model.safetensors',
        2528373448, '6ca9667da1ca9e0b0f75e46bb030f7e011f44f86cbfb8d5a36590fcd7507b030')),
    ('controlnet', 'ip-adapter-plus_sdxl_vit-h.safetensors', Download(
        IP_ADAPTER_REPO, IP_ADAPTER_REVISION, 'sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors',
        847517512, '3f5062b8400c94b7159665b21ba5c62acdcd7682262743d7f2aefedef00e6581')),
    ('controlnet', 'ip-adapter-plus_sd15.safetensors', Download(
        IP_ADAPTER_REPO, IP_ADAPTER_REVISION, 'models/ip-adapter-plus_sd15.safetensors',
        98183288, 'a1c250be40455cc61a43da1201ec3f1edaea71214865fb47f57927e06cbe4996')),
)

CATALOG = {
    sd_cpp.FLUX_KLEIN: (
        Download('leejet/FLUX.2-klein-4B-GGUF', '3b1f5a9dc3abb32238b053aeb3d823c30afdacbd',
                 'flux-2-klein-4b-Q4_0.gguf', 2460378560, 'd1023499ef3f2f82ff7c50e6778495195c1b6cc34835741778868428111f9ff4'),
        QWEN3_4B,
        Download('Comfy-Org/flux2-klein-4B', '5b3abca5c0dc1ecd4eaf3340868d09063fc1c965',
                 'split_files/vae/flux2-vae.safetensors', 336211292, '868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3'),
    ),
    sd_cpp.FLUX3_KLEIN: (
        Download('leejet/flux-3-image-klein-GGUF', '57dfa91df2284f4985a4107c399d05d12e0f9b63',
                 'flux3-image-klein-Q4_K.gguf', 3514023104, '19ddbfbed61da4bb16ebf169aaf48e9e5db43aba557be1ee537e9f00f586092e'),
        QWEN3_VL_4B,
        Download('Comfy-Org/flux2-klein-4B', '5b3abca5c0dc1ecd4eaf3340868d09063fc1c965',
                 'split_files/vae/flux2-vae.safetensors', 336211292, '868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3'),
    ),
    sd_cpp.KREA_TURBO: (
        Download('realrebelai/KREA-2_GGUFs', '9721c3ec932c43dff6dbb5793a816d9ad105277f',
                 'TURBO/Krea-2-Turbo-Q4_K_M.gguf', 7216993376,
                 '273a98be1afe317bc7228403b6434647eaf866cebe6aff1980c401b950473807'),
        QWEN3_VL_4B,
        Download('Comfy-Org/Wan_2.1_ComfyUI_repackaged', 'd6258323e18f14c60d37899da97ca555f3118259',
                 'split_files/vae/wan_2.1_vae.safetensors', 253815318,
                 '2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b'),
    ),
    sd_cpp.Z_IMAGE: (
        Download('leejet/Z-Image-Turbo-GGUF', 'c61c0e422dc8b541b7548cf33a4ef8302b0f8085',
                 'z_image_turbo-Q4_K.gguf', 3864250304, '14b375ab4f226bc5378f68f37e899ef3c2242b8541e61e2bc1aff40976086fbd'),
        QWEN3_4B,
        Download('Comfy-Org/z_image_turbo', '6fc90a3b1b653e935a0d175e260736de25b84df5',
                 'split_files/vae/ae.safetensors', 335304388, 'afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38'),
    ),
}
@dataclass(frozen=True)
class CommunityAsset:
    title: str
    backend: str
    file: Download
    description: str
    lora_name: str | None = None

    @property
    def filename(self):
        return self.lora_name or self.file.filename


COMMUNITY = (
    CommunityAsset(
        'Z-Image Turbo Realism LoRA', sd_cpp.Z_IMAGE,
        Download('suayptalha/Z-Image-Turbo-Realism-LoRA', '8dc179cb56844d4ddc6e4527c30e98347eeae971',
                 'pytorch_lora_weights.safetensors', 85094800,
                 'b38b074964f1f6564c22fee42125accd7a218a916966b5d0f0b2f63d4939c2f7'),
        'Portraits and photographic texture. The model card uses Realism in the prompt.',
        'z-image-turbo-realism-suayptalha.safetensors',
    ),
    CommunityAsset(
        'Z-Image Turbo Realism INT8', sd_cpp.Z_IMAGE,
        Download('beycanai/z-image-turbo-realism', '4decec0d7951c3b166e436df26c630e49b40d9d3',
                 'z-image-turbo-realism-int8_convrot.safetensors', 6201003608,
                 '3d7ffc9f7ccdb165b50ff42da133e0394b09633b0270abf59d1c9e02e5838d45'),
        'Full realism checkpoint. Select it under Base Model and reuse the Z-Image Turbo encoder and VAE.',
    ),
    CommunityAsset(
        'FLUX.2 Klein Green Screen Outpainting LoRA', sd_cpp.FLUX_KLEIN,
        Download('fal/flux-2-klein-4B-outpaint-lora', 'b11770ac6a3cf9325dcf81742c12b1c4e257880f',
                 'LyNiaZ53Tudg0J6sT8Xbx_pytorch_lora_weights_comfy_converted.safetensors', 76038936,
                 'b8a5142b40f2e24aa1f5cfd0710323188836f49ea70b15b5f85b1e364316bc5b'),
        'Use Image Prompt with a reference image whose canvas extension is marked in green.',
        'flux-2-klein-4b-fal-green-screen-outpaint.safetensors',
    ),
    CommunityAsset(
        'FLUX.3 Klein Sint Angle LoRA', sd_cpp.FLUX3_KLEIN,
        Download('Sapiensinteticos/Sint-Angle-FLUX-3-Klein-LoRA', '038b707423de6f3b0b09f7bd7282ee7bc76ab48c',
                 'sint-angle-flux-3-klein_klein-1-0.safetensors', 80381360,
                 'bdc40f11cc1ea8c3003454b6e3336713bbde7f7308b67fafa453a34b83578e00'),
        'Change the camera angle of a reference image. See the model card for prompts and license.',
        'sint-angle-flux-3-klein_klein-1-0.safetensors',
    ),
    CommunityAsset(
        'FLUX.3 Klein Photo Aesthetics LoRA', sd_cpp.FLUX3_KLEIN,
        Download('SimpleTuner/flux-3-klein-image-photo-aesthetics-distilled-assisted-1024', '67e2fa817b878b45a3556b76bce2b5c1b6e1b997',
                 'pytorch_lora_weights.safetensors', 67679512,
                 'cc7d35e9275a4d92887b1b68ed8b1ae1f94b55b98f448931d21e137b48c620cc'),
        'Distilled FLUX.3 Klein photography adapter. Model card settings use 16 steps.',
        'flux-3-klein-simpletuner-photo-aesthetics.safetensors',
    ),
    CommunityAsset(
        'Krea 2 Turbo 4-Step Distillation LoRA', sd_cpp.KREA_TURBO,
        Download('lvladikov/Krea2-Turbo-Distill-4step-LoRA', 'd4d6c8e9edb60587f9f6531b89995e668d5982dc',
                 'krea2_turbo_4step_rank_64_lora_comfyui.safetensors', 438141176,
                 '27a3d1644fa1a8c137b8549591e50acc4746f8e9bc736fccff80e506a8ee8ac7'),
        'Speed experiment. The author uses 4 steps, strength 1.0 and Euler / simple. '
        'Forward currently samples Krea with Euler / discrete.',
        'krea2_turbo_4step_rank_64_lora_comfyui.safetensors',
    ),
)

FOLDERS = ('diffusion_models', 'text_encoders', 'vae')
_download_lock = Lock()


def _target(folder, relative):
    root = Path(folder).resolve()
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise sd_cpp.BackendError('The download must stay inside its configured model folder.')
    return target


def file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino


def _digest_path(path):
    key = hashlib.sha256(os.fsencode(str(path))).hexdigest()
    return Path(__file__).resolve().parents[1] / 'cache' / 'model-digests' / key


def _remember_digest(path, signature, digest):
    if signature[0] < 1024 * 1024:
        return
    target = _digest_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_text(f'{signature} {digest}', encoding='ascii')
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass  # Read-only installs still use the in-memory cache.


@lru_cache(maxsize=128)
def _file_digest(path, signature):
    if signature[0] >= 1024 * 1024:
        try:
            stamp, digest = _digest_path(path).read_text(encoding='ascii').rsplit(' ', 1)
            if stamp == str(signature) and len(digest) == 64:
                return digest
        except (OSError, ValueError):
            pass
        print(f'[Models] Verifying {path.name} ...')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if file_signature(path) != signature:
        raise OSError('Model changed during verification')
    result = digest.hexdigest()
    _remember_digest(path, signature, result)
    return result


def compatible_assets(slot, backend):
    yield CATALOG[backend][slot]
    if backend == sd_cpp.Z_IMAGE and slot == 1:
        yield QWEN3_INSTRUCT
    if slot == 1 and backend in (sd_cpp.FLUX3_KLEIN, sd_cpp.KREA_TURBO):
        yield from ATOMICCHAT_ENCODERS.values()


def catalog_match(path, slot, backend, signature=None):
    """Return None for custom files, False for a damaged catalog file."""
    if signature is None:
        signature = file_signature(path)
    for asset in compatible_assets(slot, backend):
        named = path.name.casefold() == asset.filename.casefold()
        if path.suffix.lower() == Path(asset.filename).suffix.lower() and signature[0] == asset.size:
            if _file_digest(path, signature) == asset.sha256:
                return True
        if named:
            return False
    return None


def model_target(config, backend, slot):
    asset = CATALOG[backend][slot]
    relative = Path(asset.filename)
    if slot == 0:
        relative = Path(sd_cpp_split.LORA_FOLDERS[backend]) / relative
    return _target(sd_cpp_split.model_folders(config)[slot][0], relative)


def encoder_location(config, asset):
    """Match this particular quantization, including renamed copies in shared libraries."""
    target = _target(config.paths_text_encoders[0], asset.filename)
    for folder in config.paths_text_encoders:
        root = Path(folder).resolve()
        for candidate in root.rglob('*'):
            if candidate.suffix.lower() != '.gguf':
                continue
            try:
                path = candidate.resolve()
                if not path.is_relative_to(root) or path.suffix.lower() != '.gguf' or not path.is_file():
                    continue
                signature = file_signature(path)
                if signature[0] == asset.size and _file_digest(path, signature) == asset.sha256:
                    return target, path
            except (OSError, RuntimeError):
                continue
    return target, None


def checkpoint_location(config, family, asset):
    relative = Path(family) / asset.filename
    target = _target(config.paths_checkpoints[0], relative)
    candidates = [_target(root, relative) for root in config.paths_checkpoints]
    candidates.extend(_target(root, asset.filename) for root in config.paths_checkpoints)
    existing = next((path for path in candidates if path.is_file() and path.stat().st_size == asset.size), None)
    if existing is None:
        existing = next((path for path in candidates if path.exists() or path.is_symlink()), None)
    return target, existing


def reference_asset_location(config, folder, filename):
    root = getattr(config, 'path_' + folder)
    target = _target(root, filename)
    alternate = 'clip_vision_h.safetensors' if folder == 'clip_vision' else Path(filename).with_suffix('.bin')
    existing = next((path for path in (target, _target(root, alternate)) if path.is_file()), None)
    return target, existing


def model_files(config, backend, index=None):
    if index is None:
        index = sd_cpp_split.scan(config, (backend,))
    rows = index[backend]
    for slot, (asset, files) in enumerate(zip(CATALOG[backend], rows)):
        installed = next(iter(files), None)
        yield asset, installed, files[installed] if installed else model_target(config, backend, slot)


def replacement_signature(target):
    if target.is_symlink() or not target.is_file():
        raise sd_cpp.BackendError(f'Cannot replace {target}. Choose a regular file as the download destination.')
    return file_signature(target)


def _download_file(asset, target, progress, *, replace_signature=None):
    if replace_signature is not None:
        if replacement_signature(target) != replace_signature:
            raise sd_cpp.BackendError(f'{target} changed. Check the file and confirm the download again.')
    elif target.exists() or target.is_symlink():
        raise sd_cpp.BackendError(f'{target} already exists. Check the file and confirm the download again.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + '.', suffix='.part',
                                     delete=False) as output:
        partial = Path(output.name)
    try:
        size = 0
        digest = hashlib.sha256()
        with urlopen(asset.url, timeout=30) as source, partial.open('wb') as output:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > asset.size:
                    raise sd_cpp.BackendError(f'Unexpected download size for {asset.filename}.')
                digest.update(chunk)
                output.write(chunk)
                progress(size)
        if size != asset.size or digest.hexdigest() != asset.sha256:
            raise sd_cpp.BackendError(f'Download verification failed for {asset.filename}.')
        # Publish only verified bytes and preserve concurrent installs unless the
        # caller confirmed replacement of the unchanged destination file.
        identity = partial.stat()
        if replace_signature is not None:
            if replacement_signature(target) != replace_signature:
                raise sd_cpp.BackendError(f'{target} changed during download. The existing file was kept.')
            os.replace(partial, target)
        elif os.name == 'nt':
            os.rename(partial, target)
        else:
            os.link(partial, target)
            partial.unlink()
        # The stream already passed SHA-256 verification.
        try:
            signature = file_signature(target)
            if (signature[0] == asset.size and signature[1] == identity.st_mtime_ns
                    and signature[3:] == (identity.st_dev, identity.st_ino)):
                _remember_digest(target, signature, asset.sha256)
        except OSError:
            pass
    finally:
        partial.unlink(missing_ok=True)


def _download_assets(missing, progress, *, still_missing=None, replace_signature=None):
    if not _download_lock.acquire(blocking=False):
        raise sd_cpp.BackendError('A model download is already running.')
    try:
        total = sum(asset.size for asset, _ in missing)
        completed = 0
        transferred = 0
        for asset, target in missing:
            # A large checkpoint may have taken minutes. Check shared files again
            # while holding the download lock, before opening another connection.
            if still_missing is not None and not still_missing(target):
                completed += asset.size
                continue
            progress(completed / total, asset.filename)
            next_update = 0

            def update(size):
                nonlocal next_update
                if size >= next_update:
                    progress((completed + size) / total, asset.filename)
                    next_update = size + 8 * 1024 * 1024

            if replace_signature is None:
                _download_file(asset, target, update)
            else:
                _download_file(asset, target, update, replace_signature=replace_signature)
            transferred += asset.size
            completed += asset.size
        progress(1., 'Ready')
        return transferred
    finally:
        _download_lock.release()



def download_one(asset, target, progress, *, replace_signature=None):
    return _download_assets([(asset, target)], progress, replace_signature=replace_signature)


def download_model(config, backend, progress):
    missing = [(asset, target) for asset, installed, target in model_files(config, backend) if installed is None]

    def still_missing(target):
        return any(path == target and installed is None
                   for _, installed, path in model_files(config, backend))

    return _download_assets(missing, progress, still_missing=still_missing)


def vision_target(config):
    return _target(config.paths_text_encoders[0], KREA_VISION.filename)


def download_vision(config, progress):
    projector = sd_cpp_split.find_vision(config)
    if projector is not None and (projector.name != KREA_VISION.filename or projector.stat().st_size == KREA_VISION.size):
        progress(1., 'Ready')
        return
    _download_assets([(KREA_VISION, vision_target(config))], progress)



def upscaler_target(config):
    return Path(config.path_upscale_models).resolve() / FOOOCUS_UPSCALER.filename


def download_upscaler(config, progress):
    target = upscaler_target(config)
    if target.is_file() and target.stat().st_size == FOOOCUS_UPSCALER.size:
        progress(1., 'Ready')
        return
    _download_assets([(FOOOCUS_UPSCALER, target)], progress)



def community_paths(config, entry):
    roots = config.paths_loras if entry.lora_name else sd_cpp_split.model_folders(config)[0]
    relative = Path(sd_cpp_split.LORA_FOLDERS[entry.backend]) / entry.filename
    paths = [_target(root, relative) for root in roots]
    if not entry.lora_name:
        paths.extend(_target(root, entry.filename) for root in roots)
    return paths


def community_file(config, entry):
    paths = community_paths(config, entry)
    for path in paths:
        if path.exists() or path.is_symlink():
            if path.is_file() and path.stat().st_size == entry.file.size:
                return path, True
    return paths[0], False


def download_community(config, entry, progress):
    target, installed = community_file(config, entry)
    _download_assets([] if installed else [(entry.file, target)], progress)
