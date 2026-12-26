"""Catalog and explicit downloads for local CPP models."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from stat import S_ISREG
import tempfile
from threading import Lock
from urllib.request import urlopen

from modules import model_signature, sd_cpp, sd_cpp_split
from modules.model_signature import cached_digest, file_signature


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
# Same-format names used by existing Fooocus installations. They must satisfy
# the primary asset's integrity check just like the primary filename.
REFERENCE_ALIASES = {'clip_vision_h.safetensors': 'clip_vision_vit_h.safetensors'}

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


FLUX_GREEN_LORA = 'flux-2-klein-4b-fal-green-screen-outpaint.safetensors'
KREA_IDENTITY_LORA = 'krea2_identity_edit_v1_1.safetensors'
CONTROL_FILES = {
    'sdxl-canny': ('xinsir-canny-sdxl.safetensors', Download(
        'xinsir/controlnet-canny-sdxl-1.0', '1271357eda52d54b857c650cacb5b51144643ccb',
        'diffusion_pytorch_model.safetensors', 2502139104,
        'bf47cd757ceaf2572c53321329ef819ea38c09a6e3783588387913cd94dff47c')),
    'sdxl-pose': ('OpenPoseXL2.safetensors', Download(
        'thibaud/controlnet-openpose-sdxl-1.0', '1db673ed3dad75181fcf2e24f827597fe34e97b7',
        'OpenPoseXL2.safetensors', 5004167829,
        '5a4b928cb1e93748217900cb66d4135bf70d932d2924232f925910fad9e43a92')),
    'sd1-canny': ('control_v11p_sd15_canny_fp16.safetensors', Download(
        'comfyanonymous/ControlNet-v1-1_fp16_safetensors', 'ab830a51c5c573a5b85bfdbaa3ae0ab7e1baf5f7',
        'control_v11p_sd15_canny_fp16.safetensors', 722601100,
        '8932b66e15aae835b3490dbf989f56c253104cee08a88bf21283762f557c9f10')),
    'sd1-pose': ('control_v11p_sd15_openpose_fp16.safetensors', Download(
        'comfyanonymous/ControlNet-v1-1_fp16_safetensors', 'ab830a51c5c573a5b85bfdbaa3ae0ab7e1baf5f7',
        'control_v11p_sd15_openpose_fp16.safetensors', 722601100,
        '4003c1da17b0e4ba444e02140e1c0d83bb24b79e4dcfd613c3a554d38f0f89c7')),
    'z-image': ('Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors', Download(
        'alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1', '5155fc56d17821007d6f62ac192c09e0f0e72016',
        'Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors', 2016627488,
        '3ea098db9bd145be525c7e2366920b6d76c5ffd46b3d7aa8169bbc943fdaee35')),
}
SEEDVR_FILES = (
    Download('Comfy-Org/SeedVR2', 'a31b4bb015e3c4c5e0f518cfbe071c808e3929ce',
             'diffusion_models/seedvr2_3b_int8_convrot.safetensors', 3458259704,
             'c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157'),
    Download('Comfy-Org/SeedVR2', 'a31b4bb015e3c4c5e0f518cfbe071c808e3929ce',
             'vae/seedvr2_ema_vae_fp16.safetensors', 501324814,
             '20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1'),
)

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
        FLUX_GREEN_LORA,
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
        'Krea 2 Turbo Style Reference', sd_cpp.KREA_TURBO,
        Download('ostris/krea2_turbo_style_reference', '269e1e4266b89bbabdc64a4f8cebfa0b7254078a',
                 'krea2_style_reference.safetensors', 457111760,
                 'f50df5a9e62e4be8aa926a63dd5bb1a64770c4004f763c1208007ae13daa82b8'),
        'Use Image Prompt with one or two style images. CPP 1265 includes the corrected vision conditioning.',
        'krea2_style_reference.safetensors',
    ),
    CommunityAsset(
        'Krea 2 Turbo Identity Edit v1.1', sd_cpp.KREA_TURBO,
        Download('conradlocke/krea2-identity-edit', 'f33b26291c640e8ec50b0da420bfee3c9a660daa',
                 KREA_IDENTITY_LORA, 1828256432,
                 '89fe1ebdc6e9d0399d161103f7696adfd71ce613696aeac5962aa7f20e163ff6'),
        'Select this LoRA and use Image Prompt with the subject last and an optional scene first. Requires CPP 1265 or 1307.',
        KREA_IDENTITY_LORA,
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


def _remember_digest(path, signature, digest):
    if signature[0] < 1024 * 1024:
        return
    target = model_signature.digest_path(path)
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


def _digest(path, signature):
    # Consecutive tiny fixture/config writes can share a filesystem clock tick.
    if signature[0] < 1024 * 1024:
        with path.open('rb') as stream:
            block = stream.read(signature[0] + 1)
        if len(block) != signature[0]:
            raise OSError('Model changed during verification')
        return hashlib.sha256(block).hexdigest()
    return _file_digest(path, signature)


@lru_cache(maxsize=128)
def _file_digest(path, signature):
    cached = cached_digest(path, signature)
    if cached:
        return cached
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


def verified(path, asset):
    """Reuse a catalog asset only after matching size and cached SHA-256."""
    try:
        stat = path.stat()
        if stat.st_size != asset.size or not S_ISREG(stat.st_mode):
            return False
        return _digest(path, file_signature(path, stat)) == asset.sha256
    except OSError:
        return False


def installed_asset(target, asset):
    if verified(target, asset):
        return target
    for folder in os.environ.get('FOOOCUS_CPP_LEGACY_ASSETS', '').split(os.pathsep):
        if not folder:
            continue
        path = Path(folder) / target.name
        if not path.is_symlink() and verified(path, asset):
            return path
    return None


def installed_alternative(path, asset):
    """Verify same-format aliases; retain explicit legacy-format support.

    A renamed .safetensors file is still the catalog asset and must match its
    size and SHA-256. Older .bin adapters use a different serialization and
    therefore cannot be checked against the .safetensors catalog digest.
    """
    path = Path(path)
    if path.suffix.lower() == Path(asset.filename).suffix.lower():
        return installed_asset(path, asset)
    try:
        stat = path.stat()
        return path if S_ISREG(stat.st_mode) and stat.st_size else None
    except OSError:
        return None


def compatible_assets(slot, backend):
    yield CATALOG[backend][slot]
    if slot == 0:
        yield from (entry.file for entry in COMMUNITY if not entry.lora_name and entry.backend == backend)
    if backend == sd_cpp.Z_IMAGE and slot == 1:
        yield QWEN3_INSTRUCT
    if slot == 1 and backend in (sd_cpp.FLUX3_KLEIN, sd_cpp.KREA_TURBO):
        yield from ATOMICCHAT_ENCODERS.values()


class CatalogIndex:
    """Group shared weights once per refresh. Hash only plausible matches."""
    def __init__(self, slot, backends):
        self.by_size = {}
        self.names = {}
        for backend in backends:
            for asset in compatible_assets(slot, backend):
                key = (asset.size, Path(asset.filename).suffix.lower())
                self.by_size.setdefault(key, []).append((backend, asset.sha256))
                self.names.setdefault(asset.filename.casefold(), set()).add(backend)

    def matches(self, path, stat):
        # A known name with the wrong content must never fall back to a
        # permissive header check. Renamed files can match by digest alone.
        result = dict.fromkeys(self.names.get(path.name.casefold(), ()), False)
        candidates = self.by_size.get((stat.st_size, path.suffix.lower()))
        if candidates:
            digest = _digest(path, file_signature(path, stat))
            for backend, expected in candidates:
                if digest == expected:
                    result[backend] = True
        return result


def model_target(config, backend, slot):
    asset = CATALOG[backend][slot]
    relative = Path(asset.filename)
    if slot == 0:
        relative = Path(sd_cpp_split.LORA_FOLDERS[backend]) / relative
    return _target(sd_cpp_split.model_folders(config)[slot][0], relative)


def _catalog_location(folders, asset, relative):
    """Prefer standard paths, then look for verified renamed or nested copies."""
    target = _target(folders[0], relative)
    roots = dict.fromkeys(Path(folder).resolve() for folder in folders)
    for name in dict.fromkeys((Path(relative), Path(asset.filename))):
        for root in roots:
            path = _target(root, name)
            if verified(path, asset):
                return target, path
    suffix = Path(asset.filename).suffix.lower()
    for root in roots:
        for entry in sd_cpp_split.weight_entries(root, suffix):
            try:
                if entry.stat().st_size != asset.size:
                    continue
                path = Path(entry.path).resolve()
                if path.is_relative_to(root) and path.suffix.lower() == suffix and verified(path, asset):
                    return target, path
            except (OSError, RuntimeError):
                continue
    return target, None


def encoder_location(config, asset):
    return _catalog_location(config.paths_text_encoders, asset, asset.filename)


def checkpoint_location(config, family, asset):
    return _catalog_location(config.paths_checkpoints, asset, Path(family) / asset.filename)


def reference_asset_location(config, folder, filename):
    root = getattr(config, 'path_' + folder)
    target = _target(root, filename)
    alternate = 'clip_vision_h.safetensors' if folder == 'clip_vision' else Path(filename).with_suffix('.bin')
    asset = next(asset for kind, name, asset in SD_REFERENCE_FILES if (kind, name) == (folder, filename))
    existing = installed_asset(target, asset)
    if existing is None:
        existing = installed_alternative(_target(root, alternate), asset)
    return target, existing


def control_location(config, key):
    filename, asset = CONTROL_FILES[key]
    target = _target(config.path_controlnet, filename)
    return target, installed_asset(target, asset)


def seedvr_location(config, slot):
    folders = sd_cpp_split.model_folders(config)
    roots = folders[0 if slot == 0 else 2]
    asset = SEEDVR_FILES[slot]
    return _catalog_location(roots, asset, Path('SeedVR2') / asset.filename)


def model_file(config, backend, slot, index=None):
    """Check one component without walking unrelated weight directories."""
    if index is None:
        index = sd_cpp_split.scan(config, (backend,), slots=(slot,))
    files = index[backend][slot]
    installed = next(iter(files), None)
    path = files[installed] if installed else model_target(config, backend, slot)
    return CATALOG[backend][slot], installed, path


def model_files(config, backend, index=None):
    if index is None:
        index = sd_cpp_split.scan(config, (backend,))
    for slot in range(len(CATALOG[backend])):
        yield model_file(config, backend, slot, index)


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
    missing = []
    slots = {}
    for slot, (asset, installed, target) in enumerate(model_files(config, backend)):
        if installed is None:
            missing.append((asset, target))
            slots[target] = slot

    def still_missing(target):
        _, installed, current = model_file(config, backend, slots[target])
        return installed is None and current == target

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
    return _target(config.path_upscale_models, FOOOCUS_UPSCALER.filename)


def installed_upscaler(folder):
    target = _target(folder, FOOOCUS_UPSCALER.filename)
    return installed_asset(target, FOOOCUS_UPSCALER)


def download_upscaler(config, progress):
    target = upscaler_target(config)
    if installed_asset(target, FOOOCUS_UPSCALER) is not None:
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
        if verified(path, entry.file):
            return path, True
    return paths[0], False


def download_community(config, entry, progress):
    target, installed = community_file(config, entry)
    _download_assets([] if installed else [(entry.file, target)], progress)
