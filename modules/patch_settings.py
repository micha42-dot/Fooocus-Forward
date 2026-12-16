"""Per-job guidance state shared by metadata and the embedded sampler."""
from modules.guidance import GUIDANCE_STANDARD, normalize_guidance_mode


class PatchSettings:
    def __init__(self,
                 sharpness=2.0,
                 adm_scaler_end=0.3,
                 positive_adm_scale=1.5,
                 negative_adm_scale=0.8,
                 controlnet_softness=0.25,
                 adaptive_cfg=7.0,
                 guidance_mode=GUIDANCE_STANDARD,
                 pag_scale=3.0):
        self.sharpness = sharpness
        self.adm_scaler_end = adm_scaler_end
        self.positive_adm_scale = positive_adm_scale
        self.negative_adm_scale = negative_adm_scale
        self.controlnet_softness = controlnet_softness
        self.adaptive_cfg = adaptive_cfg
        self.guidance_mode = normalize_guidance_mode(guidance_mode)
        self.pag_scale = max(0.0, float(pag_scale))
        self.global_diffusion_progress = 0
        self.eps_record = None
        self.apg_running_average = None
        self.cfgpp_uncond_denoised = None


patch_settings = {}
