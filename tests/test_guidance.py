import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from tests.test_worker_queue import load_function

from ldm_patched.k_diffusion import sampling
from modules.guidance import (
    PAG_APPLIED_LAYER,
    adaptive_projected_guidance,
    cfgpp_scale,
    make_pag_model_options,
    pag_identity_attention,
    perturbed_attention_guidance,
    supports_cfgpp_sampler,
)


class TestGuidance(unittest.TestCase):
    def test_zero_sharpness_skips_filter_and_preserves_adaptive_cfg(self):
        x, pos, neg = torch.randn(3, 1, 4, 8, 8)
        settings = SimpleNamespace(guidance_mode='Standard', sharpness=0., adaptive_cfg=7.,
                                   global_diffusion_progress=torch.tensor(.5), eps_record=None)
        scope = dict(os=os, math=math, patch_settings={os.getpid(): settings},
                     GUIDANCE_PAG='PAG', GUIDANCE_CFGPP='CFG++', GUIDANCE_APG='APG',
                     calc_cond_uncond_batch=Mock(return_value=(pos, neg)), anisotropic=Mock())
        cfg = load_function('modules/patch.py', 'compute_cfg', **scope)
        sample = load_function('modules/patch.py', 'patched_sampling_function', compute_cfg=cfg, **scope)
        for scale in (5., 9.):
            expected = x - cfg(x - neg, x - pos, scale, .5)
            self.assertTrue(torch.equal(sample(None, x, None, None, None, scale), expected))
        blur = scope['anisotropic'].adaptive_anisotropic_filter
        blur.assert_not_called()
        settings.sharpness = 2.
        blur.return_value = torch.zeros_like(x)
        result = sample(None, x, None, None, None, 5.)
        blur.assert_called_once()
        self.assertTrue(torch.equal(result, x - cfg(x - neg, (x - pos) * .999, 5., .5)))

    def test_apg_removes_parallel_component(self):
        uncond = torch.tensor([[0.0, 1.0]])
        cond = torch.tensor([[1.0, 1.0]])
        result, running = adaptive_projected_guidance(
            uncond, cond, cfg_scale=2.0, norm_threshold=100.0, eta=0.0, momentum=0.0)

        self.assertTrue(torch.allclose(result, torch.tensor([[1.0, 0.0]]), atol=1e-5))
        self.assertTrue(torch.equal(running, cond - uncond))

    def test_cfgpp_uses_small_lambda_range(self):
        self.assertAlmostEqual(cfgpp_scale(7.0), 0.56)
        self.assertEqual(cfgpp_scale(30.0), 1.0)
        self.assertTrue(supports_cfgpp_sampler('dpmpp_2m_sde_gpu'))
        self.assertFalse(supports_cfgpp_sampler('heun'))

    def test_pag_adds_conditional_perturbation_direction(self):
        base = torch.tensor([4.0])
        cond = torch.tensor([3.0])
        perturbed = torch.tensor([5.0])

        result = perturbed_attention_guidance(base, cond, perturbed, scale=2.5)

        self.assertTrue(torch.equal(result, torch.tensor([-1.0])))

    def test_pag_model_options_do_not_mutate_original_options(self):
        existing = lambda q, k, v, options: q
        original = {
            'transformer_options': {
                'patches_replace': {
                    'attn2': {('input', 1, 0): existing},
                },
            },
        }

        pag_options = make_pag_model_options(original)

        self.assertNotIn('attn1', original['transformer_options']['patches_replace'])
        replacements = pag_options['transformer_options']['patches_replace']
        self.assertIs(replacements['attn2'][('input', 1, 0)], existing)
        self.assertIs(replacements['attn1'][PAG_APPLIED_LAYER], pag_identity_attention)

    def test_pag_identity_attention_returns_projected_values(self):
        q = torch.tensor([[[1.0, 2.0]]])
        k = torch.tensor([[[3.0, 4.0]]])
        v = torch.tensor([[[5.0, 6.0]]])

        self.assertIs(pag_identity_attention(q, k, v), v)

    def test_euler_cfgpp_renoises_with_unconditional_prediction(self):
        original = sampling.cfgpp_get_uncond_denoised
        sampling.cfgpp_get_uncond_denoised = lambda: torch.tensor([2.0])
        try:
            result = sampling.sample_euler(
                lambda x, sigma, **kwargs: torch.tensor([4.0]),
                torch.tensor([10.0]),
                torch.tensor([2.0, 1.0]),
                disable=True,
            )
        finally:
            sampling.cfgpp_get_uncond_denoised = original

        self.assertTrue(torch.equal(result, torch.tensor([8.0])))

    def test_dpmpp_2m_cfgpp_matches_first_order_update(self):
        original = sampling.cfgpp_get_uncond_denoised
        sampling.cfgpp_get_uncond_denoised = lambda: torch.tensor([2.0])
        try:
            result = sampling.sample_dpmpp_2m(
                lambda x, sigma, **kwargs: torch.tensor([4.0]),
                torch.tensor([10.0]),
                torch.tensor([2.0, 1.0]),
                disable=True,
            )
        finally:
            sampling.cfgpp_get_uncond_denoised = original

        self.assertTrue(torch.equal(result, torch.tensor([8.0])))


if __name__ == '__main__':
    unittest.main()
