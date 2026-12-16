# Fooocus Forward backlog

## INT4 ConvRot for local image generation

- [ ] Benchmark packed INT4 ConvRot (W4A4) against the current GGUF Q4 diffusion weights. Start with FLUX.2 Klein 4B and Z-Image Turbo. Include Krea 2 Turbo if matching weights are available.
- [ ] Confirm compatible checkpoint names, tensor layouts, model discovery and actual kernel selection on CUDA and optional Vulkan. Check the helper and sd-cli separately.
- [ ] Keep the model revision, encoder, VAE, prompt, seed, resolution, steps, sampler, CFG and offload settings identical. Measure cold load time, warm seconds per image, sampling time, peak VRAM and RAM. Repeat warm runs with and without LoRAs.
- [ ] Compare fine detail, skin texture, prompt adherence and editing quality. Include an 8 GB RTX 4060 and another GPU if available.
- [ ] Verify redistribution terms, pinned links, sizes and SHA-256 before adding any download option. Keep GGUF available. Change defaults only if the measurements justify it.

GGUF is a container. Compare specific quantizations and execution paths. Packed INT4 support alone does not establish a speed advantage.

[stable-diffusion.cpp 999f489: packed INT4 ConvRot](https://github.com/leejet/stable-diffusion.cpp/blob/999f489/docs/guides/int8_convrot.md#packed-int4-convrot)
