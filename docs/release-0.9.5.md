# Fooocus Forward 0.9.5 Experimental

This Windows build adds local FLUX.2 Klein 4B generation and reference-image editing to the
CPP backend. It also includes Z-Image Turbo text generation, SDXL and SD 1.5 support, and
switching between CPP and the Fooocus engines.

## Getting started

1. Extract the Windows CUDA 12 x64 archive into a separate directory.
2. Reuse an existing compatible Fooocus Python environment. Put `python_embeded` next to
   `Start-CPP.bat` or one level above it. A CUDA 12 compatible NVIDIA setup is required.
3. Put your absolute shared model root in `Modellordner.txt` next to the starter.
   See `Fooocus/docs/local-backends.md` for model filenames and download links.
4. Run `Start-CPP.bat --check` to check CUDA, then open `Start-CPP.bat`. Choose your backend
   under Advanced → Models. The Legacy starter disables the experimental SDXL speed options.

The Windows package includes stable-diffusion.cpp build 999f489, its GPU plugin and license
files. It reuses CUDA libraries from the host PyTorch installation. Python, model weights
and user settings are separate. The optional Fooocus Advanced 0.9.4 backend can fetch
verified source on first use. Neither Klein nor Z-Image requires this step.

## Model support

- FLUX.2 Klein 4B uses four Euler steps, CFG 1 and the flux2 scheduler. Use the distilled
  model with Qwen3 4B and the FLUX.2 VAE. One to four references can be supplied under
  Input Image → Image Prompt. Reference edits use the CLI and reload weights per image.
- Z-Image Turbo uses eight Euler steps, CFG 1 and the discrete scheduler.
- Both models support local GGUF and compatible split Safetensors files. They use positive
  prompts, support previews and save results in `Fooocus/outputs`. LoRAs, inpainting and
  refiners are unavailable for these two model families.
- Existing SDXL and SD 1.5 settings are preserved when switching back. SDXL keeps the
  SageAttention and Spectrum Light default in the main launcher.

## Test status

CPU tests cover selection, validation, parameter mapping, reference handling, session reuse
and packaging. Real GPU generation with the new weights still needs hardware validation.
