# Fooocus Forward 0.9.9 Experimental

Generate, refine and upscale in one run. In **Advanced → Models → After generation**, choose a second pass or leave it disabled to keep your usual workflow.

## What's new

- **Native High-Res** enlarges the latent by 1.5× or 2× and uses the same model, prompt and LoRAs. No extra weights are required. Start with 1.5×, strength 0.25 and the default 8 additional steps. Higher resolutions need more VRAM.
- **Second model** lets you generate with FLUX.2 Klein, for example, and refine with Krea 2 Turbo or a full SDXL checkpoint. You can also use SD 1.5, FLUX.3 Image Klein or Z-Image Turbo. Choose same-size refinement or an upscale. Only the final image is saved unless you enable intermediate saves.
- **Image editing and restoration** add Control Map, FLUX.2 Green Screen, Krea Identity Edit and SeedVR2 Restore 2×. These optional workflows need matching files from Model Downloads.
- **Fewer reloads** for compatible variations, references and masked edits. Eligible same-size refinement batches now generate the base images together before switching models. The first finished image may appear later in a batch.
- **LoRAs and models** get faster catalog lookups, consistent model-family checks for inline tags and menu selections, and clearer errors. Portable converters are included for supported .ckpt checkpoints and fal.ai LoRAs.
- **Startup** fixes an Image Prompt event binding that could prevent the interface from opening. The Windows packages use [stable-diffusion.cpp 1265](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1265-7138cbe).

See the [workflow guide](https://github.com/micha42-dot/Fooocus-Forward/blob/v0.9.9-experimental/docs/local-backends.md) for supported combinations and model requirements.

## Update an existing Windows installation

1. Close Forward. Extract `Fooocus-Forward-Komplett-Sync.zip` beside your existing `Start-CPP.bat` and allow file replacement. This small ZIP updates the application and launchers only.
2. If you already have `cuda-1265` or `vulkan-1265` for your backend, skip the runtime download. Otherwise open PowerShell in the launcher folder and run `.\Start-CPP.bat --install-cpp-1265` once for CUDA. For Vulkan, merge the contents of the optional Vulkan ZIP's version folder into your launcher folder to include the Fooocus inpaint companion.
3. Restart Forward and refresh your browser. The launcher prefers the new runtime and leaves the older runtime folder in place.

## New Windows installation

1. Extract the **Windows CUDA12 x64** ZIP. It contains the application shared by both backends.
2. Reuse a compatible `python_embeded` folder next to the launchers or one level above. For a fresh install, [download python_embeded.7z](https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z) and extract it beside `Start-CPP.bat`. Python and model weights are separate downloads.
3. To reuse a model library, put its absolute path in `Modellordner.txt` next to the launchers. Alternatively, use **Advanced → Model Downloads** in the app.
4. **CUDA** users can run `Start-CPP.bat`. Use `Start-CPP-Legacy.bat` to disable the experimental SDXL speed options. **Vulkan** users should extract the optional Vulkan ZIP into the same parent directory, merge the two identically named folders and run `Start-Vulkan.bat`.

Images are saved in `Fooocus/outputs`. The release includes SHA-256 checksums. End-to-end CUDA performance and image quality still need confirmation on compatible GPU hardware.
