# Fooocus Forward 0.9.10 Experimental

This update fixes settings that could change during image editing or metadata import, improves model discovery in large libraries and adds an optional second CPP runtime. **CPP 1265 remains the default.**

## What's changed

- **Editing** keeps Enhance settings separate from the main inpaint and outpaint controls. Hiding advanced Image Prompt options preserves your weights and stop values. Opening Describe or Metadata no longer turns a text request into an image edit.
- **Recipes** restore SD 1.5 resolutions correctly. Picking a new size clears imported width and height overrides. An 8- or 10-step A1111 recipe no longer activates a special Fooocus profile based on the step count alone.
- **Model Downloads** recognizes more existing files in nested folders, including renamed copies verified by size and SHA-256. The portable launcher prioritizes your shared model folder and respects a separate LoRA folder. It backs up damaged portable settings before restoring defaults.
- **Large libraries and history** benefit from a cache that scales with the checkpoint list and smaller linked history pages. The newest images are still in `Fooocus/outputs/<date>/log.html`. Follow **Older** for earlier entries.
- **Generation** checks required restoration files earlier, rejects incompatible one-step schedules and can reuse the CPP context for more variation jobs. External providers require an explicit selection.
- **Startup** includes compatibility fixes for Gradio and Starlette, clearer dependency errors and stricter checks for mismatched CPP binaries.

## Update an existing Windows installation

1. Close Forward and extract **Fooocus-Forward-Komplett-Sync.zip** beside your existing `Start-CPP.bat`. Allow file replacement. Your models, outputs and Python environment stay in place.
2. Keep `cuda-1265` or `vulkan-1265` if already installed. For CUDA on an older runtime, run `.\Start-CPP.bat --install-cpp-1265` once in PowerShell. For Vulkan, merge the contents of the optional Vulkan package's version folder into your launcher folder.
3. Restart Forward and refresh your browser.

## New Windows installation

1. Extract the **Windows CUDA12 x64** ZIP. It contains the application shared by both backends. Vulkan users also need the **Windows Vulkan Optional** ZIP. Extract both into the same parent folder and merge the identically named folders.
2. Reuse a compatible `python_embeded` folder beside the launchers or one level above. For a fresh install, [download python_embeded.7z](https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z) and extract it beside `Start-CPP.bat`. Python and model weights are separate downloads.
3. Put your existing model directory's absolute path in `Modellordner.txt` beside the launchers or use **Advanced → Model Downloads**. Start `Start-CPP.bat` for CUDA or `Start-Vulkan.bat` for Vulkan.

## Optional CPP 1307 test

Install [CPP 1307](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1307-0a45f1e) alongside 1265. For CUDA, open PowerShell in your launcher folder and run the following commands in order.

```powershell
.\Start-CPP.bat --install-cpp-1307
.\Start-CPP.bat --cpp-1307 --check
.\Start-CPP.bat --cpp-1307
```

For Vulkan, use `Start-Vulkan.bat` with the same options. Starting normally returns to the default runtime. You can also try `--auto-fit` for automatic weight placement with FLUX, Z-Image and Krea. GPU memory use and performance depend on the hardware and model. The Vulkan device and library checks passed for both builds. CUDA performance and image quality still need confirmation on compatible hardware.

See the [workflow guide](https://github.com/micha42-dot/Fooocus-Forward/blob/v0.9.10-experimental/docs/local-backends.md) for supported combinations and testing instructions. `SHA256SUMS.txt` covers all seven attached files.
