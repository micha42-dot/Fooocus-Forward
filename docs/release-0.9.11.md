# Fooocus Forward 0.9.11 Experimental

This maintenance release improves Windows startup, preview handling and performance reports. **CPP 1265 remains the default.** CPP 1307 is available as a separate test installation.

## What's changed

- **Runtime selection.** The portable CUDA and Vulkan launchers now recognize installations with only CPP 1307. With both complete versions installed, a normal launch prefers 1265. An explicit version selection never silently switches builds.
- **CUDA libraries.** The launcher can reuse CUDA 12 libraries from another installed runtime when they are missing from the selected folder and PyTorch. The two versions keep separate engine files.
- **Inpainting diagnostics.** The device check reports the optional Fooocus Inpaint executable separately. Performance reports identify jobs that use this companion, including when it comes from another runtime folder.
- **Vulkan and CPU.** CUDA-specific settings for INT8 linear layers, weight quantization and separate CFG branches no longer affect these backends.
- **Classic previews.** Missing optional preview files no longer stop sampling in the built-in Fooocus engine.

## Update an existing portable installation

Close Forward. Extract **Fooocus-Forward-Komplett-Sync.zip** beside your existing `Start-CPP.bat` and allow replacement. Restart and refresh your browser. Keep your existing Python, model folders, outputs and CPP runtimes.

## Install on Windows for the first time

1. Extract the **Windows CUDA12 x64** ZIP. It contains the shared application. For Vulkan, merge the **Windows Vulkan Optional** ZIP from this release into the same directory.
2. Reuse your compatible `python_embeded` folder beside the launchers or one directory above. For a fresh install, [download Python from Fooocus Advanced](https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z).
3. Put your model directory's absolute path in `Modellordner.txt` beside the launchers or use **Model Downloads** in the Advanced tab. Start `Start-CPP.bat` for NVIDIA CUDA or `Start-Vulkan.bat` for Vulkan.

## Check or switch the runtime

Run `.\Start-CPP.bat --check` in PowerShell. To try 1307, install it once with `.\Start-CPP.bat --install-cpp-1307` if it is missing. Run `.\Start-CPP.bat --cpp-1307 --check`, then `.\Start-CPP.bat --cpp-1307`. To switch back, run `.\Start-CPP.bat --cpp-1265`. For Vulkan, substitute `Start-Vulkan.bat`.

This release makes no new CUDA performance or image quality claims. Real GPU results depend on the selected model and hardware. For Z-Image Turbo, the Lite ControlNet can apply guidance incorrectly on both included and optional builds. See [upstream fix #2752](https://github.com/leejet/stable-diffusion.cpp/pull/2752).

[Setup and model locations](https://github.com/micha42-dot/Fooocus-Forward/blob/v0.9.11-experimental/readme.md) · [Workflow guide](https://github.com/micha42-dot/Fooocus-Forward/blob/v0.9.11-experimental/docs/local-backends.md) · `SHA256SUMS.txt` covers the other seven release files.
