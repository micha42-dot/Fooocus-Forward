# Fooocus Forward 0.9.7 Experimental

- **Models > Model Settings** starts collapsed. Open it for the text encoder, VAE, backend and refiner options. Base Model and LoRAs stay accessible separately.
- Model Downloads checks for compatible local files before downloading. FLUX.2 Klein 4B and Z-Image Turbo can share Qwen3 4B. Instruct-2507 remains specific to Z-Image. FLUX.3 and Krea need Qwen3-VL.
- Manual sampling steps now range from 1 to 60. Automatic settings still follow the model or performance preset.
- Improved CPP error reporting and model folder setup.

## Update from 0.9.6

Close Fooocus Forward. Extract `Fooocus-Forward-Komplett-Sync.zip` into the folder containing `Start-CPP.bat`, allowing file replacement. Restart and refresh the browser. The update excludes model weights and Python.

## Install on Windows

1. Download the Windows CUDA 12 x64 ZIP and extract it to a new folder. Keep the two CPP launchers, the CUDA runtime and the Fooocus folder together.
2. **Python is required even with stable-diffusion.cpp.** Reuse a compatible `python_embeded` folder next to the launchers or one level above them. For a fresh install, [download python_embeded.7z from Fooocus Advanced](https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z) (1.57 GB) and extract it next to `Start-CPP.bat`. To reuse an existing model library, set its absolute path in `Modellordner.txt`.
3. Double-click `Start-CPP.bat`. Select a checkpoint under **Models → Base Model**. Install missing model files in **Advanced → Model Downloads**. Direct links and paths are in the included installation guide.
4. For Vulkan, extract the optional Vulkan ZIP into the same folder and run `Start-Vulkan.bat`. The add-on includes the Vulkan Fooocus inpaint companion.

The Windows archives reuse an existing Python installation. Model weights and your local settings are separate. Results are saved in `Fooocus/outputs`.

## Validation

Automated regression tests and archive checks cover this release. GPU generation on CUDA and Vulkan still needs hardware testing.
