# Fooocus Forward 0.9.6 Experimental

Fooocus Forward now supports local FLUX.2 Klein 4B, FLUX.3 Image Klein, Z-Image Turbo and Krea 2 Turbo alongside SDXL and SD 1.5. The Windows build uses stable-diffusion.cpp 999f489.

## Install on Windows

1. Download the Windows CUDA 12 x64 ZIP and extract it to a new folder. Keep the two CPP launchers, the CUDA runtime and the Fooocus folder together.
2. **Python is required even with stable-diffusion.cpp.** Reuse a compatible `python_embeded` folder next to the launchers or one level above them. For a fresh install, [download python_embeded.7z from Fooocus Advanced](https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z) (1.57 GB) and extract it next to `Start-CPP.bat`. To reuse an existing model library, set its absolute path in `Modellordner.txt`.
3. Double-click `Start-CPP.bat`. Select a checkpoint under **Models → Base Model**. Install missing model files in **Advanced → Model Downloads**. Direct links and paths are in the included installation guide.
4. For Vulkan, extract the optional Vulkan ZIP into the same folder and run `Start-Vulkan.bat`. The add-on includes the Vulkan Fooocus inpaint companion.

The Windows archives reuse an existing Python installation. Model weights and your local settings are separate. Results are saved in `Fooocus/outputs`.

## Highlights

- Base Model groups checkpoints by family. FLUX, Z-Image and Krea select their CPP recipes automatically and use dedicated LoRA slots.
- Model Downloads installs supported models, their shared components and optional community checkpoints or LoRAs. The optional Fooocus Advanced 0.9.4 engine can be installed from the Advanced tab.
- Sampling Steps offers model or performance defaults and a manual override.
- CPP supports inpainting, outpainting, variation, upscaling and Enhance across the supported local families. The selected base model handles image edits. The existing SDXL refiner combinations apply to text-to-image jobs.
- FLUX.2 Klein, FLUX.3 Image Klein and Krea 2 Turbo have reference-image workflows. Krea reference jobs require a compatible Edit LoRA and, with the separate GGUF encoder, a vision projector.
- The appearance, resolution controls and image viewer have received usability updates.

The release was checked with local regression tests and verified archives. Generation with the new weights and the Vulkan companion still needs hardware validation.
