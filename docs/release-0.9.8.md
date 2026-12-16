# Fooocus Forward 0.9.8 Experimental

- Model Downloads now includes SDXL 1.0, RealVisXL V5.0 FP16, Realism Engine SDXL v3.0 VAE, Stable Diffusion 1.5 and Realistic Vision V5.1 VAE (FP16).
- Individual file downloads check for an existing copy and ask before downloading again. A replacement is published only after the new file passes size and SHA-256 verification.
- Masked FLUX.2, FLUX.3 and Z-Image edits use an original-image reference. Krea 2 Turbo uses one with an editing LoRA and the required vision components. SDXL and SD 1.5 can use the optional CLIP Vision and IP-Adapter Plus downloads for this workflow.
- CPP reports more detail when model loading or generation fails. Model scans can reuse compatible files from shared model libraries.

## Update an existing Windows installation

Close Fooocus Forward. Extract `Fooocus-Forward-Komplett-Sync.zip` beside `Start-CPP.bat` and allow file replacement. Restart Fooocus Forward and refresh the browser.

## Install on Windows

1. Extract the Windows CUDA 12 x64 ZIP into a new folder. Keep the two CPP launchers, the CUDA runtime and the Fooocus folder together.
2. Reuse a compatible `python_embeded` folder next to the launchers or one level above. For a fresh install, [download python_embeded.7z from Fooocus Advanced](https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z) and extract it next to `Start-CPP.bat`. To reuse a model library, put its absolute path in `Modellordner.txt`.
3. Run `Start-CPP.bat`. Use **Advanced → Model Downloads** to install weights and **Models → Base Model** to select a checkpoint.
4. For Vulkan, merge the optional Vulkan ZIP into the same release folder and run `Start-Vulkan.bat`. The add-on includes the Vulkan Fooocus inpaint companion.

Python and model weights are separate downloads. Results are saved in `Fooocus/outputs`.

## Validation

Automated tests cover model setup, download verification and the CPP request paths. The Windows ZIPs were checked against the release source. The visual quality of the new edit references still needs testing on CUDA and Vulkan hardware.
