# Local SDXL, SD 1.5, FLUX Klein, Z-Image Turbo and Krea 2 Turbo backends

`Start-CPP.bat` starts the Windows CUDA build. Select Fooocus for the embedded classic engine.
Starting without `--sd-cpp`
keeps the existing model preload and hides the selector. The runtime ZIPs reuse the existing Python
installation and model folders. With `--sd-cpp`, Forward initializes the embedded diffusion
pipeline and applies its sampler patches on the first **Fooocus** or **Compare SDXL** job.
PyTorch is still required for GPU memory management and auxiliary operations.

## Applying a local sync

Close Forward and extract the complete sync ZIP beside `Start-CPP.bat`. The
launcher prints the sync ID from `BUILD-INFO.json` and checks key application
files for mixed versions. If it warns about a mismatch, reapply the complete
ZIP. Older feature packs can overwrite newer modules.

Forward verifies catalog weights on first use. This can take a while for large
files. The image metadata writer reuses verified SHA-256 values while the file
identity stays unchanged. New ControlNet and CLIP Vision downloads go into the
configured model folders. The portable launcher can reuse verified copies of
these assets from `Temp\Leer`. An explicit `Modellordner.txt` takes priority
for new downloads. `LoRA-Ordner.txt` can override the LoRA location separately.
Use **Check installed model files** after copying files into a shared library.
For SD checkpoints, separate GGUF encoders and SeedVR2 assets, Forward also
checks renamed files in subfolders by size and SHA-256 before downloading.

Open `Fooocus/outputs/<date>/log.html` for the latest results. Large days are
split into pages of up to 250 entries or about 1 MiB. Use **Older** and
**Latest** to move between pages. Keep the `log-*.html` files beside the images.

The progress and final galleries display saved images directly from the
configured output folder. If the configured folder includes a hidden directory
such as `.fooocus`, Forward sends the image inline because Gradio blocks file
links to these paths. Neither method creates a session copy of a saved image.
Deleting a saved file removes it from future gallery loads. An open browser tab can still display pixels it has already loaded.
History pages can retain the prompt and settings. Temporary results, including
unsaved edits and grids, can still use the session folder. By default Forward
cleans up completed sessions on the next launch.

When you load a saved CPP text-to-image recipe with **After generation**,
Forward restores the starting resolution before applying the saved upscale.
Check the model, encoder, VAE and LoRAs if a file has moved. Supply original
input images, masks and references again for editing jobs.

## Startup and optional features

The portable launcher keeps its existing Python environment. New source
installs no longer request PyTorch Lightning or OmegaConf directly. Existing
installations can keep both packages. Torch is still used for device management
and auxiliary models. Prompt cleanup works without loading GPT-2. Translation
and background removal load their own packages when selected.

The model hash index is read at startup. Each lookup checks the file signature
before using a cached hash. Use `--rebuild-hash-cache` on the Python entry point
to check the entire library and compact the index.

For local SAM masks, **Maximum number of detections** limits how many boxes
go to SAM. Zero processes every box. No detections produce an empty mask.
Bounding box previews and empty results skip loading the segmentation model.

## Select a Base Model

Start with `Start-CPP.bat`. Open **Advanced > Models > Base Model** and select a
checkpoint from its family section. Choosing FLUX, Z-Image or Krea selects
the CPP engine automatically. Open **Model Settings** below the base model
to change the backend, text encoder, VAE or refiner where available. Collapsing
the panel preserves your selections. LoRA controls remain outside the panel.

Open **Settings > Sampling Steps** to set the number of steps for a local model.
**Standard** uses its recipe or the current SD performance preset. Enter an
integer from 1 to 60 or press **Maximum**. Distilled models are tuned for
their standard recipe. The selected SD scheduler can impose a lower limit.

Install the recommended files under **Advanced > Advanced > Model Downloads**.
Each model lists its three required components, the destination of missing files,
and direct links under its **i** button. Downloads start when you click
**Download missing files**. Use **Check installed model files** to refresh all base model cards without
downloading. Forward checks the configured folders and their subfolders before
each transfer. The Windows launcher also searches the local model folders and
legacy `clip` folders for encoders. Renamed catalog files with the same extension
can be identified by size and SHA-256. FLUX.2 and Z-Image now share the default
Qwen3 4B download. An existing Instruct-2507 encoder works for Z-Image only.
FLUX.3 and Krea require a separate Qwen3-VL 4B encoder.
A manually copied file appears after **Refresh All Files**. Configure a shared
model root with `Modellordner.txt` next to the starter.

| Model | Defaults | Text encoder | VAE | LoRA folder under `models/loras` |
| --- | --- | --- | --- | --- |
| FLUX.3 Image Klein | 16 steps, Euler, discrete, CFG 1 | Qwen3-VL 4B | FLUX.2 VAE | `FLUX.3` |
| FLUX.2 Klein 4B | 4 steps, Euler, flux2, CFG 1 | Qwen3 4B | FLUX.2 VAE | `FLUX.2` |
| Z-Image Turbo | 8 steps, Euler, discrete, CFG 1 | Qwen3 4B Instruct-2507 or compatible Qwen3 4B | FLUX VAE | `Z-Image` |
| Krea 2 Turbo | 8 steps, Euler, discrete, CFG 1 | Qwen3-VL 4B | Wan 2.1 VAE | `Krea 2 Turbo` |

The download catalog uses quantized GGUF models and encoders. Klein here
means the distilled version. For the official FLUX.3 `model.safetensors`,
rename the file to `flux-3-image-klein.safetensors` in `models/diffusion_models`.
Only use compatible adapters in each LoRA folder. Use the LoRA controls under
the selected base model or an inline LoRA tag on the first prompt line.
The SDXL and SD 1.5 LoRA controls have their own selections.

### Community Models and LoRAs

**Advanced > Model Downloads > Community Models and LoRAs** contains six optional
third-party downloads. Each card shows the model family, file size, local destination,
direct download, and model card. The realism checkpoint appears under **Base Model**.
The adapters appear in the LoRA controls for their model family.

Install Z-Image Turbo, the distilled FLUX Klein variants, or Krea 2 Turbo and their
matching components from the main download section. Consult the card before using an
adapter. The FLUX.2 Green Screen Outpainting LoRA takes its prepared canvas as an
Image Prompt reference. The Krea 2 Turbo 4-step adapter was published with the
simple scheduler. Forward currently uses the discrete scheduler for Krea.

### Image editing

Use **Input Image > Inpaint or Outpaint** for a mask or canvas extension.
SDXL can use the optional Fooocus patch. SD 1.5, FLUX Klein, Z-Image and Krea use
the CPP mask path with Fooocus blending around the edit. **Upscale or Variation**
and **Enhance** use the selected base model for diffusion. The 1.5× and 2×
options save at the requested scale even when diffusion uses a larger working
canvas. Install the optional **Fooocus Upscaler** from **Advanced > Model Downloads**
for Fast Upscale. Enhance uses the existing local SAM or SAM 3 setup for detection.

FLUX.2, FLUX.3 and Z-Image Turbo receive a reference image from the current edit
crop. Krea 2 Turbo also uses this reference when a compatible editing LoRA is
selected and its Qwen3-VL vision components are installed. Outpaint references
use the original pixels beside the extension. Forward composites the result with
the original using the feathered mask.

For standard SDXL and SD 1.5 safetensors checkpoints, install CLIP Vision and
the matching IP-Adapter Plus via **Model Downloads → SDXL and SD 1.5 Edit
References**. CPP uses those weights to guide masked edits from the original
crop. The optional Fooocus SDXL inpaint companion continues to use its own
conditioning.

FLUX Klein also supports instruction-based editing with up to four references
under **Input Image > Image Prompt**. Select **ImagePrompt** and describe the edit.
FLUX uses its own reference conditioning. Stop At and Weight apply to SDXL.
For image editing, CPP uses the base model and reports when it skips a selected refiner.
CPP refiner combinations apply to text-to-image jobs. Compare requires SDXL.

### After generation

In **Advanced > Models**, choose **After generation** directly below **Base Model**.
Leave **Input Image** off to generate from a prompt. Press **Generate** once.
The default **Disabled** keeps the original workflow.

**High-Res (Latent 1.5x)** and **High-Res (Latent 2x)** run both passes in one
CPP request. CPP enlarges the latent, samples again with the same model, prompt
and LoRAs, then decodes and saves only the final image. No extra weights are
needed. Start with 1.5x and strength 0.25. **Second pass steps** accepts 1–60,
with 0 selecting 8 extra steps. For example, 1152 × 896 becomes 1728 × 1344.
Targets round to multiples of 64 for SDXL and SD 1.5, or 16 for FLUX, Z-Image
and Krea. Higher resolutions take more time
and VRAM. Try **CPP tiled VAE** for decoding or reduce the starting size.

Use High-Res for local text to image with a native CPP scheduler. Turn off
Input Image, Refiner, Enhance and box composition. High-Res skips UCache and
the optional SDXL speed modes. Loading the saved recipe restores the starting
size so the image is enlarged only once.

The following modes take the finished RGB image after any enabled Enhance stages.

- **Refine (same size)** preserves the output dimensions. For example, generate
  with FLUX.2 Klein and select Krea 2 Turbo or a full SDXL checkpoint as **Second model**.
- **Upscale (1.5x)** and **Upscale (2x)** resize first and then refine with the
  second model. **Tiled SDXL Detail** processes overlapping tiles for larger images.
  Install the optional Fooocus Upscaler for the initial resize or use the Lanczos fallback.
- **Fast 2x** and **SeedVR2 Restore 2x** use their own weights from Model Downloads
  and need no second diffusion model.

The second model can be a full SDXL or SD 1.5 checkpoint, FLUX.2 Klein,
FLUX.3 Image Klein, Z-Image Turbo or Krea 2 Turbo. Install its required files
and use **Refresh All Files** after copying them. The second pass uses the
resolved generation prompt and seed. Base LoRAs, masks and references do not
carry over. Split models use their selected encoder and VAE, Euler and CFG 1.
SD checkpoints use the built-in VAE, DPM++ 2M SDE GPU, Karras and CFG 4.
Start at strength 0.25. For smaller changes, lower the strength. Zero steps
selects the family default (12 for SDXL and SD 1.5).

Only the final image goes to the normal output folder unless **Also save
intermediate images** is checked. For eligible text-to-image batches with
**Refine (same size)** and two models, Forward generates the base images first.
It then loads the second model once and refines each image with its own seed
and prompt. The RGB handoff keeps up to 128 MiB in RAM and uses a temporary
file for the rest. The first final image appears after the base pass for the
batch. Enable intermediate saves to process one image at a time. The existing SDXL
**Refiner Switch At** controls a separate switch during sampling. Classic,
Compare and external API jobs do not use **After generation**.

### Dedicated local editing and restore workflows

- **FLUX.2 Green Screen.** Select the fal Green Screen LoRA from Community Models
  and LoRAs. Use Inpaint or Outpaint as usual. Forward marks the edit region
  green for the reference pass and composites the prediction using the existing output mask.
- **ControlNet.** Install a matching file under Model Downloads > ControlNet.
  Use PyraCanny for edges or Control Map (CPP) for an already-prepared map.
  SDXL and SD 1.5 use OpenPose maps, and Z-Image Turbo Union Lite can also use
  depth maps. SDXL can combine an appearance reference and an independent map.
  CPP cannot load the original Fooocus CPDS Control-LoRA. Select Fooocus for CPDS.
- **SeedVR2 Restore.** Install the 3B INT8 model and VAE under Model Downloads >
  SeedVR2 Restore. Select Upscale (SeedVR2 Restore 2x) under Upscale or Variation
  or in Enhance. The two optional files total about 3.96 GB.
- **Krea Identity Edit.** Install the Identity Edit v1.1 LoRA and the Qwen3-VL
  vision projector if required. Select the LoRA and use Image Prompt. Supply the
  subject image alone, or a scene followed by the subject image. Use CPP 1265 or 1307.
  The Style Reference LoRA uses the normal Krea Image Prompt workflow.

**Z-Image Turbo ControlNet limitation.** The Lite ControlNet offered in Model Downloads can apply guidance at the wrong layers with CPP 1265 and 1307. Ordinary Z-Image text generation is unaffected. See [the upstream correction](https://github.com/leejet/stable-diffusion.cpp/pull/2752).

### CPP 1265 on Windows

[CPP 1265](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1265-7138cbe)
is the default for CUDA 12 and optional Vulkan. The runtime folders are
`cuda-1265` and `vulkan-1265`. Keep them separate. The launcher prefers a complete 1265 folder, then a complete 1307 folder.
An explicit version switch never silently substitutes another version. A
device check loads the isolated C API helper, checks its commit and exported
functions, and reports the optional Fooocus Inpaint companion separately.
These checks do not open a checkpoint or generate an image.

The companion has its own version and may live in a different runtime folder.
Performance records identify its use separately. Compare the same editing
engine when evaluating two versions. On a fresh installation without the
optional classic preview decoders, Fooocus uses the model's RGB projection
where available. The final image still uses its usual VAE.

```powershell
.\Start-CPP.bat --check
.\Start-CPP.bat
```

For an existing portable installation, close Forward and extract
`Fooocus-Forward-Komplett-Sync.zip` beside the launchers. This small update
keeps your installed runtime folders. If 1265 is missing, run
`.\Start-CPP.bat --install-cpp-1265` once. Vulkan users can substitute
`Start-Vulkan.bat`. The installer verifies the release size and SHA-256.
An existing 1265 test installation works without reinstalling.
Ordinary startup does not download anything.

Older `cuda` and `vulkan` folders remain usable when no versioned folder is present. To select
an older installation explicitly, set `FOOOCUS_CPP_RUNTIME=cuda` or
`FOOOCUS_CPP_RUNTIME=vulkan` in the launch environment. The
`--cpp-1265` switch still explicitly selects the new folder.
Supported jobs keep their model context between images. To force the CLI
for troubleshooting, set `FOOOCUS_CPP_REUSE=0`.

The [upstream MIT license](https://github.com/leejet/stable-diffusion.cpp/blob/master-1265-7138cbe/LICENSE)
and all bundled dependency notices are included in each runtime folder.
Model weights and NVIDIA components have separate terms.

### Optional CPP 1307 and automatic weight placement

[Build 1307](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1307-0a45f1e)
is a separate test runtime. Install the latest code sync next to the launchers.
Keep your existing `cuda-1265` folder. For Vulkan use `Start-Vulkan.bat`
with the same options and keep your `vulkan-1265` folder.

If 1307 is missing, use `.\Start-CPP.bat --install-cpp-1307`
once to download the verified runtime. Skip this download if the folder is already present. From PowerShell in the launcher folder, check the device
and library before opening the UI.

```powershell
.\Start-CPP.bat --cpp-1307 --check
.\Start-CPP.bat --cpp-1307
```

Close Forward between launches. To compare one change at a time, repeat
the same two-image order with a fixed seed, prompt, model and LoRAs.
Keep the first and second image timings separate. Use the normal CPP backend.
Compare SDXL deliberately disables the default SDXL speed options.

| Command | Runtime | Split-model weights |
| --- | --- | --- |
| `.\Start-CPP.bat` | 1265 when installed | CPU offload |
| `.\Start-CPP.bat --auto-fit` | 1265 when installed | Automatic |
| `.\Start-CPP.bat --cpp-1307` | 1307 | CPU offload |
| `.\Start-CPP.bat --cpp-1307 --auto-fit` | 1307 | Automatic |

`--auto-fit` or `FOOOCUS_CPP_PLACEMENT=auto` lets the engine choose where
to keep FLUX, Z-Image and Krea weights. The default is `cpu`. GPU computation
is available with both options. Krea Identity Edit and Z-Image Control use
their own workflow loaders. Ordinary SDXL and SD 1.5 placement is unchanged.
Check `Fooocus/outputs/vergleich.jsonl` for the runtime label, placement
counters, sampling times and context reuse. On memory pressure, omit
`--auto-fit` and clear the environment override. Use `--cpp-1265` to select
the original version explicitly. No file replacement is needed to switch.

For an independent LoRA experiment set `FOOOCUS_CPP_LORA_REUSE=1`. Only
multiplier changes on an otherwise identical set of files can keep the helper
alive. This is disabled by default. Check A → B → A → disabled against fresh
runs with the same seed. Compare fine details and image hashes before relying
on this option. Replacing, adding or removing an adapter always reloads the
context.

### Krea 2 Turbo references

Basic generation can reuse the Qwen3-VL 4B encoder from FLUX.3 Image Klein.
The Q4 diffusion weights and Wan 2.1 VAE add about 7.47 GB on disk.
**Model Downloads** displays both files and saves them in the configured folders.

For **Image Prompt**, select a compatible Krea Turbo editing LoRA and add your
reference images. With the GGUF text encoder, install the optional vision
projector from the Krea card (about 454 MB). A Safetensors encoder that bundles
the vision model can supply the vision input directly.
[CPP model guide](https://github.com/leejet/stable-diffusion.cpp/blob/999f489/docs/models/krea2.md)

**LoRA formats:** The engine reads Kohya-style Krea 2 LoRAs
(`lora_unet_*` keys; the pinned build includes the text-fusion name fix from
PR #2301) and native `diffusion_model.*` key names. LoRAs from the
[fal.ai Krea 2 trainer](https://fal.ai/models/fal-ai/krea-2-trainer) use the
fal-PEFT wrapper (`base_model.model.*` keys), which maps to zero tensors and
fails with `LoRA has no diffusion or text-encoder targets`. In Fooocus open
**Advanced → fal.ai LoRA Converter** (bottom of the Advanced tab), pick
the file and convert — or run
`python tools/convert_fal_lora.py "<lora>.safetensors"`. The portable pair
from `tools/sd_cpp` (`Konvertiere-fal-LoRA.bat` +
`convert_fal_lora_standalone.py`) can be dropped into any LoRA folder: drag
the trainer file onto the .bat or double-click and type its name. All three
rewrite the prefix to the native names without touching tensor bytes and
write a converted `(sd-cpp)` file beside the original. The converter needs
the bundled safetensors package. Files without matching keys produce no
output. Existing files are never replaced.

When more than one LoRA folder is configured, the converter shows the source
folder beside each name. After conversion, **Verified file path** gives the
full path of the copy. You can select the original again and click **Convert
for sd.cpp** to locate an existing copy without overwriting it. Forward checks
that the file is readable and the LoRA menu points to it. This does not test
whether the adapter matches your model weights.

Choose the matching **Base Model** and select the copy under **Models → LoRAs**.
The converter only lists originals. If two libraries would supply different
copies under the same relative name, use a unique source filename.

**Train against the exact local variant.** fal.ai also offers *Base*
trainers (FLUX.2 Klein 9B Base, FLUX.3 Klein Base) that train the pretrained
base checkpoints — not the aligned variants Forward ships (the file catalog
excludes `base` weights on purpose). A LoRA from a different size fails to
load even after conversion; a LoRA from the same-size Base line loads
cleanly, but its subject transfers only weakly to the aligned model. Use
the [FLUX.2 klein 4B trainer](https://fal.ai/models/fal-ai/flux-2/klein/4b/lora)
for the local FLUX.2, the non-Base FLUX.3 Klein trainer for FLUX.3, and the
Krea 2 trainer for Krea (it trains RAW and officially applies to Turbo).

## Optional Fooocus Advanced 0.9.4 (experimental)

Start Forward with `Start-CPP.bat`. Open **Advanced > Advanced > Fooocus Advanced Legacy**
and choose **Install Legacy engine**. Forward fetches the source archive (about 4.7 MB)
from [the pinned Advanced revision](https://github.com/micha42-dot/Fooocus_Advanced/tree/5ba643c835a4aa7ce8759c275081d812bfd47e6c).
It verifies the combined SHA-256 of the required paths and contents before use.
The verified engine then appears under **Generation backend**.
The ZIP remains under `Fooocus/cache/classic/` for offline restarts. A corrupt cache or a
different revision is rejected. For a clean, matching local checkout, set
`FOOOCUS_CLASSIC_PATH` to its absolute folder containing `args_manager.py` before launch.
A configured local source never falls back to a download.

Forward runs the verified files with the existing Python interpreter and installed dependencies.
No second UI starts. Models, LoRAs, temp and outputs use Forward's configured locations.
Automatic model downloads are disabled. The original engine can require local supporting files
such as Fooocus V2 expansion for SDXL even when a style is disabled.
Forward passes its style definitions, LoRA limit, VRAM policy, attention settings, SAM 3
endpoint and tiled upscale batch size to Advanced. Refreshing the file list in Forward
refreshes the running child on the next job. If a batch fails, the gallery keeps its
completed images even when intermediate results are hidden. The original PyTorch and
safetensors loaders leave the shared model files in place on load errors.

Successive Advanced jobs share the child. Its idle timeout follows `FOOOCUS_CPP_IDLE`
(default 60 seconds, range 15 to 900). Verified model hashes persist under
`Fooocus/cache/classic/hash_cache.txt` across process restarts. Starting a job with another
backend closes the child before loading the next renderer. The original **Fooocus** option and **Compare SDXL** still use
the embedded reference. The latter preserves shared prepared prompts for a controlled comparison.
`Start-CPP-Legacy.bat` continues to run unoptimized CPP.

For a hardware check, use one fixed seed and checkpoint, then run Advanced twice and CPP once.
Check previews, Skip in a series, Stop, output paths and console memory readings. Repeat with
an SD 1.5 base and a compatible LoRA, then test SDXL with an SD 1.5 refiner. Compare the same
settings with **Fooocus** before retiring the embedded reference. Advanced timings use
the `advanced-0.9.4` run label. Total time now includes initial source verification, download if
needed, process startup and first checkpoint load. Look for `advanced_startup` on a cold job
and `advanced_dispatch` on a warm job. Compare warm jobs separately.

The CPP detail ladder always uses Spectrum Light, even if the regular profile is Medium
or Bold. A detail run requires the runtime to confirm the requested SageAttention or INT8
mode when creating the context. Individual layers may still use the runtime's fallback.

## Check a local executable

Use the [pinned upstream release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1265-7138cbe)
and keep the extracted executable and its libraries together. Use CUDA 12 on
NVIDIA. Vulkan is a separate optional package. Verify the archive against the upstream
SHA-256 digest before running code. From the Fooocus repository root run

```powershell
python tools/check_sd_cpp.py "C:\sd-cpp\sd-cli.exe"
```

This prints the version and available devices and checks the expected CLI flags.
It does not load a model. To verify inference with an existing full SDXL base
checkpoint, use the Fooocus Python environment and a new output filename.

```powershell
python tools/check_sd_cpp.py "C:\sd-cpp\sd-cli.exe" --model "models\checkpoints\model.safetensors" --out "sample.png"
```

## SD 1.5 in the CPP backend

Choose **stable-diffusion.cpp** and Standard guidance with Speed or Quality.
Use complete local .safetensors checkpoints — the engine reads no .ckpt
pickles. The portable pair from `tools/sd_cpp` (`Konvertiere-ckpt.bat` +
`convert_ckpt_standalone.py`) writes a separate .safetensors file for trusted checkpoints only. It refuses to overwrite an existing file. To use it, drop both files into
`models/checkpoints` and drag the model onto the .bat. SD 1.5 supports
variations, upscaling, masked edits and Enhance. Install the matching
reference weights for Image Prompt. Compare and the SDXL speed options
are reserved for SDXL.

- For text to image select SD 1.5 under **Base Model** and leave **Refiner**
  empty. Start at 512 x 512. Use SD 1.5 LoRAs only. The portable starter's
  stock SDXL offset adapter and Fooocus V2 expansion are skipped.
- For refinement choose SDXL under **Base Model** and SD 1.5 under **Refiner**.
  Leave UCache off. Use Karras, normal, sgm_uniform or exponential. At 30
  steps, **Refiner Switch At** 0.8 runs 24 base steps and 6 refiner steps.
  An earlier switch gives SD 1.5 more influence. Both stages need a step.
  The external VAE applies to SDXL. Forward routes matching LoRAs to the
  respective stages. For adapters without metadata, place SD 1.5 LoRAs
  under `loras/SD15/`. The worker groups SDXL base passes before switching
  to SD 1.5, so a series can reuse one model context per stage.

CPP finishes the SDXL portion at zero sigma and passes the RGB result to
the SD 1.5 VAE at the same resolution. The second pass uses the remaining
sigmas scaled by 1.4 and increments the seed. The helper uses memory for
the handoff. The CLI fallback uses a private temporary PNG. Only the final
image is saved to outputs. Classic uses a latent interposer, adapted CLIP
conditioning and noise statistics from the first stage. CPP encodes the
resolved prompts with each checkpoint's own CLIP. Results can differ.

## Compare the two renderers

1. Use the same full SDXL base checkpoint with both text encoders and its own VAE.
   The experimental path accepts local `.safetensors` files in configured
   checkpoint folders. It checks the header before releasing the active model.
2. Launch from a configured Fooocus environment with a local checkpoint installed.
   On systems without CUDA, add `--always-cpu` for the Python side. The selected
   sd-cli build detects its own devices independently.

   ```powershell
   python launch.py --disable-model-download --sd-cpp "C:\sd-cpp\sd-cli.exe" --performance-log compare.jsonl --performance-run-label sdxl
   ```

3. Under **Models → Model Settings → Generation backend**, choose **Compare SDXL (one pair)**.
   Start with seed 42, 1024 × 1024, Speed, Euler, Karras, CFG 5, CLIP skip 2
   and Standard guidance. For a baseline, disable LoRAs. Disable the
   refiner, Input Image, Enhance, boxes, translation, FreeU, DeepCache and
   ToMeSD. Use the model's default VAE.
4. Click **Generate**. The comparison always creates one pair regardless of
   the image count. Fooocus runs first, followed by sd-cli. The worker resolves
   styles, arrays and wildcards once. Both passes use the same checkpoint,
   seed and prompt text. Fooocus V2 expansion, sharpness, ADM scaling,
   adaptive CFG and live previews are disabled for the pair. Regular generation
   keeps your settings. The gallery labels each image with its renderer and time.
5. Repeat for several seeds. With logging enabled, each pair has a unique ID.
   The report excludes incomplete pairs and mismatched workloads. The run label
   gets a `/native` or `/cpp` suffix. Use a distinct label per build or device.

   ```powershell
   python tools/performance_report.py outputs/compare.jsonl --baseline sdxl/native --candidate sdxl/cpp
   ```

Both times include model loading, rendering and saving. The worker releases
native models before each pass. Prompt resolution, checkpoint hashing, model
release and grid creation are outside the timers. The operating system may cache
the checkpoint, especially on the second pass. These timings describe this
workflow, including CLI startup. They do not measure steady-state sampling speed.

The two performance flags are optional. With logging on, the comparison samples
resident RAM every 200 ms, adding the CLI process to Fooocus during its pass.
Short peaks may be missed and shared pages can count twice. Use an external GPU
monitor for peak VRAM. PyTorch cannot see allocations in sd-cli.
Matching sampler names and seeds do not guarantee identical noise or pixels.
Review prompt adherence, composition, artifacts and colors alongside timings.
Record device, build, model hash and whether the OS file cache was warm.

## Windows CPP packages

Close other Fooocus processes and extract the package beside `run.bat` in
a CPP-capable Fooocus Forward installation. Both packages reuse the
installed Python environment and local models and write to `Fooocus/outputs`.

| Package | Launcher | Runtime | Separate settings |
| --- | --- | --- | --- |
| CUDA 12 (default) | `Start-CPP.bat`, `Start-CUDA.bat` (compatibility alias), `Start-CPP-Legacy.bat` | `cuda-1265/` | `Test-Konfiguration-CUDA.txt` |
| Vulkan (optional) | `Start-Vulkan.bat` | `vulkan-1265/` | `Test-Konfiguration.txt` |

The launchers open **stable-diffusion.cpp** directly. `Start-CUDA.bat` is
byte-identical to `Start-CPP.bat`; the Legacy starter opts out of speed
experiments and forwards its command-line arguments. Under **Advanced → Models**,
switch to **Fooocus** or **Compare SDXL (one pair)** as needed. Keep both
runtime folders separate. The optional Vulkan build with `fooocus-cli.exe`
supports the custom inpaint head and patch. The CUDA package uses upstream
masked diffusion for these edits.

Run `Start-CPP.bat --check` or `Start-Vulkan.bat --check` from a terminal for
a device probe without loading models. The CUDA launcher checks for a CUDA
device in both PyTorch and sd-cli before opening the UI. A failed CUDA probe
stops startup. Check for `[CUDA] sd-cli: CUDA0` and the GPU name.

### Reuse a loaded model

For text-to-image jobs, including UCache and tiled VAE, Forward can keep one local CPP process and
its model context alive between images. The helper uses the shared library
from the selected build beside `sd-cli`. It receives prompts and returns RGB
pixels and previews through private pipes. No extra Python installation or
network service is needed. If the library is missing or incompatible, Forward
uses the CLI.

To check reuse, select **stable-diffusion.cpp**, turn off UCache and tiled
VAE and generate two images in one click. Look for `[CPP] Reusing model context.`
on the second image. Prompt, seed and sampler settings are sent for each
image. Changing the checkpoint, VAE or LoRAs reloads the context. The process
exits after 60 idle seconds, on cancellation or before a different backend
needs the GPU. On CUDA, Fooocus V2 prompt expansion can keep the CPP
context between clicks when available memory covers the text model, a 30%
margin and the inference reserve. If memory is tight, Forward releases the
context. A CUDA out-of-memory error during expansion with a live context
triggers one retry with the same seed after releasing CPP.

When the CPU copy of the Fooocus V2 expansion model is available, the helper
session keeps it until the CPP process is released. Each prompt still expands
with its own seed. Set `FOOOCUS_CPP_EXPANSION=0` to release this CPU copy
between jobs while keeping prompt expansion enabled. Single variations, detail
passes, standard masked edits, native FLUX.2 and FLUX.3 references and masked
Z-Image references can also reuse the model. The helper receives fresh RGB
pixels, optional grayscale masks and reference images for each request. It uses
the same strength and schedule as the CLI. Fooocus head/patch edits, Krea
references, Image Prompt scripts and safety filtering keep their existing
paths. Enhance can reuse the context when its only operation is a variation.
Detectors and GPU upscalers can require an earlier release. Fast Upscale
and SeedVR2 check required weights before generating the source image.

In the benchmark log, `cpp_context_start` and `cpp_context_reuse` count completed
helper renders with a new or existing context. `cpp_cli` counts completed CLI
renders. `cpp_cli_fallback` counts retries after the helper was unavailable.
Counts apply to render calls, including individual tiles.
To disable reuse, set `FOOOCUS_CPP_REUSE=0` before launching Forward.

Comparison runs always use the CLI for a cold start. The portable CUDA
launcher now prints `[Compare]` counters for each pair by default. These
include native UNet calls, CPP graph starts and reported weight uploads
when available. The comparison log records `cpp_cfg_batch_confirmed` when
the renderer reports joint CFG and `cpp_cfg_batch_unconfirmed` otherwise.
The latter includes runs without verbose evidence. The KV launcher also
records `cpp_kv_reused` when the cache reports hits. Debug logging to a temporary file can add overhead. Set
`FOOOCUS_CPP_PROFILE=0` to benchmark without debug counters. Worker time
covers both passes and setup. Total time also includes queuing and UI work.

### Measure CUDA performance

Start with **CPP UCache** and **CPP tiled VAE** off. On this CLI version,
UCache prevents the UNet from processing the positive and negative branches
together. It can cost time even when zero steps are skipped. Compare mode
reports `Batched CFG: active` when the CLI confirms batching. This requires
compatible conditioning shapes and a supported model. The diagnostic only
reports the status, without copying prompts or file paths into the console.

The portable CUDA starter enables `--mmap` for standard text-to-image jobs.
This lets Windows map weights from disk and reuse cached pages. The effect
depends on available memory, storage and LoRAs. To isolate loading time,
repeat with `Start-CPP.bat --no-mmap` and the same model, LoRAs, prompt, seed,
steps and resolution. Compare the first step, sampling time and total time
across several runs. Log labels are `cuda-mmap/native` and `cuda-mmap/cpp`
by default, or `cuda/native` and `cuda/cpp` with the switch. Reused variation
and Tiled Detail contexts honor the same setting. CLI edits and Image Prompt
keep their previous loading paths.

For a separate CUDA convolution test, run `Start-CPP.bat --conv-off`. This
sets `--conv-direct auto,diffusion=off` for standard text-to-image jobs.
It selects the im2col path for the UNet and leaves VAE and attention settings
alone. Memory use, speed and numerical results can vary. Compare the
`cuda-mmap-conv-off` run against plain `Start-CPP.bat`, keeping the seed,
prompts, LoRAs, sampler, steps and resolution fixed. Leave UCache and tiled
VAE off. The console estimates average step time after the first step from
the CLI sampling timer and its first iteration rate. Check total time too.

### Profile a reused CUDA model

Run `Start-CPP.bat` with the CUDA package and select
**stable-diffusion.cpp**. Generate two text-to-image results in one click
with UCache, tiled VAE, Input Image and Enhance off. The shared-library
path also requires an unfiltered job. For a second test with Fooocus V2,
generate one more image within 60 seconds of completion. Check for
`[CPP] Reusing model context.` and compare the first step, the mean of
steps 2 through N and total time with unchanged settings.

For the profile lines and the `-profile` run label, set the measurement
environment before launching (a command prompt keeps both for the
session):

```text
set FOOOCUS_CPP_PROFILE=1
set GGML_CUDA_GRAPH_DEBUG=1
```

`FOOOCUS_CPP_PROFILE=1` adds `-profile` to the run
label. The helper reports selected engine counters when available, including
CFG batching, CLIP cache hits and weight uploads. Missing log events are
inconclusive. Weight types describe checkpoint storage. Confirming Tensor
Core use requires GPU hardware counters. The new diagnostics omit prompts.
With one NVML device, the profiler samples device-wide GPU utilization,
free memory and PCIe rates every 200 ms between the first and final steps.
Other applications can affect these readings.

For each image the profiler also prints one `transfers` line per job phase
that moved weights: model load, prompt encoding, the first UNet call, later
steps and VAE decoding. Each phase reports staged MiB, evictions, segments
and workspace size where the engine reported them. A phase without reported
counters stays absent instead of showing zero. Compare the first order of a
launcher start with later orders: cold and warm runs attribute different
amounts to the load and first-step phases, while later steps should stay
stable. Segments and evictions in the later-steps phase indicate that the
compute buffer plus resident weights exceed free VRAM during sampling.

For kernel and transfer durations, optionally capture the CPP helper with
CUDA tracing enabled in NVIDIA Nsight Systems. Export and inspect the capture
locally. Durations are summed across the capture and may overlap.

```text
nsys export --type sqlite --output capture.sqlite capture.nsys-rep
python tools/sd_cpp/cuda_trace.py capture.sqlite
```

### Evaluate launcher benchmarks

The portable launchers start Fooocus with `--performance-log`, which appends
one JSON line per order to `Fooocus/outputs/vergleich.jsonl`. The report
tool reads that file, groups contiguous records per run label into launcher
starts and reports the first order (cold, model load) separately from later
orders (warm, reused context). It prints per-stage medians such as
`sd_cpp_sample`, `sd_cpp_first_step` and `sd_cpp_step_mean`, a warm-only
speedup, a fairness check over model, steps, CFG, sampler and resolution,
and a repeat check that flags whether the same seed and workload produced
identical image hashes across orders.

```text
python tools/performance_report.py Fooocus/outputs/vergleich.jsonl --baseline cuda-mmap-spectrum-light-profile --candidate cuda-mmap-int8-spectrum-light-profile
```

Keep the same model, LoRAs, prompt, fixed start seed and seed sequence across
launchers, and restart the app for every variant. Cancelled or failed orders
are excluded from the statistics. Fairness warnings mean the numbers are not
comparable as they stand.

If a run prints `[CPP stall] Ns without host progress`, the wall clock was
paused on the host pipe while the engine kept sampling cleanly. The engine
phase timers (`sample`, `steps 2-30 avg`) remain valid for the benchmark;
ignore the polluted `Total time` of such a run. The marker names the gap
length so stalls from antivirus scans, open Explorer windows on the outputs
folder or background disk activity become measurable and attributable.

### SDXL speed standard (SageAttention + Spectrum Light)

**Der Standard: `Start-CPP.bat` startet direkt mit SageAttention + Spectrum Light.** Der Starter setzt `FOOOCUS_CPP_SPEED=sage-spectrum`, aber nur, wenn die Variable noch nicht definiert ist — wer sie selbst setzt, gewinnt. Gemessen auf der RTX 4060: 25,45 s warm (0,717 s/Schritt) gegen ~22,9 s Classic und ~34,7 s für den unmodifizierten CPP-Pfad. Die Engine behält die volle CFG-Führung. DPM++ 2M SDE oder Euler mit mindestens 12 Steps, UCache und tiled VAE aus.

**Die CUDA-Starter** (gemessen auf der RTX 4060, warm, 1152×896, 30 Steps, 2 LoRAs; Classic-Referenz ≈ 22–23 s):

| Starter | Wirkung | Gemessen | Qualität |
|---|---|---|---|
| `Start-CPP.bat` | **Standard**: `sage-spectrum` als Default | 25,45 s warm (0,717 s/Schritt) | „ziemlich gut", modellabhängig |
| `Start-CUDA.bat` | Kompatibilitätsalias, byte-identisch mit `Start-CPP.bat` | wie `Start-CPP.bat` | wie `Start-CPP.bat` |
| `Start-CPP-Legacy.bat` | unmodifizierter Pfad, keine Speed-Experimente (`FOOOCUS_CPP_SPEED=none`) | ~34,7 s | gut (Engine-Referenz, Wiederherstellung) |

`Start-Vulkan.bat` ist der separate optionale Vulkan-Einstieg; seine Messwerte
sind nicht mit den CUDA-Werten vermischt. Unbekannte `FOOOCUS_CPP_SPEED`-Werte
werden jetzt beim Start und vor der Generation abgelehnt, statt still den
Regular Path zu benchmarken.

**Wichtig: Die Qualität ist modellabhängig.** Beide Bausteine sind verlustbehaftete Näherungen (quantisierte Attention, vorhergesagte Schritte), und manche Modelle vertragen sie schlecht. Pro Modell einmal die Detail-Leiter laufen lassen (siehe „Diagnose fine-detail differences"): Sie rendert die Varianten seitenweise bei gleichem Seed — Standard (Referenz, ~34,7 s), Spectrum (28,66 s), Sage (29,4 s), Sage+Spectrum (25,45 s), INT8 (26,41 s), INT8+Spectrum — und zeigt sofort, welcher Baustein bei diesem Modell Qualität kostet. Fällt der Standard bei einem Modell durch, bleibt `Start-CPP-Legacy.bat`.

Regeln für jede Messung: Backend **stable-diffusion.cpp** wählen, **2 Bilder** generieren, UCache und tiled VAE aus. **Compare SDXL misst immer den Standard-Pfad** — die Speed-Experimente sind dort bewusst aus. Nach jedem Lauf prüfen: Startbanner nennt den Modus, Profilzeilen bestätigen ihn (`sage=True`/`int8=True`, `Spectrum forecasts=5/30`).

**Die übrigen Experimente sind Umgebungsvariablen.** Die früheren Einzel-Starter (Sage, Spectrum, Int8, Int8-Spectrum, Spectrum Medium/Bold, Speed, Conv-Off, VAE-Conv-Off, Linear-I8, I8-All, UNet-Q8, Unbatch-Kombinationen, 1247, KV, Graphs, Batch) sind entfallen; die Engine-Pfade laufen weiter über `FOOOCUS_CPP_*`. In einer Eingabeaufforderung vor dem Start setzen, dann `Start-CPP.bat` aufrufen:

```text
set FOOOCUS_CPP_SPEED=sage        (nur SageAttention)
set FOOOCUS_CPP_SPEED=spectrum   (nur Spectrum Light)
set FOOOCUS_CPP_SPEED=int8       (All-INT8-Attention)
set FOOOCUS_CPP_SPEED=cfg60      (normale CFG nur in den ersten 60 %)
set FOOOCUS_CPP_SPECTRUM=medium  (breiteres Forecast-Fenster)
set FOOOCUS_CPP_UNBATCH=1        (CFG-Zweige getrennt)
set FOOOCUS_CPP_QUANT=q8_0       (UNet-Gewichte quantisiert — LoRA-Strafe!)
set FOOOCUS_CPP_LINEAR=i8        (INT8-GEMM, braucht q8_0-Gewichte)
set FOOOCUS_CPP_CONV_DIRECT=off      (Diffusion auf im2col)
set FOOOCUS_CPP_CONV_DIRECT=vae-off  (VAE-Decode auf im2col)
set FOOOCUS_CPP_RUNTIME=cuda-1247    (offizielle 1247-Laufzeit)
set FOOOCUS_CPP_KV=1             (KV-Cache-Paket)
set FOOOCUS_CPP_GRAPHS=1         (Graphs-Build)
set FOOOCUS_CPP_BATCH_CFG=1      (Batched CFG)
set FOOOCUS_CPP_DETAIL_TEST=1    (Detail-Leiter, dazu FOOOCUS_CPP_SPEED=none)
set FOOOCUS_CPP_PROFILE=1        (Mess-Zeilen und -profile-Label)
set GGML_CUDA_GRAPH_DEBUG=1      (Engine-Profilzeilen)
```

Wer eine der Variablen dauerhaft will, ohne sie vor jedem Start zu tippen,
kann sie in Windows als Benutzervariable setzen; `Start-CPP.bat` überschreibt
nur `FOOOCUS_CPP_SPEED`, und auch das nur, wenn sie undefiniert ist.

Technischer Hintergrund der beiden Standard-Bausteine:

- **Spectrum Light** nutzt das optionale `spectrum-light`-Profil für Text-Jobs
  mit Euler, Euler ancestral, DPM++ 2M oder DPM++ 2M SDE ab 12 Steps. Nur das
  mittlere Drittel erlaubt Forecasts; ein festes Fenster von zwei verhindert
  aufeinanderfolgende Forecasts. Bei 30 Steps sind die üblichen Forecast-
  Positionen 11, 13, 15, 17 und 19 (`Spectrum forecasts=5/30`). Jeder Forecast
  spart eine volle gebatchte UNet-Auswertung — und kann Qualität kosten.
- **SageAttention** ([Upstream-Guide](https://github.com/leejet/stable-diffusion.cpp/blob/999f489/docs/guides/sage_attention.md))
  behält die volle CFG-Führung und fordert quantisierte Attention nur für die
  Diffusion. GPUs unter SM80 behalten die automatische Attention; der Default
  fällt dort auf Spectrum Light allein zurück. `sage` nutzt die automatische
  Kernel-Auswahl, die auf SM89 mit einem CUDA-12.4+-Build die FP8-PV-Kernel
  (SageAttention 2/2++) wählt und nie All-INT8; `int8` erzwingt den
  All-INT8-Kernel (INT8-QK^T und unsigned×signed PV) und zeigte auf der
  RTX 4060 Hauttexturverlust. Achte auf `sage=True` beim Modell-Laden.
  Nicht unterstützte Layer können auf FlashAttention zurückfallen; auf kurzen
  Sequenzen kann die Attention-Quantisierung mehr kosten als sie bringt.
- **cfg60** nutzt normale CFG für die ersten 60 % der Steps (aufgerundet),
  danach nur positive Konditionierung. Benötigt CFG über 1, mindestens 20
  Steps und Euler, Euler ancestral, DPM++ 2M oder DPM++ 2M SDE. Feindetail
  und Negative-Prompt-Befolgung können sich ändern — nicht Teil des Standards.

Compare, image edits, Enhance and other jobs outside the regular model reuse
path keep their existing settings. These experiments leave the local weights
and the Fooocus UI unchanged.

### Diagnose fine-detail differences against Fooocus Classic

Classic applies two sampling-time modifications the CPP renderer does not:
the anisotropic sharpness filter (`modules/patch.py`, `modules/anisotropic.py`)
blends up to `0.001 x sharpness x progress` of a joint bilateral filtered
positive prediction into the guidance, and `timed_adm` masks the ADM part of
the SDXL embedding during the first `adm_scaler_end` fraction of steps. At
CFG 4 with Adaptive CFG 7 the adaptive CFG mimic stays inactive.

`FOOOCUS_CPP_DETAIL_TEST=1` activates the ladder. Set it together with
`FOOOCUS_CPP_SPEED=none` before `Start-CPP.bat`; a command prompt keeps
both for the session. Select
**Compare SDXL (one pair)** as the generation backend and generate with a
fixed seed, a fully written prompt without Fooocus V2 expansion, the same
model, LoRAs, VAE, sampler, CFG and resolution. The comparison saves PNGs
of Classic with Image Sharpness 2 and 0 plus the CPP speed ladder at one
seed: standard, Spectrum Light, SageAttention, SageAttention + Spectrum
Light, INT8 and INT8 + Spectrum Light (the Sage variants need SM80 and are
skipped below). When
`cuda/forward-detail.dll` from `build_windows.py --detail` is installed, two
further variants run the Classic sharpness filter inside the CPP sampler
(`forward-detail.patch`, mathematically equivalent to Classic's filter);
without that DLL the six speed variants still run and the console says so.
Read the ladder left to right: the first variant that visibly loses detail
names the component that costs quality on this model, and the step before
it is the fastest acceptable fallback.

The two filter passes run on a separate Flash Attention host. Compare them
with each other. INT8 runs on the stock CUDA library. A filter pass never
uses INT8. The log checks filter use, INT8 activation and Spectrum forecasts.
The first image of each context includes startup time.

An optional texture report can help locate differences.

```text
python tools/detail_report.py classic-sharpness2.png cpp-spectrum.png --crop 384,256,384,384
```

The tool compares texture statistics per tile instead of pixels, because
same-seed images from different backends are not aligned. It reports
high-pass energy, edge strength and coherence. Coherence separates
structured detail such as pores from incoherent grain. `--crop` restricts
both images to a face region; the listed tiles give the coordinates for a
100% zoom. Compare Classic sharpness 2 with each CPP variant, and Classic
sharpness 2 with Classic sharpness 0 to see the filter's own contribution.

### Spectrum forecast profiles

The default `spectrum-light` stays the untouched reference (five of 30
forecast steps). Two opt-in profiles widen the forecast region without ever
chaining forecasts (the window stays at two, so a real evaluation always
follows each forecast). They are environment values now — set
`FOOOCUS_CPP_SPECTRUM` before `Start-CPP.bat`:

| Profile (`FOOOCUS_CPP_SPECTRUM`) | Forecasts of 30 | Warmup | Exact tail |
| --- | ---: | ---: | ---: |
| `light` (default) | 5 | 10 | final third |
| `medium` | 7 | 8 | final quarter |
| `bold` | 9 | 8 | final sixth |

Each extra forecast skips one full batched UNet evaluation (~0.8 s warm
on the RTX 4060). Medium and Bold read the same steps, model and seed;
compare their PNGs against Light at 100% zoom before adopting one. The
profile also applies to the INT8+Spectrum and Sage+Spectrum speed
combinations. Bold eats into the detail-critical
tail: judge skin texture carefully.

### Warm context idle timeout

The reused model context is released after 60 idle seconds. Any non-CPP
task (Classic or Compare) releases it immediately, so the
hold only affects pauses inside the CPP backend. Set
`FOOOCUS_CPP_IDLE` (15 to 900 seconds) to keep the warm context alive
across pauses; `test_cuda.py` validates the value and prints the chosen
timeout. The default stays 60.

### Separate CFG branches (unbatched)

The engine batches compatible CFG branches into one UNet call by
default. Two same-day measurements on the RTX 4060 with SDXL at
1152 x 896 show the opposite on this GPU: the batched call measured
about 13 percent slower per step than two separate calls
(1.028 s/step batched versus 0.894 s/step unbatched, identical model,
LoRAs and resolution). The order of operations changes, the math does
not: there is no quality trade-off.

Set `FOOOCUS_CPP_UNBATCH=1` to opt out
(CLI `--batched-cfg off`) — in a command prompt before `Start-CPP.bat`.
The log marks the run with
`[CPP speed] Separate CFG branches` and the label `-unbatch`; the
profile line `CFG batch: confirmed` disappears. Combine it freely with
every speed mode, UNet quantization or the convolution A/B. Note the
same-day measurement: unbatching helped the plain standard path, but
cost about one second on the Sage+Spectrum stack — the engine batches
only compatible branches by itself.

### Experimental UNet weight quantization

**Measured on the RTX 4060 and rejected for LoRA workflows:** the q8_0
conversion worked (no load staging, a single eviction warm), but with
active LoRAs the engine cannot merge them into quantized weights and
switches to `lora_mode=forward`, applying every LoRA as a runtime delta
in each step. Result: 1.71-1.72 s per step versus 1.03 s for F16 with
merged LoRAs — about 67 percent slower. The Python layer warns about
this combination. `FOOOCUS_CPP_QUANT=q8_0` remains for
LoRA-free experiments, where the MMQ kernels may still win.

Technical background: the pinned engine converts matching tensors to
another ggml weight type at load time (`--tensor-type-rules`).
`FOOOCUS_CPP_QUANT=q8_0` quantizes only the diffusion UNet to `q8_0` via
`^model\.diffusion_model\.=q8_0`: CLIP, the VAE and small
precision-sensitive tensors keep their stored type. The conversion
repeats on every cold context. Quantized UNet weights are also the
prerequisite for the INT8 linear path, which `sd_ggml_requantize_i8_block()`
only enables on quantized types — but with LoRAs active that combination
inherits the same forward-mode penalty.

### Experimental INT8 linear layers

The pinned engine can run the diffusion linear layers with runtime
quantized activations (`--linear-type diffusion=i8`): weights and
activations rotate through a normalized Hadamard matrix before the
INT32-accumulated GEMM. **The path requires quantized UNet weights** —
`sd_ggml_requantize_i8_block()` only maps Q4/Q5/Q6/Q8/K-quants, so on F16
weights the engine silently keeps the plain GEMM (the log warns
`needs quantized weights`). Pair it with the UNet quantization above.

Pair it with the UNet quantization above: `FOOOCUS_CPP_LINEAR=i8`
enables the INT8 linear path on top of `FOOOCUS_CPP_QUANT=q8_0` —
compare the two values separately to isolate the linear effect. Setting
both plus `FOOOCUS_CPP_SPEED=int8-spectrum` reproduces the former
I8-All combination. The label carries `-linear-i8`. Judge skin texture
at a fixed seed before adopting it.

### Experimental convolution A/B for Windows

`FOOOCUS_CPP_CONV_DIRECT=off` (set before `Start-CPP.bat`) forces the
diffusion UNet onto the im2col
convolution path (CLI `--conv-direct
auto,diffusion=off`). The automatic CUDA probe selects the direct
kernels on this GPU; the upstream performance guide explicitly
recommends comparing both paths because either can win depending on
architecture and shapes. Batched CFG, speed modes and the profile
instrumentation stay on. The log marks the run with
`[CPP conv] Diffusion convolution forced to off` and the benchmark label
`-conv-off`.

`FOOOCUS_CPP_CONV_DIRECT=vae-off` runs the same A/B for the VAE only
(`FOOOCUS_CPP_CONV_DIRECT=vae-off`, CLI `--conv-direct auto,vae=off`).
On CUDA the automatic probe enables the direct convolution for every
module without timing it, and the direct VAE decode allocates a
3.7 GiB workspace — on an 8 GiB card the profile counted 9-10 eviction
events during decode. The im2col path needs a smaller workspace and may
decode faster despite the transform overhead. Diffusion keeps the
automatic selection, sampling stays untouched; only the decode can
change (and only in the last digits of the pixel values). Compare
`vae_decode` of the second image against `Start-CPP.bat`; the label is
`-conv-vae-off`.

Run `Start-CPP.bat` twice with identical settings
and two images each — once with `FOOOCUS_CPP_CONV_DIRECT=off` set in the
prompt, once without; compare `steps 2-30 avg` and `sample` for the second
image. `FOOOCUS_CPP_CONV_DIRECT=on` forces the direct kernels explicitly
for the reverse arm. A fresh prompt restores the automatic selection.

### Optional official master-1247 runtime

`Fooocus-Forward-CPP-1247.zip` installs the official upstream release
`master-1247-bb5af6a` (SHA-256 `e230487167ff7accbfdbe93dd905f5ffe2dda1b5d20151802b16c18d75fd8a32`)
as a parallel `cuda-1247` folder. The installed `cuda` folder stays
untouched. Four upstream commits follow the former pin `master-1243-999f489`:
an F16/BF16 alignment fix, pinned host memory reclamation and pageable
weight-upload staging, plus documentation and an FFmpeg fix. The bundled
ggml (and therefore the CUDA kernels) is identical to the pin, so steady
sampling speed should not change; the staging path of the first image
may improve.

Set `FOOOCUS_CPP_RUNTIME=cuda-1247` before `Start-CPP.bat` to select the
folder. The log marks the run with `[CPP runtime] Using the pinned official
build in cuda-1247` and the benchmark label `-cuda-1247`. Compare with
`Start-CPP.bat` and identical settings, two images each. The value must
name a `cuda*` folder next to the launcher and cannot be combined with
the Graphs build.

### Experimental CUDA Graphs build for Windows

**One-time build environment (~6 GB, administrator rights), not present by
default:** install the [Visual Studio 2022 Build
Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with the "Desktop
development with C++" workload (MSVC v143 and Windows 11 SDK) and the
[CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12.8.0-download-archive)
(express install is sufficient). Open an "x64 Native Tools Command Prompt
for VS 2022" and confirm `cl`, `cmake --version`, `ninja --version` and
`nvcc --version` all respond. No Visual Studio IDE is required.

Use an x64 Visual Studio developer prompt with CMake, Ninja, CUDA 12.8
and an existing portable CUDA installation. Obtain the
[pinned ggml ZIP](https://codeload.github.com/leejet/ggml/zip/5db9ef67837ac4595b7d1470ef8070bf6c69b0f3)
as `ggml.zip` and the original Forward CUDA package. Check both hashes and
tool availability first. Replace the example portable path as needed.

```text
python tools/sd_cpp/build_cuda_graphs.py ggml.zip SDXL-Test-CPP-CUDA12-999f489.zip C:\Forward --check
```

Omit `--check` to build the ggml CUDA backend with Graphs enabled.
Use `--arch 89` for a local Ada-only build. Omit it for all supported SMs.
The default parallelism is capped at four CPU jobs. Use `--jobs 2` to limit RAM use.
The script probes the candidate before placing it in a new `cuda-graphs`
folder. After a successful build, start `Start-CPP.bat` with
`FOOOCUS_CPP_GRAPHS=1` set in the prompt and compare against a run
without the variable, identical
settings. The original `cuda` directory stays intact. A successful device
probe alone does not establish a speedup or graph reuse.

### Experimental SDXL text projection cache

Extract the Windows KV add-on beside `run.bat`. Set `FOOOCUS_CPP_KV=1`
before `Start-CPP.bat` on a
single NVIDIA GPU (SM75 or newer) with the pinned CUDA 12 runtime. The launcher
checks both executables for CUDA0. The regular starter keeps the stock CLI
and DLL. The add-on uses the installed ggml CUDA kernels. It explicitly enables
Flash Attention and direct convolution because its host build lacks the CUDA
architecture probe. It does not include SageAttention or the inpaint companion.

Select **Compare SDXL (one pair)** or plain CPP text generation. Keep tiled VAE
and UCache off. Use the same model, LoRAs, seed, prompt, sampler and resolution
with both launchers. Compare the sample time and the mean after step one.
`[CPP KV] Reused projections` counts K and V graph operations replaced with
saved tensors. Version 2 also reports tokens and reused projections per slot.
Slots follow arrival order. A standard 70-block SDXL UNet with two distinct
fixed contexts and 30 separate CFG passes per branch can reuse 4,060 projections
per slot after the initial pass. Skips report the token budget or slot limit.
Zero indicates no observed reuse. All denoising steps and both CFG branches
still run. Look for the `cuda-mmap-kv2` label in comparison logs.

The patch caches the projections of unchanged SDXL text embeddings only.
It compares shape and every byte and stores up to two contexts, with a combined
limit of 770 tokens including the batch dimension. It reuses the FP16 buffers
already prepared for Flash Attention. Manual attention keeps its original path.
For SDXL base the cached data can occupy about 245 MiB plus temporary allocations.
At 154 + 385 tokens the cached data alone uses about 171 MiB. This can slow
down a GPU under memory pressure. Dynamic LoRA adapters bypass the cache.
Merged LoRAs belong to the same model runner and can use it. Ending that
runner releases its device cache. Revert by restarting with `Start-CPP.bat`.

To rebuild, follow the Windows companion instructions below and add `--kv`
to `build_windows.py`. Copy the matching CPU ggml plugin next to the new
binaries to run `python tools/sd_cpp/check_kv.py path/to/forward-kv.exe`.
This test compares reduced random UNet outputs with caching off and on
using the same executable. Add `--benchmark` for four 30-step CPU runs
with the DPM++ 2M SDE Brownian tree sampler and 154/385-token contexts.
This synthetic test cannot predict CUDA speed or full SDXL output quality.

### Optional CUDA batched CFG experiment

Set `FOOOCUS_CPP_BATCH_CFG=1` before `Start-CPP.bat` for a separate
experiment with the same CUDA files.
Use a nonempty negative prompt, default VAE, Karras, CFG above 1 and
`dpmpp_2m_sde_gpu`, `dpmpp_2m` or `euler`. Keep UCache and tiled VAE off.
Other settings, image edits and Image Prompt follow the existing paths.
The benchmark label gains a `-batch` suffix. Look for `CFG tokens (+/-)`
and `Batched CFG: active` to confirm actual batching.

The DGL script repeats whole cross-attention sequences to their least common
multiple, preserving the pooled vectors. It uses the same limit as Fooocus's
`CONDCrossAttn.can_concat`. If either sequence needs more than four copies,
the lengths remain unchanged. For example, 154 and 231 tokens become two
sequences of 462 tokens. Batching uses more GPU memory and can change
details or take longer. Compare against `Start-CPP.bat` with a fixed seed,
identical settings and the same model and LoRAs.

Run `python tools/sd_cpp/check_cfg.py path/to/sd-cli.exe` to compare the
actual DGL output with native Fooocus for 36 pairs of CLIP sequence lengths.
This test runs on the CPU and needs no model weights.

### CUDA runtime

The starter exposes the local PyTorch DLL directory to child processes.
If the CUDA 12 libraries are missing or incompatible, extract the three
DLLs in the [matching runtime ZIP](https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1265-7138cbe/cudart-sd-bin-win-cu12-x64.zip)
beside `cuda-1265/sd-cli.exe`. Its SHA-256 is
`fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d`.
Keep those files separate from the Python installation. The NVIDIA display
driver must support CUDA 12. The launcher installs no software.

### Build the local packages

Both package builders accept the original Windows x64 ZIPs from the
[pinned release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1265-7138cbe).
The optional Vulkan inpaint companion retains its own verified build.
Choose new output filenames for standalone runtime packages.

```powershell
python tools/sd_cpp/package_windows.py sd-master-7138cbe-bin-win-cuda12-x64.zip CPP-CUDA12.zip
python tools/sd_cpp/package_windows.py sd-master-7138cbe-bin-win-vulkan-x64.zip CPP-Vulkan.zip --backend vulkan --inpaint SDXL-Test-Fooocus-Inpaint-CPP.zip
```

For offline working-tree updates put the original archives and the Vulkan
companion in `release/SDXL-Test` and run
`python -m tools.build_sync --runtime cuda --runtime vulkan`. Omit the
runtime options for a small code-only update. Add
`--test-runtime cuda --test-runtime vulkan` for the optional 1307 updates
when the original 1307 archives are present. All updates built together
share the same application sync ID.

## Portable defaults and sampler selection

The portable launchers use the Fooocus SDXL defaults for both
renderers. Speed runs 30 steps per image, with two 1152 × 896 images, CFG 4,
CLIP skip 2, Fooocus Enhance and Fooocus Sharp. The launcher enables Fooocus V2
and the 0.1 offset LoRA independently when their files are installed locally.
The native sharpness slider starts at 2 and has no effect in sd-cli.
The launcher writes its settings beside the BAT files and keeps
sampler and scheduler choices saved with **Set as default**. Use **Reset to
factory defaults** to restore `dpmpp_2m_sde_gpu` with Karras.

Enable **Advanced → Models → Model Settings → Generation backend** to switch in one session.
The CPP default maps to `dpm++2m_sde_bt` with Brownian tree noise. The pinned
build exposes 21 distinct sampling methods. The additional `ddim` entry follows
Fooocus's Euler path for unmasked images only. Use native Fooocus for masked
DDIM, UniPC or DPM++ 3M SDE. The comparison selector lists shared choices.
The UI remembers each renderer's last selection during the session.

`ddim_uniform` keeps Forward's established CPP schedule: it uses a floor stride
from timestep 1, reverses the values and truncates them to the requested steps
plus a final zero. For step counts that do not divide 1000, Classic's
`ddim_scheduler` while-loop can emit one additional sigma and a different last
nonzero timestep (for example 7 and 30 steps). This difference is covered by
regression tests and is intentionally left unchanged during maintenance; aligning
the two engines would change existing CPP images and needs a separate decision.

On an 8 GB card, close other Fooocus processes before testing. The console
reports free CUDA memory when available. Check the sd-cli device log separately
because Vulkan can select another adapter. Compare timings per image.

The `[sd-cli] Timings` line reports the CLI timers for prompt encoding,
sampling and VAE operations, when available. The final step estimate comes
from the CLI's iteration rate during sampling. The elapsed time shown in the
UI includes startup and can be affected by progress buffering. The phase
timers are also stored as `sd_cpp_*` stages under the overall `sd_cpp` time.
The first iteration can include loading weights. For reproducible tests,
keep the checkpoint, LoRAs, seed and resolution fixed across runs.

Refresh the browser after updating the portable files. The preceding UI
without the tiled VAE checkbox still works for generation with that option
off. Other unexpected input counts trigger a refresh message without
printing the submitted prompts or credentials.

For long VAE decode times, repeat a text-to-image run with the same seed
and **CPP tiled VAE** enabled under **Models**. This optional setting uses
640 × 640 tiles with 12.5% overlap on the CPP pass, including in Compare.
It can lower peak memory but may add work or change fine details and color.
The existing Input Image and upscale policies are unchanged.

## SDXL LoRAs

Under **Models**, select a compatible SDXL `.safetensors` LoRA, tick **Enable**
and set its weight. Include any trigger words required by the adapter. Fooocus
also resolves `<lora:folder/name:0.7>` on the first positive prompt line.
The portable starter reads configured `path_loras` directories and
`models/loras`. To override discovery, create `LoRA-Ordner.txt` beside
`run.bat` with one absolute LoRA directory per line and restart.

The renderer passes the selected files directly to sd-cli via
`--lora-model-dir` and relative paths in its temporary prompt. Keep LoRAs
used together on one drive. Comparison mode uses the same enabled files
and weights for both passes. A matching filename does not guarantee that
the adapter's architecture and layers are compatible with both engines.

## Image editing with stable-diffusion.cpp

Select **stable-diffusion.cpp** under Models. The comparison mode remains
limited to text-to-image with the built-in VAE. Use Standard guidance, no
refiner and a full SDXL base checkpoint. An optional standalone SDXL VAE
in the configured VAE folder must be a local `.safetensors` file.

- **Image Prompt** accepts one or several ImagePrompt and FaceSwap images
  with individual Stop At and Weight values. It runs the pinned sd-cli in
  [DGL mode](https://github.com/leejet/stable-diffusion.cpp/blob/999f489/docs/models/ip_adapter.md).
  It accepts an empty text prompt. Use the existing local files below.
  CPDS and mixing manually uploaded references with Inpaint or Vary/Upscale still
  need native Fooocus. A subsequent Enhance pass uses the generated image.
- **Inpaint and Outpaint** use the existing input tabs. White selects the area to
  change. Mask upload, expansion, erosion, inversion and additional prompts
  share the native input parser. The portable starter enables the companion
  described below when present. For manual launch, add
  `--sd-cpp-inpaint "C:\sd-cpp\fooocus-cli.exe"` alongside `--sd-cpp`.
  For outpainting, the companion path measures color changes along each edge
  at output resolution before applying the original soft mask. Brush selections
  are excluded from the color reference. When both crop dimensions are at least
  twice the diffusion size, the installed `fooocus_upscaler_s409985e5.bin` also
  processes the decoded crop. This can take extra time on CPU. Without that
  file the job uses Lanczos and displays a warning. No download is triggered.
  At a padded canvas area of at least 3072² pixels, single-axis extensions
  without brush selections use one full inpaint pass per side at strengths
  of 0.5 or higher. Each side sees an equally wide strip of original context.
  The mask is exactly half the working image, aligned to latent cells.
  For example, expanding a 4320 × 3240 image to the left and right gives two
  independent 896 × 1152 passes. Each uses the selected engine, step count
  and LoRAs. The second pass reloads the model and uses a position-derived
  seed. The two sides do not see the center or each other. Mixed axes and
  painted selections still use a shared crop.
- With only upstream sd-cli, the earlier masked diffusion experiment remains
  available. It approximates outpaint using reflection and overlapping regions,
  reduces full strength to 0.70 or 0.72, and skips style additions on empty
  prompts. Its warnings identify the inactive head and patch.
- **Variation** uses 0.5 for Subtle and 0.85 for Strong. Both respect the
  developer override. **Upscale** uses the local Fooocus upscaler when installed.
  Fast and large direct outputs require it and skip diffusion. For regular
  and tiled refinement a missing upscaler triggers a warning and Lanczos resize.
  Tiled Detail uses the Fooocus overlap, per-tile seeds and blend weights.
  Each tile loads the checkpoint in a separate process, which can be slow.
- **Enhance** supports generated images and uploads, successive tabs, separate
  objects, mask debugging, saving only the last enhancement and processing
  variations or upscale before or after segmentation. Use installed GroundingDINO,
  its cached BERT encoder and SAM weights, or an already running local SAM 3
  worker. No remote SAM 3 endpoint or automatic fallback is used by this path.
- **Lightning** and **Extreme Speed** use the corresponding local SDXL LoRAs.
  Fooocus V2 expansion uses the local Fooocus expansion files when present.
- CPP projects each denoised sampling step to RGB. The helper transfers
  previews through a private pipe. The CLI fallback reads numbered frames
  from a private temporary directory. The UI encodes RGB previews as lossless
  PNG at the original preview size. Slow clients may skip older frames. **Disable Preview**,
  **Black Out NSFW** and comparison mode suppress live previews.
  By default SDXL sends a projected preview every step at 1/8 width and height.
  Set `FOOOCUS_CPP_PREVIEW_INTERVAL=2` or `3` for fewer frames. Progress still
  updates every step. DGL scripts and the Fooocus edit companion keep interval 1.
- **stable-diffusion.cpp** and **Compare SDXL** both offer **CPP UCache**,
  off by default. It reuses model predictions during the middle 20–80% of
  sampling (threshold 0.25). This can save time and change details, even at
  the same seed. It applies to text to image with at least 12 steps, Input
  Image off and Enhance off. It leaves the step count and preview interval
  unchanged. Compare timings with the same model, seed, sampler and settings
  after a warm-up run. The performance log marks runs that requested caching
  with the `cpp_ucache_enabled` counter. Compare applies this option only
  to the CPP pass. Turn it off for an uncached baseline. The console reports
  how many steps UCache actually skipped when the runtime provides that count.
  Forward uses a conservative reuse threshold of 0.25 (upstream default 1.0)
  and limits reuse to the 20–80% window in both the CLI and the DLL.

### Image Prompt files

| Folder | File | Purpose |
|---|---|---|
| clip_vision | `clip_vision_vit_h.safetensors` or `clip_vision_h.safetensors` | CLIP Vision ViT-H for both modes |
| controlnet | `ip-adapter-plus_sdxl_vit-h.bin` | ImagePrompt |
| controlnet | `ip-adapter-plus-face_sdxl_vit-h.bin` | FaceSwap |
| controlnet | `detection_Resnet50_Final.pth` and `parsing_parsenet.pth` | Fooocus face alignment unless Skip Preprocessors is enabled |
| controlnet | `fooocus_ip_negative.safetensors` | Optional negative tokens. Without this file CPP encodes an empty vision input. |

Flat Plus adapters with the same stems and the `.safetensors` extension take
priority. The launcher prints the selected folders. For a nested Fooocus
`.bin`, each render creates one temporary flat copy per distinct adapter.
Allow free disk space for those copies. The private directory also holds
the resized reference PNGs and a DGL program. It is removed after rendering.
Nothing is downloaded. The vision input is 224 × 224. CPP uses its own
IP-Adapter attention weighting, so a native weight may need adjustment.
The DGL sampler uses the selected scheduler and a normalized training time
of `1 - Stop At` to determine the last active noise level.

For DGL workflows, Forward forwards only supported context options (`mmap`,
convolution, linear type, tensor rules, CFG batching and logging). Prompt,
sampler, attention and VAE settings remain embedded in the generated script;
they are not duplicated as conflicting CLI options. Status messages are derived
from the actual command, and requested options that are inactive for a workflow
are labeled as such. Same-format reference aliases such as
`clip_vision_h.safetensors` must pass the catalog SHA-256 check; legacy `.bin`
adapters remain a separate compatibility path.

Run `python tools/sd_cpp/check_ip_adapter.py path/to/sd-cli.exe` to validate
the single and combined reference programs and run a miniature adapter
projection. The test creates temporary random weights and needs no SDXL
checkpoint. It does not evaluate face likeness or image quality.

## Image editing audit against Fooocus 5ba643c

The comparison uses the pre-migration archive, principally
`modules/async_worker.py` (367–548, 740–980, 1232–1420, 1964–2127),
`modules/inpaint_worker.py`, `modules/core.py` (206–222), `modules/patch.py`
(109–118, 364–394), `modules/sample_hijack.py` and
`ldm_patched/modules/samplers.py` (701–708).

| Workflow | Original behavior | CPP test build |
|---|---|---|
| Inpaint / Outpaint | Mask crop, 30% edge padding for expansion, 1024 working size, iterative fill above 0.99 strength, 32 px soft edge | Same worker, with separate context crops for large single-axis extensions. Small crops can use Lanczos if the local upscaler is missing. Dimensions are aligned to 64. |
| Modify Content | Retain context and disable the initial latent | Start sampling from noise, retain the separate filled base for mask protection. |
| Improve Detail | No head or patch, normally 0.5 strength | Uses the same fresh context noise and output mask without loading parameterized weights. |
| Vary | Clamp working size to 1024–2048, strengths 0.5 and 0.85 | Matches the step budget and strengths, with alignment for sd-cli. |
| Fast / regular Upscale | Local ESRGAN, direct when fast or above 2800 shape ceil, otherwise tiled VAE with 0.382 strength | Same thresholds and direct behavior. Regular refinement allows the warned resize fallback above. |
| Tiled Detail | 0.28 strength, position seeds, overlap, frequency anchoring and blending | Shared tile functions. Each tile has its own CLI process, without native adaptive batch retries. |
| Enhance | Tab order, mask processing, optional separate objects, UOV before/after, prompts and final-only saving | Local SAM/SAM 3 use the companion for each mask. Standalone Enhance keeps the patch through the last step. Other detectors including clothing segmentation remain native. |
| Image Prompt / FaceSwap | CLIP Vision and IP-Adapter attention hooks, face crop for FaceSwap | SDXL Plus via DGL, original face crop, separate weights and stop times. Attention scaling differs. |
| PyraCanny / CPDS | Preprocessed edge or structure images, ControlNet weights and stop percentages | PyraCanny and prepared maps are available with CPP ControlNet. CPDS uses the native Fooocus path. |

For image-to-image generation, Fooocus takes the last N steps from a schedule of
`int(N / strength)` steps. The wrapper compensates for upstream sd-cli retaining
`floor(steps * strength) + 1`. Low strengths therefore take longer than in the
first CPP experiment. Solver implementations and random number generators differ.

### Local Fooocus companion

Use the standard four-channel SDXL base model. The default v2.6 engine reads
`fooocus_inpaint_head.pth` and `inpaint_v26.fooocus.patch` from the configured
inpaint directory. Missing files produce an explicit error. Engine None skips
both. The bridge opens the PyTorch archive with weights-only memory mapping and
writes only a checked offset index and the 57,600-byte head to the job directory.
The loader streams weight deltas as it reads the UNet. The masked image is
encoded separately with the selected area set to 0.5. The 5-channel head uses
replicated borders. Its 320 output channels are added after the first convolution,
before storing the skip connection. Each model evaluation receives newly noised
context. The clean protected latent is restored after prediction.

The default 80% switch uses the same checkpoint and user LoRAs without the
inpainting changes in the final phase. It can reload UNet weights and increase
peak RAM or VRAM. No merged checkpoint is written. Custom refiner schedules,
native ADM and adaptive guidance are outside this experiment. Compare the same
source, masks, seed, prompt and model on both renderers before judging seams.

### Build the Windows companion

Use LLVM-MinGW UCRT x86_64 (tested 20261202), Ninja 1.11.1, CMake 3.31.6 and
Git on PATH. Pass these local files to `tools/sd_cpp/build_windows.py` in order.

1. [stable-diffusion.cpp source](https://codeload.github.com/leejet/stable-diffusion.cpp/zip/999f489)
2. [Pinned ggml source](https://codeload.github.com/leejet/ggml/zip/5db9ef67837ac4595b7d1470ef8070bf6c69b0f3)
3. Original `Fooocus-Advanced-0.9.4-SDXL-Test-Windows-x64.zip`
4. A new short build directory such as `tmp/build1`

The script checks SHA-256 digests and applies `tools/sd_cpp/fooocus-inpaint.patch`.
Place the resulting `lib/fooocus-cli.exe` next to sd-cli.exe in the CPU or
Vulkan folder. Keep the corresponding existing ggml DLLs. The same executable loads
the CPU or Vulkan backend dynamically. The regular sd-cli remains available.
The portable launcher is maintained in `tools/sd_cpp/portable_start.py` and
installed as `test_cuda.py` or `test_vulkan.py` beside the BAT files.

To repeat the reduced SDXL test, use the existing Fooocus Python interpreter
and run `python tools/sd_cpp/check_inpaint.py path/to/fooocus-cli.exe path/to/inpaint_v26.fooocus.patch`.
The test uses the local archive's shapes to construct a small random UNet.
It checks the head against PyTorch, compares streamed deltas to a premerged
test model, and checks mask protection, LoRA application and the 80% switch.
The temporary test models are removed on exit. This test excludes CLIP, VAE
and full-size image quality.

## Current boundaries

Fooocus resolves styles, arrays,
wildcards and per-image seeds. Each CLI run uses temporary UTF-8 prompt files or a DGL script
and a private PNG output. Only decoded RGB pixels enter the normal filtering,
history and output flow. The renderer is recorded in history and exported
metadata. The CLI has its own sampler implementations. Fooocus-specific
sharpness, ADM and adaptive CFG do not apply. Progress
depends on the step counters emitted by the CLI. Stop and Skip terminate the
current child process. The timeout is 30 minutes per image. Stopping the first
pass cancels the pair. A failed second pass leaves the first image available.
Importing image metadata never selects an executable.

## Migration decisions

- Check repeated Fooocus → sd-cli → Fooocus transitions, cancellation, failure
  recovery, cold and warm timings and peak memory with real checkpoints before
  changing the default. Keep the native path for all existing advanced workflows.
- Check real inpaint edges, outpaint seams, LoRAs, VAE color and Enhance results
  on CPU and Vulkan with installed weights.
- Use native Fooocus for mixed Image Prompt edits, CPDS, regional
  boxes, SDXL refiners, non-SAM Enhance detectors, Hyper-SD, FreeU, DeepCache,
  ToMeSD and alternative guidance. The current CLI interface does not expose
  all the required conditioning, scheduling and model hooks.
