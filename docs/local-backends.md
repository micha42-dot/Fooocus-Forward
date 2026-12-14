# Local SDXL backend experiment

`run.bat` starts classic Fooocus. The Windows CPP starter selects CUDA by default.
Starting without `--sd-cpp`
keeps the existing model preload and hides the selector. The runtime ZIPs reuse the existing Python
installation and model folders.

## Check a local executable

Use the [tested upstream release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1243-999f489)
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

3. Under **Models → Generation backend**, choose **Compare SDXL (one pair)**.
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
| CUDA 12 (default) | `Start-CPP.bat` or `Start-CUDA.bat` | `cuda/` | `Test-Konfiguration-CUDA.txt` |
| Vulkan (optional) | `Start-Vulkan.bat` | `vulkan/` | `Test-Konfiguration.txt` |

Both starters open **stable-diffusion.cpp** directly. Under **Advanced → Models**,
switch to **Fooocus** or **Compare SDXL (one pair)** as needed. Keep both
runtime folders separate. The optional Vulkan build with `fooocus-cli.exe`
supports the custom inpaint head and patch. The CUDA package uses upstream
masked diffusion for these edits.

Run `Start-CPP.bat --check` or `Start-Vulkan.bat --check` from a terminal for
a device probe without loading models. The CUDA launcher checks for a CUDA
device in both PyTorch and sd-cli before opening the UI. A failed CUDA probe
stops startup. Check for `[CUDA] sd-cli: CUDA0` and the GPU name.

### Reuse a loaded model

For ordinary text-to-image jobs, Forward can keep one local CPP process and
its model context alive between images. The helper uses the shared library
from build `999f489` beside `sd-cli`. It receives prompts and returns RGB
pixels and previews through private pipes. No extra Python installation or
network service is needed. If the library is missing or incompatible, Forward
uses the CLI.

To check reuse, select **stable-diffusion.cpp**, turn off UCache and tiled
VAE and generate two images in one click. Look for `[CPP] Reusing model context.`
on the second image. Prompt, seed and sampler settings are sent for each
image. Changing the checkpoint, VAE or LoRAs reloads the context. The process
exits after 60 idle seconds, on cancellation or before a different backend
needs the GPU. GPU prompt expansion may also release it between clicks.

Comparison runs always use the CLI for a cold start. Edits, Enhance, safety
filtering and special CLI modes also use the existing paths. To measure a
series without reuse, set `FOOOCUS_CPP_REUSE=0` before launching Forward.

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
by default, or `cuda/native` and `cuda/cpp` with the switch. Edits and Image
Prompt keep their previous loading paths.

For a separate CUDA convolution test, run `Start-CPP.bat --conv-off`. This
sets `--conv-direct auto,diffusion=off` for standard text-to-image jobs.
It selects the im2col path for the UNet and leaves VAE and attention settings
alone. Memory use, speed and numerical results can vary. Compare the
`cuda-mmap-conv-off` run against plain `Start-CPP.bat`, keeping the seed,
prompts, LoRAs, sampler, steps and resolution fixed. Leave UCache and tiled
VAE off. The console estimates average step time after the first step from
the CLI sampling timer and its first iteration rate. Check total time too.

### Optional CUDA batched CFG experiment

Use `Start-CPP-Batch.bat` for a separate experiment with the same CUDA files.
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
DLLs in the [matching runtime ZIP](https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1243-999f489/cudart-sd-bin-win-cu12-x64.zip)
beside `cuda/sd-cli.exe`. Its SHA-256 is
`fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d`.
Keep those files separate from the Python installation. The NVIDIA display
driver must support CUDA 12. The launcher installs no software.

### Build the local packages

The default build takes the CUDA 12 archive from the
[pinned release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1243-999f489)
or the previously verified `SDXL-Test-CPP-CUDA12-999f489.zip`.
The Vulkan build reuses only the Vulkan runtime from the original local
test ZIP and optionally the verified inpaint companion. The script checks
SHA-256 digests and includes the CLI, its DLLs and license files. Choose
new output filenames.

```powershell
python tools/sd_cpp/package_windows.py sd-master-999f489-bin-win-cuda12-x64.zip CPP-CUDA12.zip
python tools/sd_cpp/package_windows.py Fooocus-Advanced-0.9.4-SDXL-Test-Windows-x64.zip CPP-Vulkan.zip --backend vulkan --inpaint SDXL-Test-Fooocus-Inpaint-CPP.zip
```

## Portable defaults and sampler selection

The portable launchers use the Fooocus SDXL defaults for both
renderers. Speed runs 30 steps per image, with two 1152 × 896 images, CFG 4,
CLIP skip 2, Fooocus Enhance and Fooocus Sharp. The launcher enables Fooocus V2
and the 0.1 offset LoRA independently when their files are installed locally.
The native sharpness slider starts at 2 and has no effect in sd-cli.
The launcher writes its settings beside the BAT files and keeps
sampler and scheduler choices saved with **Set as default**. Use **Reset to
factory defaults** to restore `dpmpp_2m_sde_gpu` with Karras.

Enable **Advanced → Models → Generation backend** to switch in one session.
The CPP default maps to `dpm++2m_sde_bt` with Brownian tree noise. The pinned
build exposes 21 distinct sampling methods. The additional `ddim` entry follows
Fooocus's Euler path for unmasked images only. Use native Fooocus for masked
DDIM, UniPC or DPM++ 3M SDE. The comparison selector lists shared choices.
The UI remembers each renderer's last selection during the session.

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
  PyraCanny, CPDS and mixing references with Inpaint or Vary/Upscale still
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
- The CLI projects each denoised sampling step to RGB. These small previews
  have less detail than the native Fooocus preview decoder. The worker reads
  numbered frames from a private temporary directory, including the last
  frames on exit. Slow clients may skip older frames. **Disable Preview**,
  **Black Out NSFW** and comparison mode suppress live previews.
- **stable-diffusion.cpp** and **Compare SDXL** both offer **CPP UCache**,
  off by default. It reuses model predictions during the middle 20–80% of
  sampling (threshold 0.25). This can save time and change details, even at
  the same seed. It applies to text to image with at least 12 steps, Input
  Image off and Enhance off. It leaves the step count and preview interval
  unchanged. Compare timings with the same model, seed, sampler and settings
  after a warm-up run. The performance log marks runs that requested caching
  with the `cpp_ucache_enabled` counter. Compare applies this option only
  to the CPP pass. Turn it off for an uncached baseline. The console reports
  how many steps UCache actually skipped when the CLI provides that count.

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
| PyraCanny / CPDS | Preprocessed edge or structure images, ControlNet weights and stop percentages | Native only. No silent substitution. |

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
- Keep other model families on hold while SDXL features are being ported.
  Check real inpaint edges, outpaint seams, LoRAs, VAE color and Enhance results
  on CPU and Vulkan with installed weights.
- Use native Fooocus for mixed Image Prompt edits, PyraCanny, CPDS, regional
  boxes, refiner switches, non-SAM Enhance detectors, Hyper-SD, FreeU, DeepCache,
  ToMeSD and alternative guidance. The current CLI interface does not expose
  all the required conditioning, scheduling and model hooks.
