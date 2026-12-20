# Local Studio

Self-contained **100% local** image and video generation studio. No cloud APIs, no prompt filtering, no account required. Talks to **ComfyUI** or **Forge / Automatic1111** (usually via Stability Matrix).

## Paths (this PC)

| What | Where |
|------|-------|
| **App (fast disk)** | `D:\AI\caleb-pc\sites\local-studio` |
| **Outputs** | `G:\Generation\Local-Studio\output` |
| **Local URL** | http://127.0.0.1:8787 |
| **Tailnet** | https://calebscomputer.tailfdadcb.ts.net:8787 |

Do **not** run the app from `G:\Generation` — G: is for generated media only.

## Quick start

1. **Start your SD backend** in Stability Matrix:
   - ComfyUI → usually `http://127.0.0.1:8188`
   - Forge / A1111 → usually `http://127.0.0.1:7860`

2. **Launch Local Studio** (from this folder):

   **Windows:**
   ```powershell
   .\start.ps1
   ```

   **Linux / macOS:**
   ```bash
   ./start.sh
   ```

   Or double-click `start.bat` on Windows.

3. Open **http://127.0.0.1:8787** in your browser (opens automatically on Linux/macOS).

The UI auto-detects which backend is running. Use **Settings** to force a specific backend or change URLs.

## Modes

| Mode | Backend | What it does |
|------|---------|--------------|
| **Text → Image** | ComfyUI or Forge | Standard prompt-to-image. ComfyUI lists Z-Image Turbo diffusion models plus SDXL checkpoints |
| **Image → Image** | ComfyUI or Forge | Upload a source image; use **Similarity** to control how much stays the same |
| **Text → Video** | ComfyUI + Wan 2.2 (or SVD) | Generates a clip from your prompt with Wan 2.2 T2V |
| **Image → Video** | ComfyUI + Wan 2.2 (or SVD) | Animates your uploaded image with Wan 2.2 I2V |

### Similarity slider (image modes)

Higher similarity = output stays closer to your source image. Lower = more creative change. This maps to denoising strength under the hood.

### Keep face (image → image)

**Keep face** holds the source person while the prompt changes pose, clothing, scene, and weather. SDXL uses IP-Adapter FaceID. Z-Image Turbo uses ReActor to copy the source face onto the generated image, because FaceID cannot run on Z-Image. ComfyUI 0.49 does not ship FaceID or ReActor, so each path needs its own node pack and model files (see below). If those are missing, Local Studio says so and still generates with plain img2img. The Keep face hint names the model family and the missing files.

When Keep face is on and FaceID is available, denoise is at least `0.82` so the prompt can actually change the scene. FaceID reads the original upload (not the downscaled VAE copy), uses a stronger Plus V2 weight, then runs a low-denoise detail pass. Turn Keep face off to use the old Similarity-only behavior for small edits.

### Outfit, scene, and action (image → image)

Image → Image has optional **Outfit**, **Action**, and **Scene** fields. They are combined with the prompt box:

`action, wearing outfit, scene, prompt`

Leave any field blank to skip it. The prompt box still works on its own. These fields are composed for Z-Image Turbo img2img as well as SDXL.

### Z-Image Turbo

Z-Image Turbo is a diffusion model, not an SDXL checkpoint. Local Studio loads it with ComfyUI `UNETLoader`, the Qwen3 4B text encoder `qwen_3_4b.safetensors` through `CLIPLoader` type `lumina2`, and the Flux/Z-Image VAE `ae.safetensors`. The official graph also uses `ModelSamplingAuraFlow` shift 3, `EmptySD3LatentImage`, and `ConditioningZeroOut` for the unused negative conditioning.

When a Z-Image Turbo model is selected, Local Studio uses 8 steps (9 if you set 9), CFG 1, sampler `res_multistep`, and scheduler `simple`. SDXL defaults such as 30 steps and CFG 4 are not applied to Z-Image.

The default image model is `zImageTurboNSFW_71FP8.safetensors` when that file is visible to ComfyUI. If it is missing, Local Studio picks another Z-Image Turbo diffusion model, then the previous SDXL default.

Image → Image similarity still maps to denoise for Z-Image. **Keep face / FaceID stays available for SDXL checkpoints.** On Z-Image Turbo, Keep face runs the Z-Image img2img graph and then `ReActorFaceSwap`, using the original upload as the source face and the decoded result as the target. TextEncodeZImageOmni is not used: it is the Omni reference encoder, and Z-Image Turbo is a text-to-image checkpoint. If ReActor or `inswapper_128.onnx` is missing, the Keep face status names the file and folder, and the run is plain img2img.

The SD 1.5 checkpoints `realisticVisionV60B1_v60B1VAE.safetensors` and `cyberrealistic_final.safetensors` are hidden from the image model list. The files are not deleted. SDXL checkpoints `epicrealismXL_pureFix.safetensors` and `juggernautXL_ragnarokBy.safetensors` stay selectable so Keep face still has a model.

### NSFW LoRA (Z-Image)

The **NSFW** toggle is off by default. When it is on and the selected image model is Z-Image, Local Studio loads `NSFW_master_ZIT_000017532.safetensors` with `LoraLoaderModelOnly` at strength `0.8` for txt2img and img2img, including when Keep face is on. Put that file in ComfyUI `models/loras`, or in Stability Matrix `Data/Models/Lora` if that folder is visible to ComfyUI. When the toggle is off, the LoRA is not applied. Neither position filters or tones down the prompt or the result. If the file is missing, the status names it and generation continues without the LoRA. If the selected model is not Z-Image, the toggle stays inactive and generation is unchanged.

### Video setup (Stability Matrix)

1. Launch **ComfyUI** (not Forge) for video modes
2. Install the Wan 2.2 14B files already used on this PC:
   - `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` and `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` in `diffusion_models`
   - `wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors` and `wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors` in `diffusion_models`
   - `wan_2.1_vae.safetensors` in `vae` (Wan 2.2 14B uses the 2.1 VAE)
   - `umt5_xxl_fp8_e4m3fn_scaled.safetensors` in `text_encoders`
   - Optional LightX2V 4-step LoRAs in `loras` (used automatically when both high- and low-noise files are present)
3. CLIP vision is not required for Wan 2.2 14B. SVD still works if an SVD checkpoint such as `svd_xt` is installed.
4. In Local Studio Settings, set backend to **ComfyUI** (or auto-detect)

On a 12 GB GPU the Wan workflow keeps the text encoder on CPU, uses the 4-step LoRAs when they are installed, and caps size near 832×480.

## Features

- **Single generate** — one click with full control over steps, CFG, sampler, scheduler, size, seed, model
- **Batch queue** — run many generations with:
  - Batch count (1–100)
  - Images per pass (batch size)
  - Seed modes: increment, fixed, or random per batch
  - Prompt variations (one per line, appended or standalone)
- **Character profiles** — save reusable character definitions (hair, eyes, style, outfit, seed) for consistent generations across sessions
- **Local AI prompt assistant** — enhance prompts, generate scene ideas, and write negative prompts via **Ollama** or any OpenAI-compatible local API (no cloud, no filtering)
- **Quality presets** — one-click photorealistic, cinematic, portrait, fashion, anime, and artistic settings
- **Generation history** — every run is logged with prompt, seed, and settings; reuse any past generation in one click
- **Video presets** — subtle, balanced, dynamic, and cinematic clip presets for video
- **Toast notifications** — clean feedback instead of popup alerts
- **Keyboard shortcut** — `Ctrl+Enter` to generate
- **Auto-save** — PNGs written to `G:\Generation\Local-Studio\output` on this PC (toggle in Settings; override with `LOCAL_STUDIO_OUTPUT_DIR`)
- **Uncensored** — prompts pass through unchanged to your local model

## Requirements

- Python 3.10+
- A local Stable Diffusion install (ComfyUI or A1111/Forge)
- A checkpoint model, or a Z-Image Turbo diffusion model plus `qwen_3_4b.safetensors` and `ae.safetensors`

## Folder layout

```
Local-Studio/
  start.ps1 / start.bat / start.sh   # launch scripts
  requirements.txt
  server/                 # FastAPI backend + queue
  web/                    # frontend UI
  output/                 # saved images (created on first run)
  profiles.json           # character profiles (created on first use)
```

## FaceID install (ComfyUI + Stability Matrix)

ComfyUI **0.49.0** includes CLIP Vision, unCLIP, and experimental PhotoMaker nodes. It does **not** include IP-Adapter, FaceID, InstantID, PuLID, or ReActor. PhotoMaker still needs a PhotoMaker model and a `photomaker` trigger word, and it is weaker for photoreal identity. InstantID locks pose with face keypoints, which fights clothing/pose/scene changes. Local Studio therefore uses **IP-Adapter FaceID Plus V2** for SDXL.

Install on the PC, then restart ComfyUI:

1. Custom nodes: clone [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) into  
   `Data/Packages/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus`
2. In the ComfyUI Python environment, install InsightFace:  
   `insightface` and `onnxruntime` (or `onnxruntime-gpu`)
3. Put these files in the Stability Matrix shared folders (ComfyUI Configuration sharing maps them automatically):

| File | Stability Matrix folder | Direct ComfyUI folder if sharing is off |
|------|-------------------------|------------------------------------------|
| `ip-adapter-faceid-plusv2_sdxl.bin` | `Data/Models/IpAdapter` | `Data/Packages/ComfyUI/models/ipadapter` |
| `ip-adapter-faceid-plusv2_sdxl_lora.safetensors` | `Data/Models/Lora` | `Data/Packages/ComfyUI/models/loras` |
| `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | `Data/Models/ClipVision` | `Data/Packages/ComfyUI/models/clip_vision` |
| InsightFace `buffalo_l` | not a shared Stability Matrix category | `Data/Packages/ComfyUI/models/insightface/models/buffalo_l` |

Downloads: [IP-Adapter FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) and [CLIP-ViT-H](https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors) (rename the CLIP file as above). Keep the FaceID filenames exact so the Unified Loader can find them.

If Plus V2 files are absent but `ip-adapter-faceid_sdxl.bin` and `ip-adapter-faceid_sdxl_lora.safetensors` are present, Local Studio uses base FaceID instead.

### Z-Image Turbo Keep face

SDXL FaceID weights do not apply to the Z-Image diffusion model. Local Studio uses the uncensored ReActor face swap after the Z-Image img2img pass. Do not install the GitHub `ComfyUI-ReActor` build; that build adds a content filter. Use the Codeberg node, which does not.

1. Clone [comfyui-reactor-node](https://codeberg.org/Gourieff/comfyui-reactor-node) into `Data/Packages/ComfyUI/custom_nodes/comfyui-reactor-node` and run its install script, then restart ComfyUI.
2. Put these files in the ComfyUI model folders:

| File | Download | Folder |
|------|----------|--------|
| `inswapper_128.onnx` | https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx | `Data/Packages/ComfyUI/models/insightface` |
| InsightFace `buffalo_l` | https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip | Unzip into `Data/Packages/ComfyUI/models/insightface/models/buffalo_l` |

No extra face-restore model is required. Similarity still controls denoise. The swap copies the source face onto the finished image.

### SD 1.5 checkpoints such as Realistic Vision

`realisticVisionV60B1_v60B1VAE.safetensors` is **SD 1.5**, not SDXL. Keep face then needs the SD 1.5 FaceID files. SDXL FaceID files are not used for SD 1.5, and ComfyUI reports `IPAdapter model not found` if Local Studio asks FaceID to run without the matching files.

These SD 1.5 files are **not** assumed to be installed:

| File | Stability Matrix folder | Direct ComfyUI folder if sharing is off |
|------|-------------------------|------------------------------------------|
| `ip-adapter-faceid-plusv2_sd15.bin` | `Data/Models/IpAdapter` | `Data/Packages/ComfyUI/models/ipadapter` |
| `ip-adapter-faceid-plusv2_sd15_lora.safetensors` | `Data/Models/Lora` | `Data/Packages/ComfyUI/models/loras` |
| `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | `Data/Models/ClipVision` | `Data/Packages/ComfyUI/models/clip_vision` |
| InsightFace `buffalo_l` | not a shared Stability Matrix category | `Data/Packages/ComfyUI/models/insightface/models/buffalo_l` |

Downloads: [IP-Adapter FaceID](https://huggingface.co/h94/IP-Adapter-FaceID). Until those SD 1.5 files are installed, Keep face stays on plain img2img for Realistic Vision and other SD 1.5 checkpoints.

## Stability Matrix tips

1. Open Stability Matrix and launch **ComfyUI** or **SD WebUI Forge**.
2. Wait until the backend shows as running (green).
3. Then start Local Studio.
4. Pick your checkpoint in the left panel once connected.

For uncensored results, use an uncensored checkpoint in Stability Matrix (e.g. realistic or anime models without safety filters). Local Studio does not add any safety layer.

## Character profiles

Create characters in the left sidebar (**+ New**) or use **Quick start** templates. Each profile stores appearance, scenes, reference image, and generation defaults.

### Power features
- **Reference image** — upload a face/body reference for img2img consistency across scenes
- **Batch scenes** — one click queues every saved scene for the active character
- **Scene chips** — click saved scenes to instantly fill the prompt
- **Social sizes** — X, Instagram, TikTok, portrait HD presets in one click
- **Gallery actions** — save any output as character reference or thumbnail
- **Templates** — Fitness, Glamour Editorial, Girl Next Door starters

Select a character → **Apply** → **Batch scenes** to generate a full content set.

## Local AI prompt assistant

Local Studio can call a **local LLM** to enhance your prompts — entirely on your machine, no cloud APIs.

### Setup (Ollama — recommended)

1. Install [Ollama](https://ollama.com)
2. Pull a model: `ollama pull llama3.2` (or `mistral`, `dolphin-mixtral`, etc.)
3. Open **Settings → Local AI Assistant** and confirm URL `http://127.0.0.1:11434`

### What it does

| Button | Action |
|--------|--------|
| **Enhance prompt** | Expands your prompt with lighting, composition, quality tags |
| **Scene ideas** | Generates clickable scene/setting suggestions for the active character |
| **Better negative** | Writes a tailored negative prompt |
| **Apply** | Copies the assistant output into your prompt fields |

The assistant uses whatever local model you choose — including uncensored models — with no content filtering from Local Studio.

## Quality presets

Click a preset chip above the prompt (Photorealistic, Cinematic, Portrait, Fashion, Anime, Artistic) to apply optimized steps, CFG, sampler, and prompt suffixes in one click.

## Transferring this project

Clone or copy this repository to another machine. Run `start.ps1` or `start.bat` after Python is installed.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| "No backend found" | Start ComfyUI or Forge in Stability Matrix first |
| Wrong port | Settings → set ComfyUI / A1111 URL |
| Slow first image | Model loading; normal on first run |
| ComfyUI timeout | Check ComfyUI console for workflow errors; ensure a checkpoint exists |

## API (optional)

- `GET /api/backend` — connection status, models, samplers
- `POST /api/generate` — single image
- `POST /api/batch` — queue batch jobs
- `GET /api/queue` — queue status and results
- `GET /api/profiles` — list character profiles
- `POST /api/profiles` — create profile
- `PUT /api/profiles/{id}` — update profile
- `DELETE /api/profiles/{id}` — delete profile
- `GET /api/presets` — quality preset list
- `POST /api/assistant/enhance` — run local LLM prompt assistant
- `GET /api/assistant/status` — check Ollama/API connectivity
