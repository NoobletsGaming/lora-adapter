# Strawberry Hollow local art pipeline

*A LoRA-first implementation guide for Gemini CLI · 7 December 2026*

Train **Strawberry Hollow v1** on approved project art using **FLUX.2 [klein] Base 4B** and **Ostris AI Toolkit**. Generate with the resulting adapter on **FLUX.2 [klein] 4B distilled** in ComfyUI. Use Modly to bring approved image references into the existing image-to-3D workflow. Keep one plain Klein render as a setup check and use the same checkpoint without the adapter as the benchmark control. The earlier community-model shortlist is available in the appendix.

An adapter, or LoRA, is a small set of learned changes applied to a pretrained model. The base already understands what a foxglove or a lantern is. The Strawberry Hollow adapter should learn how the project interprets those subjects across categories, especially its rounded modeling, pastel color, tactile surfaces and selective microdetail. Keep the adapter as a separate `strawberry-hollow-v1.safetensors` file so you can switch it off, test strengths, and roll back by changing one workflow setting.

**Starting machine.** The existing plan assumed Windows, an RTX 4070 Ti SUPER with 16 GB VRAM and 64 GB system RAM. The GPU and memory class were confirmed on the Windows host. Training, model downloads and Modly integration were researched for this guide and still need to be run with the project assets. The settings below are starting values to calibrate through the first run.

## Contents

- [1. Start in Gemini CLI](#1-start-in-gemini-cli)
- [2. Define the look](#2-define-the-look)
- [3. Prepare dataset v1](#3-prepare-dataset-v1)
- [4. Install and train locally](#4-install-and-train-locally)
- [5. Load the adapter in ComfyUI](#5-load-the-adapter-in-comfyui)
- [6. Benchmark the adapter](#6-benchmark-the-adapter)
- [7. Prompts and reference images](#7-prompts-and-reference-images)
- [8. Connect Modly and check the GLB handoff](#8-connect-modly-and-check-the-glb-handoff)
- [9. Grow the dataset without losing the style](#9-grow-the-dataset-without-losing-the-style)
- [10. Track rights and licensing](#10-track-rights-and-licensing)
- [11. Implementation phases](#11-implementation-phases)
- [Appendix. Earlier model shortlist](#appendix-earlier-model-shortlist)

## 1. Start in Gemini CLI

Save this file as `strawberry-hollow-lora-guide.md` in the Strawberry Hollow project folder. Open Gemini CLI from that folder and pass the file with an `@` mention as shown below. Supplying it explicitly is convenient for implementation discussions. For durable project instructions, put only a few standing rules in `GEMINI.md` and optionally import the guide with `@./strawberry-hollow-lora-guide.md`. Gemini CLI sends included context to its model service. Keep the CLI context to the guide, approved text and non-sensitive diagnostic summaries if the art and weights should stay on your PC. The image generation and training described here can run locally. [Gemini CLI file inclusion](https://geminicli.com/docs/cli/tutorials/file-management/) · [Project context and imports](https://geminicli.com/docs/cli/gemini-md/)

```text
@./strawberry-hollow-lora-guide.md

Help me train Strawberry Hollow's own style LoRA first. Use FLUX.2 Klein Base
4B in AI Toolkit and plan for an RTX 4070 Ti SUPER with 16 GB VRAM and 64 GB RAM.
Start by checking the local tool versions and free disk space. Help me identify
project-owned candidate renders using paths and filenames first. Propose a small
training set, a frozen holdout by asset family, and a smoke-test job for the
installed version of AI Toolkit. Keep artwork and weights local. Ask before
using any hosted service or sending project imagery to Gemini.
```

Useful follow-ups as the work progresses:

- “I have an approved list of asset IDs and image dimensions. Make a family-level train/holdout split, flag obvious coverage gaps, and show the list for review before copying files.”
- “Here are my AI Toolkit commit and sanitized logs. Identify whether memory ran out during loading, caching, training or sample generation. Suggest the smallest change to try and tell me what to measure.”
- “Compare these benchmark scores for adapters from steps 500, 750, 1,000 and 1,250. Help me choose a checkpoint and a strength using the release criteria in the guide.”
- “Inspect this exported API workflow. Identify the positive prompt, seed, model, LoRA and Save Image nodes. Check whether Modly can trace the positive path before proposing any graph edits.”
- “Use this rejection log to suggest targeted additions for v1.1. Keep the frozen holdout unchanged and tell me which art should be rendered by hand.”

## 2. Define the look

| Dimension | What good looks like | What to reject |
| --- | --- | --- |
| Silhouette | Legible at game size. Thick curled leaves, plump petals, curved stems and soft, generous contours. The view makes major shapes easy to separate. | Paper-thin foliage, featureless blobs, floating fragments, stacked shapes that hide important structure. |
| Palette | Dusty rose, sage, lavender, cream and honey, with subject-specific accents and enough tonal separation to read clearly. Sample actual swatches from the approved project art. | Candy saturation, muddy shadows or every material tinted the same pink. |
| Materials | Satin-matte surfaces with a clay or porcelain softness and a believable organic response. Subtle seams, weave, pores and veins appropriate to the material. | Glossy plastic, metallic leaves, grain uniformly sprayed over everything. |
| Microdetail | Delicate branching veins, a little pollen near a throat, grain following the direction of bark. Texture serves the major form. | Heavy cracks, noisy flecks, excessive sharpening or photographic clutter. |
| Scale | Ordinary woodland objects feel large in Chibi's miniature world. Express scale through leaf thickness, material cues and prop proportions. Add Chibi only when the brief calls for a character or comparison. | Extra figures, diorama ground, decorative plinths and scenery in a single-asset reference. |
| Capture | One complete subject, usually a clean three-quarter view, sharp across its depth, with simple lighting and a neutral matte background. | Heavy shadows, blur, text, watermarks, cut edges and high-contrast scenery. |

Review at three sizes. At thumbnail size the outline should read. At a likely game-camera scale the materials should stay distinct. At full resolution the small detail should follow the form. Grade against a contact sheet of approved Strawberry Hollow art instead of treating words like “cozy” as a visual standard.

## 3. Prepare dataset v1

### Pick your anchors

Start with **20–35 independent training images** that already look like the game, plus **6–10 held-out asset families** if the library supports it. A family is a design and its close relatives, such as the same foxglove mesh in different cameras, recolors, crops and retouches. Split by family before resizing, augmenting or selecting favorites. If only about 15 suitable independent training images exist, use them and narrow the pilot to the strongest categories. The earlier 40–80 range is a useful later target once the library has enough independent approved examples. Black Forest Labs' 4B walkthrough uses 15–40 style images and describes composition and subject variety. [4B LoRA walkthrough](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora)

A plausible 30-image first set is eight botanicals, five fungi, four terrain props, five crafted props, four architecture pieces and four creatures. This is a coverage check. Keep the actual mix grounded in the strength of the library. If creatures lack strong examples, let plants and objects carry v1 and document the gap for the next release. A turntable's twenty frames offer less subject coverage than twenty genuinely different designs.

| Source | Use in v1 |
| --- | --- |
| Original Strawberry Hollow concept art and renders with clear rights | Strongest anchors when they match the target style and output type. |
| Fresh renders from your own approved meshes | Fill missing angles and underrepresented subject categories. Group every variant of the same mesh together. |
| In-game screenshots | Valuable for art review. Use as training images only when they match the intended asset framing and have a clean, rights-cleared source. |
| Existing generated concepts | Keep in a candidate pool while you establish a clean first baseline. Consider additions after v1 through Section 9. |
| Third-party galleries and model example images | Use to discuss broad ideas. Admit to training only if documented rights cover that use and the art specifically serves the project. |

### Standardize the inputs

1. Preserve untouched originals and store normalized training copies. Use clean RGB PNG or high-quality JPEG. Composite transparent sources against a deliberate, modestly varied neutral background so their edges survive training. Keep source alpha separately for later mesh work.
2. Aim for originals of at least 1,024 px on the long edge when available. Give the whole subject breathing room. Preserve meaningful aspect ratios for tall flowers and wide benches. Let the trainer bucket compatible aspect ratios and inspect previews for cropped silhouettes. A training resolution setting is a target, and bucket sizes can vary with aspect ratio.
3. Use a few compatible backdrop tones and views. Caption angle, framing or background when you want those details controllable. Keep background noise and watermarking out of the dataset.
4. Start with no automatic crops, recolors or flips. Crops can cut off petals and stems. Flips can undermine intentional asymmetry. If you add augmentation later, every derivative inherits its family's split.
5. Keep a manifest outside the trainer's image folder. At minimum record `image_id`, `family_id`, `category`, `split`, `source_type`, `source_path_or_url`, `creator_or_owner`, `rights_status`, `rights_evidence`, `review_status`, `parent_id`, `sha256` and `notes`. For generated inputs record model, adapter, prompt, seed and input-reference IDs in the manifest or link to a generation record.

Example layout to adapt to the project's existing folders:

```text
strawberry-hollow/
  strawberry-hollow-lora-guide.md
  art-pipeline/
    originals/
    references/approved/
    datasets/v1/manifest.csv
    datasets/v1/train/plant-foxglove-001.png
    datasets/v1/train/plant-foxglove-001.txt
    datasets/v1/holdout/
    candidates/
    benchmarks/prompts.csv
    benchmarks/results.csv
    workflows/ui/
    workflows/api/
    runs/
    releases/
```

Point the trainer at the **train** folder itself. Keep the holdout and candidate folders out of the training folder tree. Keep large model weights, training caches and confidential art in the project's intended private storage. Keep small configs, manifests and workflow exports versioned where suitable.

### Write captions

Use `strawberryhollow` consistently as the trigger. Save one UTF-8 `.txt` caption alongside each training image with the same filename stem. Name the object and its visible variations, count, angle, and other properties you want to control independently. Let recurring style traits become associated with the trigger. Colors tied to a specific subject can be captioned if you want them editable. Sample several processed captions after ingest to make sure the trigger appears once, especially if you also enable trainer-side insertion. [BFL caption guidance](https://docs.bfl.ai/flux_2/flux2_klein_training)

```text
strawberryhollow. A foxglove stem with five hanging pink bells and four broad green leaves, shown from a three-quarter front view against a warm gray background.
```

```text
strawberryhollow. A low woodland bench with a curved wooden seat, two root-shaped supports and a small acorn-shaped peg at each end, shown from a three-quarter view.
```

```text
strawberryhollow. Two mushrooms on a small connected patch of moss, one tall ivory stem with a lavender cap and one shorter bud, shown from the front at a slight downward angle.
```

Training previews can use similar descriptions, but use separate subjects and prompts for release scoring. Prepare the holdout contact sheet and prompt list now so later candidates cannot influence what you measure.

## 4. Install and train locally

### Set up the trainer

Use a different installation from ComfyUI so each tool can manage its own Python and PyTorch dependencies. Check the NVIDIA driver works and that the intended drive has space for both sets of model files, Hugging Face caches, sample renders and checkpoints. **50 GB free** is a planning buffer if starting from scratch. Check the actual download totals, especially if the Hugging Face cache lands on a different drive. Record the installation path, GPU driver, AI Toolkit commit, model revision and dependency versions in the run notes.

If AI Toolkit is already installed, check whether its model selector includes **FLUX.2 Klein Base 4B**. For a fresh Windows installation, the current upstream README provides an experimental manager with a Windows launcher. Run this from the parent directory where you want AI Toolkit installed. The README also gives manual setup guidance. Check the commit again after the first manager launch, since the manager can update the repo. [AI Toolkit install instructions](https://github.com/ostris/ai-toolkit) · [AI Toolkit model registry](https://github.com/ostris/ai-toolkit/blob/main/toolkit/models/registry.py)

```powershell
nvidia-smi
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Free
git clone https://github.com/ostris/ai-toolkit.git
Set-Location .\ai-toolkit
.\run_windows.bat
```

Open the trainer at `http://localhost:8675` if the launcher reports that address. Use the local Web UI to create a new LoRA job. Select `black-forest-labs/FLUX.2-klein-base-4B` or its matching preset. The current architecture identifier is `flux2_klein_4b`. Let the installed preset populate the model and sampling fields. Verify the exact model ID in the saved job before running. This is the trainer's full upstream model repository. The separately packaged ComfyUI FP8 file belongs in the inference setup. [4B Base model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [AI Toolkit model registry](https://github.com/ostris/ai-toolkit/blob/main/toolkit/models/registry.py)

### Run a small end-to-end job

Copy 8–12 representative project images **from the training split** and their captions to a temporary smoke-test folder. Include one troublesome shape such as a tall plant. Run 30–50 optimizer steps at a 512 training target, with batch size 1. Save a checkpoint by the end of the job. If sampling is enabled, use one small preview. The smoke test passes when image/caption loading, model loading, forward and backward passes, checkpoint saving, and a ComfyUI render with the checkpoint all succeed. Expect little visual change from such a short run. A short run that saves but cannot be opened is a setup issue worth fixing before training v1.

### Set up the first style run

| Setting | Recommended first pass on this PC |
| --- | --- |
| Training architecture | FLUX.2 Klein Base 4B, standard style LoRA, transformer target. Use the Klein 4B job preset. |
| Dataset | The frozen v1 training folder only. Use same-stem `.txt` captions. Keep flips and caption dropout off for the first run. |
| Trigger | `strawberryhollow` in the config and in the effective training captions. |
| Resolution | Smoke test at 512. Start the real run with a single 768 target if memory is tight. If a short representative 1,024 run passes with headroom, use a single 1,024 target for v1 to give small details more signal. Set preview resolution separately. |
| Adapter rank and alpha | Linear rank 32 and linear alpha 32. Keep the preset's other target settings. Consider 16/16 in a separate run if you need a smaller adapter or additional headroom. |
| Batch | 1 image per microbatch, accumulation 1 initially. |
| Learning rate and optimizer | `0.0001` with the preset's compatible optimizer. `adamw8bit` is the upstream recipe's choice if supported by the installed environment. Record any fallback. |
| Duration | Start with a budget of 1,500 optimizer steps for the proposed set. Save and inspect every 250. Compare from 500 onward. Extend toward 1,800–2,000 only when improvement holds up on fixed unseen prompts. |
| Memory | Quantize the frozen model and/or text encoder using the Klein preset's supported options. Enable gradient checkpointing where offered. Use supported latent caching and text embedding caching if the encoder is frozen and the preset permits it. Add CPU layer offloading only if needed, and measure the slowdown. |
| Preview | Start with 2–3 short prompts and fixed seeds at 512 or 768. Disable in-trainer previews temporarily if only sampling fails, then render saved checkpoints separately. |
| Output | Save `.safetensors`, keep the early and middle checkpoints for comparison, and retain the job config. Save state required for resume if your trainer offers it and you intend to resume. |

The upstream training overview lists 12 GB VRAM as a minimum for the 4B Base and suggests 512 px for initial iterations. The 4B walkthrough demonstrates its recipe with a 24 GB card. Those are different setups. The 16 GB machine is a credible local starting point, with actual fit determined by resolution, offload, cache and preview choices. The earlier 1,024/rank 32/batch 1/2,000-step recipe remains a useful tuning direction. Use the small pilot to determine which parts fit before committing the whole run. [BFL hardware and training guidance](https://docs.bfl.ai/flux_2/flux2_klein_training) · [BFL style configuration example](https://docs.bfl.ai/flux_2/flux2_klein_training_example) · [4B example and checkpoint selection](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora)

For command-line use, take the complete job YAML from the installed trainer's UI or corresponding preset, review it and save it under a versioned filename. Verify the dataset and output paths, model ID and listed fields before calling `python run.py <job.yaml>` from the AI Toolkit directory using its own environment. Use absolute paths for data and outputs. In YAML, forward-slash Windows paths or single-quoted paths avoid accidental backslash escapes. This avoids copying a Linux 9B example with defaults that vary across trainer releases. [AI Toolkit CLI and resume behavior](https://github.com/ostris/ai-toolkit) · [AI Toolkit configuration fields](https://github.com/ostris/ai-toolkit/blob/main/toolkit/config_modules.py)

The job export is also a convenient place for Gemini to propose a small, reviewable change. Cross-check the relevant fields against the generated preset rather than building a full YAML file from memory.

| Job section | Fields to inspect in the export |
| --- | --- |
| Job identity and output | `config.name`, the process's `training_folder` and `trigger_word`. Use a new name for each comparison. |
| Model | `model.name_or_path`, `model.arch`, and any preset-supported `quantize`, `quantize_te` or offload fields. Keep the preset's architecture and sampling machinery. |
| Adapter and optimizer | `network.linear`, `network.linear_alpha`, `train.batch_size`, `train.lr` and `train.steps`. Check the run summary for the effective values. |
| Data and saves | The training dataset's `folder_path`, `caption_ext` and `resolution`, plus `save.save_every`. Verify the dataset root and keep earlier checkpoints long enough to compare. |

When v1 wins, copy the selected file unchanged to `releases/strawberry-hollow-v1.safetensors` and keep the original step in the release record. Pair it with an adapter checksum, a dataset revision, an approved prompt/strength preset and the exact ComfyUI workflow revision. [AI Toolkit configuration fields](https://github.com/ostris/ai-toolkit/blob/main/toolkit/config_modules.py)

### Diagnose memory, time and resume

```powershell
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv -l 2
```

Use a separate terminal and stop the metrics display with Ctrl+C. Run training and generation sequentially on the GPU. Close idle GPU-heavy apps and stop ComfyUI during training if it still holds weights. System RAM helps with offloading, which trades GPU memory for host RAM and transfer time. Confirm the trainer sees CUDA in its own environment. If the first job is slow, estimate total time from the median step time after warm-up, then add time for image caching, samples and saves. A reading sampled every two seconds can miss a short allocation peak, so also keep the trainer's error log. [NVIDIA monitoring reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

| Where it fails | First check |
| --- | --- |
| Model load | Confirm the 4B Base preset, supported quantization and available VRAM with ComfyUI closed. If needed, try the supported offloading option for the installed trainer. |
| Cache build | Check which component is caching, whether a large image bucket triggered the failure and whether RAM or disk space is exhausted. Put rebuilt caches on a drive with room. |
| Training step | Confirm batch 1, reduce the training target and keep gradient checkpointing enabled if supported. Repeat the smoke test before making a long restart. |
| Preview render | Reduce preview size or generate samples later in ComfyUI. Keep earlier checkpoints for evaluation. |
| No visible learning | Confirm the effective captions, model family, loaded adapter, strength and trigger. Compare the same prompt and seed with the adapter disconnected. |
| Save or resume | Wait for a completed checkpoint before stopping. Resume the same job only with its matching checkpoint and training state. Changing the dataset, captions or objective calls for a named new experiment. |

Try one memory change at a time, keeping the original log. If the 16 GB setup remains unstable after the small run and a documented memory pass, a 24 GB machine can run the same trainer and model. Consider a rented GPU only if you are comfortable with the provider's terms and moving the approved dataset there. A locally trained adapter stays useful even if the trainer's next run moves to a different machine.

## 5. Load the adapter in ComfyUI

1. Use the existing ComfyUI installation if it exposes the **FLUX.2 [Klein] 4B** templates. The official tutorial provides text-to-image and both Base and distilled image editing workflows. Run one local, text-only image from the 4B template before adding your LoRA. This tests the loaders, sampling and Save Image with minimal variables. [Official ComfyUI Klein workflows](https://docs.comfy.org/tutorials/flux/flux-2-klein) · [Windows portable setup](https://docs.comfy.org/installation/comfyui_portable_windows)
2. Use the download links from the official workflow and let the loader names drive your file choices. For the documented 4B FP8 workflow, place `flux-2-klein-4b-fp8.safetensors` under `ComfyUI/models/diffusion_models/`, `qwen_3_4b.safetensors` under `ComfyUI/models/text_encoders/` and `flux2-vae.safetensors` under `ComfyUI/models/vae/`. The optional Base inference file is `flux-2-klein-base-4b-fp8.safetensors` in `diffusion_models/`. Use the actual model paths configured in Desktop if different. [ComfyUI model files and folders](https://docs.comfy.org/tutorials/flux/flux-2-klein#flux-2-klein-4b-model-downloads)
3. Copy an AI Toolkit checkpoint into `ComfyUI/models/loras/`. Refresh model choices. Add **Load LoRA** (model only, `LoraLoaderModelOnly`) after the diffusion model loader for the transformer-only adapter. Route its `MODEL` output to the model input used by the workflow's guider or sampler. Follow any separate model branches used by your template so the sampled model actually includes the adapter. Keep the existing text encoder and VAE connections. [ComfyUI model-only LoRA loader](https://docs.comfy.org/built-in-nodes/LoraLoaderModelOnly)
4. Use `strawberryhollow` and start at **0.8 strength**. Try `0.6`, `0.8` and `1.0` on a small fixed prompt/seed set. Read the ComfyUI console for unmapped LoRA keys or loading errors. If there are failures, check that the adapter, selected diffusion weights and loader are all for Klein 4B. A different family or parameter count needs its own trained adapter.
5. Start with the official workflow defaults. BFL's distilled 4B Diffusers example uses **4 inference steps and guidance 1.0**. The Base model card uses **50 steps and guidance 4.0** in its example. These are model-specific Diffusers settings. Use the selected ComfyUI template's own sampler, scheduler and guidance wiring. Record its exact settings when you lock a comparison. [BFL 4B adapter inference example](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora) · [Base 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
6. Keep two UI workflows saved, one plain distilled 4B and one with the Strawberry Hollow LoRA. Use 1,024 × 1,024 PNG for the standardized image benchmark and Modly handoff where feasible. Render at 768 temporarily if 1,024 fails and clearly log that change. Use a taller or wider canvas on follow-up shots when it preserves the asset outline. Record resolution and orientation as part of the recipe.

If a 4-step distilled checkpoint produces weak detail or a strong composition bias, run a small comparison with the **4B Base inference workflow** and the same 4B adapter. Use the Base settings native to that workflow. The direct first comparison should still be distilled with the same model and workflow on both sides.

## 6. Benchmark the adapter

### Use the same prompts, seeds and workflow

| Pass | Run | What it decides |
| --- | --- | --- |
| Setup | One foxglove prompt on plain distilled 4B. | Environment, model files and PNG output work. |
| Checkpoint screen | Test each viable checkpoint at 0.8 on 3 unseen prompts × 2 seeds. Use the same prompt text including the trigger for the plain and LoRA variants. | Which two checkpoints deserve the full test. Favor the earliest indistinguishable strong result. |
| Strength screen | On those same samples compare the shortlisted two at 0.6, 0.8 and 1.0. | Choose a strength without expanding the full run. |
| Release evaluation | Run plain distilled 4B and the best one or two adapted configurations on 8 frozen prompts × 3 seeds. Try seeds `127`, `5209` and `84721`. | Whether v1 improves the style across subjects and runs reliably. Three arms use 72 images. |
| Mesh sample | Pass three approved references from different categories through the same 3D settings. | Whether the winner helps the end-to-end asset pipeline. |

Keep a plain arm with the identical trigger text to isolate adapter effect. If curious about whether the unusual token alone shifts an output, make a small extra control without the trigger. Use detailed and short prompt trials on a subset so you can judge how much style prose the adapter saves. For each pair, keep the seed, dimensions, checkpoint, sampler settings, model files and quantization fixed. Fixed seeds support paired local runs, while changes in software, hardware or precision can affect reproducibility. If you compare other architectures later, keep subject, composition and target resolution common and use each model's native sampler settings. Treat raw seed values across architectures as repeat identifiers.

Use eight held-out subject briefs. Examples are a foxglove silhouette intentionally different from training flowers, blueberry bush, lavender mushroom cluster, mossy pebble, seedpod lantern, rootwood stool, a cottage with a curled-leaf roof, and a fluffy bumblebee. Replace any subject that would reproduce a training family, and keep the final list frozen. Include a tall thin asset and a wide one. Keep the prompt versions on file.

### Score the contact sheets

Score each axis from **1 to 5**. A 1 misses the brief or needs a reroll. A 3 reads correctly and needs manual cleanup. A 5 is ready for the next stage. Shuffle configuration labels within each prompt group if practical.

- **Style fidelity** covers rounded volume, pastel balance and tactile surfaces.
- **Prompt fidelity** covers subject, count, material and view. Note repeated shapes and compositions across seeds.
- **Microdetail** covers how well small surface features follow material and form.
- **3D readiness** covers silhouette, separability, framing, background and shadow. Flag floating pieces, occluded joins, misleading holes and tangent overlaps.
- **Production fitness** records usable images per batch, median warm seconds per image, sampled memory peak and failure count. Time a cold run separately.

For a proposed v1 release gate, use median style fidelity of **4/5 or better**, improvement over plain Klein on most prompts, no recurring subject mix-ups, and at least **two of three** reviewed image-to-3D outputs usable after routine cleanup. If the LoRA gains style but all forms become flowers, treat that as a dataset problem even when the mean score rises. If foliage or architecture scores regress, log which shapes fail before changing settings. Keep winners and rejects in timestamped contact sheets.

```csv
run_id,asset_id,prompt_version,seed,base_id,base_revision,adapter_id,adapter_sha256,step,strength,workflow_revision,width,height,sampler,scheduler,inference_steps,guidance,seconds,peak_vram_mib,style_1to5,prompt_1to5,detail_1to5,readiness_1to5,decision,notes
```

Store the editable UI and API graphs alongside the test results. Keep records of the ComfyUI build, extension commit, render precision, reference image IDs and order, plus any output crop or background edit you applied. Reproduce your best render before publishing a workflow revision.

## 7. Prompts and reference images

### Long comparison prompt

```text
A single stylized 3D botanical game asset of a woodland foxglove sprig with
five dusty-pink bell blossoms, gently curled thick sage-green leaves and a
graceful stem. Each bell has a soft, rounded lip and a cream throat. The leaves
have fine branching veins. A trace of pollen stays near the flower throats.
The forms are plump and sculptural, with a satin-matte, softly tactile surface
and restrained color variation.

Show the full plant in three-quarter view against a plain light warm-gray
background. The silhouette has room around it, with about 80% of the frame
height occupied. Use diffuse studio light and a faint contact shadow.
Keep the entire sprig sharp from front to back. The frame contains only
the plant and its shadow.
```

For an adapter run, prefix the prompt with `strawberryhollow.` Use the same prefix in its matched plain-control prompt. Try the short version below to test what the adapter carries by itself.

```text
strawberryhollow. A woodland foxglove sprig with five dusty-pink bells and
four broad sage leaves, single complete asset, three-quarter view, plain
warm-gray background, light contact shadow.
```

For workflows with effective negative conditioning, a shared negative prompt is an optional diagnostic tool. Leave it disconnected during initial distilled Klein tests and express desired visual constraints in the positive text. In a CFG=1 route, negative conditioning should not be expected to produce the usual classifier-free-guidance effect. For other workflows, check how their guider uses the negative input before relying on it.

```text
flat illustration, faceting, paper-thin leaves, high gloss, photographic
clutter, heavy grain, harsh shadows, background scenery, cropped subject,
floating fragments, text, watermark, depth-of-field blur
```

### Subject prompt pack

Prefix these with the same trigger and use the same neutral-background framing for paired tests.

| Asset | Prompt fragment |
| --- | --- |
| Blueberry bush | A compact woodland blueberry bush with three arcs of plump dusty-blue berries and oval sage leaves. Subtle bloom on berry skin and visible gaps between clusters. |
| Mushroom cluster | Three rounded lavender caps with cream gills, connected by a small moss tuft. Two tall stems and one tiny emerging cap, each silhouette distinct. |
| Mossy pebble | One low rounded creek stone, cool slate with one side covered by soft sage moss and tiny rounded moss tips. Plain side facing the light and a readable contact edge. |
| Seedpod lantern | A single acorn-and-seedpod lantern with a pale gold inset, curved wooden handle and three visible stitched seams. Warm internal glow contained within the pod. |
| Rootwood stool | A small stool with a gently concave cream seat and three roots as supports. Broad curved joints, restrained lengthwise grain and clear open spaces between legs. |
| Cottage | One small woodland workshop with a curled-leaf roof, a single round door and cream plaster, shown in three-quarter view so the roof and wall geometry are readable. |
| Bumblebee | A squat bumblebee with a few distinct muted honey and charcoal bands, fine visible fuzz on the body and two clear opal wings, shown in a three-quarter view. |

### Reference-assisted generation

Keep a second Klein workflow for shapes and materials that need more direction. Begin in ComfyUI with one approved image as a style reference. Add a second only if the first misses an important property. A three-image set could use an excellent leaf for geometry, a seedpod render for surface quality, and a mushroom for palette. Use the official template's `LoadImage` nodes and replace the example files. Try reference-free, one-reference and multi-reference outputs with the same subject and seed so you can tell which input helped. Record reference IDs and order. Klein supports multiple images, and the usable count and resolution depend on the workflow and available memory. [ComfyUI edit templates](https://docs.comfy.org/tutorials/flux/flux-2-klein#flux-2-klein-4b-distilled-image-edit) · [BFL Klein reference capability](https://help.bfl.ai/articles/7592221790-how-do-i-generate-quickly-with-flux-2-klein)

```text
Create a compact blueberry bush as a new single asset. Reference 1 gives
the thick curled leaf shapes. Reference 2 gives the softly mottled matte
surface. Reference 3 gives the sage, cream and dusty lavender palette,
with muted blueberry-blue fruit added for this subject. Render the full
bush on light gray in three-quarter view with a faint contact shadow.
```

A style reference that repeatedly copies its own silhouette, background or prop geometry is a weak fit for reuse. First swap to a more dissimilar approved reference or simplify the reference set. Keep reference-assisted outputs in a separate comparison arm and track their input lineage. A held-out image or sibling never becomes an input reference for a scored generation.

## 8. Connect Modly and check the GLB handoff

### Connect the released text workflow

1. Start ComfyUI on the same PC. Read the address in its console or browser. Portable often uses `http://127.0.0.1:8188` and the extension README notes Desktop often uses `8000`. Enter the actual port for your installation. Keep both apps local for this setup.
2. In Modly's **Install from GitHub** control, use `https://github.com/Lorchie/modly-comfyUI`. The current listing points to the Models page and the repository README points to Extensions, so the exact location depends on the app build. The extension connects to a running server. It leaves ComfyUI and model installation to you. [Modly extension listing](https://modly3d.app/extensions/modly-comfyui) · [Extension repository and install instructions](https://github.com/Lorchie/modly-comfyUI)
3. In ComfyUI, run and save the LoRA graph visually. Keep one final **Save Image** output and batch size 1 for this handoff. Enable developer mode if needed, then choose **Workflow → Export (API)**. A visual workflow JSON has a node list and links. The API graph is keyed by node ID and uses `class_type` and `inputs`. Keep an editable UI export separately.
4. Add **ComfyUI Generate** in Modly. Set **Server URL**, **Workflows Folder** and **Workflow** to the chosen API export. First run with prompts disconnected to use the graph's saved text. Set a known seed for the check. Then wire a Text node into the positive input, submit a clearly different subject with the same seed, and verify the new prompt reached ComfyUI. Try a different seed if an identical fixed-seed run is served from cache without a fresh image.
5. Build the entire positive prompt in the Modly Text input, including `strawberryhollow`, required framing and extra art direction. The extension replaces recognized prompt text in the graph. Its negative port is optional and follows whatever conditioning the selected workflow uses. Start with one output connected to a preview or image input in Modly. [Extension setup and behavior](https://github.com/Lorchie/modly-comfyUI)

**Check prompt injection with your actual exported graph.** The extension source recognizes `CLIPTextEncode` variants, follows a limited set of conditioning wrappers and looks for a connection named `positive` or `negative`. A custom guider that exposes only a `conditioning` field can leave the saved prompt intact. The reference template can also have extra conditioning nodes. If the image still reflects the saved prompt, inspect the received prompt in ComfyUI's history. A direct `CLIPTextEncode` path to a compatible labeled guider is easier to trace. Retest the visual result if you change the graph. As a simple fallback use a saved-prompt API graph, or hand off the PNG manually. [Extension prompt-tracing code](https://raw.githubusercontent.com/Lorchie/modly-comfyUI/main/processor.py)

**Check how references enter the workflow.** The extension exposes prompt text and seed controls. For a static reference preset, its API export can point to named `LoadImage` inputs already present in ComfyUI's input folder. For dynamic references, run the edit graph directly in ComfyUI first. If a local catalogue runner later needs dynamic references, use explicit node IDs in an approved graph and the documented upload, submit, history and image retrieval routes. Record which images were supplied. [Extension controls](https://github.com/Lorchie/modly-comfyUI) · [ComfyUI server routes](https://docs.comfy.org/development/comfyui-server/comms_routes)

A quick same-machine connection check in PowerShell is `Invoke-RestMethod 'http://127.0.0.1:8188/system_stats'`. Substitute the actual port. If a workflow is rejected, open its API export and confirm its loaders reference installed filenames. If a run completes without an image, confirm `Save Image` executed and try a fresh seed. The extension retrieves the first available saved image and passes it downstream. Keep benchmark batches in ComfyUI or in a later runner that records each output separately. [ComfyUI server routes](https://docs.comfy.org/development/comfyui-server/comms_routes) · [Extension output and troubleshooting](https://github.com/Lorchie/modly-comfyUI)

### Validate one asset through to Godot

```text
Catalogue brief and style prompt
  → ComfyUI renders a PNG with the Strawberry Hollow LoRA
  → Review shape and framing in Modly
  → Convert the approved reference to a mesh with your chosen image-to-3D model
  → Check topology, textures, materials, scale, origin and collision
  → Export GLB and inspect it in a Godot test scene
```

Use the existing Modly image-to-3D node if it works with the chosen backend and your rights review clears that exact version. TRELLIS and Hunyuan3D were examples from the earlier conversation. Upstream TRELLIS lists at least 16 GB VRAM and Linux as its tested platform, so its Windows fit on this card needs a real test. ComfyUI documents Hunyuan3D 2.0 and 2.1 mesh workflows, which have their own weights and terms. Use them only after selecting the applicable version. Avoid running the image and mesh generators concurrently on this GPU. [TRELLIS upstream requirements](https://github.com/microsoft/TRELLIS) · [ComfyUI Hunyuan3D workflows](https://docs.comfy.org/tutorials/3d/hunyuan3D-2)

Start with a thick-leaved plant, a squat object and a furnished prop with visible separated supports. Keep the full subject sharp and the silhouette unobstructed. Use an alpha cutout when the chosen mesher expects it, and retain the original PNG. If a multi-view mesher is available, supply genuinely consistent views of the same design. Independently generated front and back views can disagree about leaves, doors, handles and joints. Iterate on the source image when it creates predictable geometry defects.

Inspect the mesh from side and rear, plus the likely gameplay camera. Confirm no stray geometry, holes or planes masquerading as solid forms. Check texture seams, normal directions, material roughness, silhouette under level lighting, scale against Chibi, placement origin and imported material paths. Match the project's existing polygon budget, collider approach and asset naming. Save a clean GLB and look at it in a small Godot test scene before accepting a production preset. [Godot glTF and GLB import](https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/importing_3d_scenes/available_formats.html)

## 9. Grow the dataset without losing the style

The useful loop is **generate → review → document → selectively admit → retrain → compare**. The production art library and the training dataset serve different goals. A peppered mushroom can be good enough to ship but teach the model very little if the dataset already has several close variants. Track **approved for game** and **approved for training** as distinct human decisions.

### First expansion

1. Freeze v1's dataset, config, selected checkpoint, workflow and benchmark results. Keep human-made anchor art together as a reproducible clean baseline. Write down what v1 currently misses, such as a weak insect silhouette, default pink drift or rough leaf edges.
2. Choose one visible gap for v1.1. Prefer making fresh original art or rendering owned meshes with a different silhouette. Generate several concept options when that speeds exploration. Retouch a promising candidate if it brings a clearly new form or fixes a shortcoming.
3. Review each candidate against your human-made anchors. Inspect at 100% and at gameplay scale. Check rights, prompt, exact base, adapter checkpoint, seed, reference IDs, parent asset family and changes made by a human. Treat a retouched or re-rendered generated ancestor as generated lineage for tracking purposes. Save a reason for inclusion, such as “teaches lidded containers with a clean hinge.” Reject inputs with ambiguous rights, copied shapes, common generation defects or near-identical siblings.
4. Check duplicate file hashes, then visually compare similar images with a contact sheet. A perceptual duplicate check can help but should lead to visual review. Count variants, recolors and viewpoints of the same mesh as one family during splitting. Search new training candidates against the frozen holdout and training records, including parent reference IDs.
5. As an initial experiment, cap generated-lineage examples at **10–15%** of the next training snapshot and aim for mostly independently created anchor art. This cap is a project heuristic. In a 40-image snapshot it means four to six generated-lineage images at most. Keep near-duplicates out even when below the cap. Reduce the share or drop those samples if recurrent quirks grow.
6. Build a new immutable dataset revision. Retrain v1.1 from the same **4B Base** using the v1 recipe, and compare v1 and v1.1 on the same benchmark. A useful experiment when feasible is a paired run of `anchors plus new original art` and `the same images plus generated candidates`. Keep config and seeds stable and track total optimizer steps. A matched image-count or sampling-exposure comparison can help if the two datasets differ substantially in size.
7. Promote v1.1 only if the target gap improves and existing categories hold up. Keep a small extra set of fresh prompts for occasional confirmation if the original test starts guiding every decision. Publish a versioned LoRA, dataset manifest hash, config and matching workflows. Roll back by selecting the previous release file and workflow together.

Beyond v1.1, keep at least one review contact sheet drawn only from original approved art. Watch for a narrowing of colors, the same lighting and crop everywhere, unusual shapes becoming defaults, and microdetails hardening into uniform speckle. When that happens, change the dataset before piling on more training steps. Keep the trigger stable across versions so changes in style are easy to measure. Introduce separate adapters for a specific character or special material only when the evidence shows the general style adapter would benefit from keeping that motif optional.

**Catalogue automation.** Start with one run per asset ID and a human selection step. Once this is repeatable, a queue can read `asset_id`, detailed subject brief, view, output size, optional approved reference IDs, preset version and seed list. Write results to a candidate folder with prompt, workflow, model and output hashes. Keep a stable job ID and save status for safe retries so failures do not overwrite approved art. Record the selected render and its exported mesh as linked outputs. Batch folders belong outside the trainer's inputs, and successful jobs should never update the training set by themselves.

## 10. Track rights and licensing

| Layer | What to verify before using it in production or training |
| --- | --- |
| FLUX.2 Klein Base 4B and 4B distilled | Both BFL model cards state Apache 2.0. Use these as the local training/inference pair. Record the exact revisions and any repackaged model or companion component terms. If redistributing covered files or derivatives, review the Apache license and applicable notice requirements. [4B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [4B distilled](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [Apache 2.0 text](https://www.apache.org/licenses/LICENSE-2.0) |
| FLUX.1 Dev and Klein 9B | The relevant local weights use non-commercial terms. Distinguish the permission to run the weights from permission to use an output. The releases have output provisions and restrictions on certain forms of training. Review the terms that apply to the exact model and how it was accessed. Keep their outputs out of this training loop unless the intended use is expressly cleared. [FLUX.1 Dev license](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md) · [Klein 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md) · [BFL licensing and synthetic data](https://help.bfl.ai/articles/9272590838-self-serve-dev-license-overview-pricing) |
| Community LoRA or checkpoint | Check adapter terms and the exact underlying model's terms. An Apache badge on an adapter governs that adapter and leaves the base terms applicable. For Civitai versions, archive the specific version and displayed licensing options. SDXL's original license is CreativeML Open RAIL++-M, with individual derivatives carrying their own terms. [SDXL base license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) |
| Dataset and reference art | Record permission for training, reference use, commercial output and release where relevant. For licensed or commissioned art, read the agreement. A general right to use art in a game may leave training rights unresolved. Clear source inputs, external textures and generated ancestors. |
| Hosted services | Separate service terms and privacy apply. Review retention and training/output terms before uploading project material or bringing documented synthetic outputs back into the dataset. Keep tokens and art paths with private information out of shared logs. |
| 3D conversion | Check the end-to-end mesh model, node and weights version. The Hunyuan3D 2.0 license specifically applies territory limits to outputs and restricts using them to improve another AI model. Consider the game's intended distribution and keep those outputs and mesh-derived renders out of the LoRA dataset unless applicable rights cover reuse. [Hunyuan3D 2.0 terms](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE) |

Keep a small rights ledger with component, exact version, URL, terms capture date, rights status, intended usage and evidence. Run it alongside the dataset manifest. Framework, model, adapter, dataset, outputs and shipped game assets can each carry different obligations. If you later publish the LoRA itself, review that release as a distinct decision from shipping meshes or textures.

## 11. Implementation phases

| Phase | Do this | Complete when |
| --- | --- | --- |
| 1. Dataset and preflight | Select approved art, group families, freeze holdout and captions, check local versions and disk space. | The trainer folder has only paired, approved training images, with a manifest and a fixed evaluation list. |
| 2. First training | Set up AI Toolkit on Klein Base 4B, run the 512 smoke job, check its checkpoint in ComfyUI, then run the v1 job. | The adapter loads, visibly affects renders, and checkpoint samples cover the useful range of training. |
| 3. Local calibration | Compare plain 4B and v1 with the same graph, seeds and prompts, choose a checkpoint and strength. | One versioned adapter and workflow meet the chosen quality thresholds or a specific gap has been documented for a new dataset pass. |
| 4. Connect Modly | Export API, test saved and injected prompts, make one image in Modly and review a three-asset GLB sample in Godot. | A reproducible text prompt produces an approved image and usable geometry through the existing pipeline. |
| 5. Expand the catalogue | Add prompts and later queue jobs using released presets. Review targeted dataset additions and train a separate v1.1. | You can reproduce each accepted asset, identify its lineage and roll back a model or workflow revision. |

**First working session:** assemble 8–12 smoke-test images from your approved training candidates while choosing the rest of the v1 set. Get AI Toolkit to write a Klein 4B adapter, then open the checkpoint in the local ComfyUI graph. That gives you a working training and inference path before you invest time in a full comparison or Modly wiring.

## Appendix. Earlier model shortlist

These were suggestions from *Find Strawberry Hollow Model*. Keep them as optional comparators for a specific unresolved need, such as whether a model has stronger asset isolation or more convincing clay materials. No Strawberry Hollow benchmark results exist for them yet. Use the same catalogue briefs if you run an optional comparison. Check each workflow's appropriate prompt trigger and negative-conditioning support, and log the adaptation of the shared brief as part of the run.

| Candidate | Compatibility and reason to test | Practical notes |
| --- | --- | --- |
| FLUX Game Assets LoRA v2 | FLUX.1 Dev adapter. Useful reference for isolated foliage, tools, furniture and small buildings on white backgrounds. | The author's `wbgmsst` trigger and white-background wording are documented. `game_asst.safetensors` is about 89.7 MB. The adapter is Apache-tagged and its FLUX.1 Dev base has separate terms. FP8/offload are useful FLUX.1 inference options on a 16 GB card. [Author model card](https://huggingface.co/gokaygokay/Flux-Game-Assets-LoRA-v2) · [Weight listing](https://huggingface.co/gokaygokay/Flux-Game-Assets-LoRA-v2/tree/main) |
| 3D Render Style – Redmond | FLUX.2 Klein 9B adapter. Optional comparison for hero props and tactile detail. | The author's example points to the distilled 9B checkpoint and specifies `3D Render Style. 3DRenderAF.`. 9B represents a heavier inference and different licensing path from local 4B. [Author model card](https://huggingface.co/artificialguybr/3DRenderStyle-REDMOND-FLUXKLEIN9B) |
| Juaner 3D Game Assets | Earlier lead for cozy workshops, furniture and environmental props. The earlier chat identified FLUX.1 Dev and suggested 0.8–1.0 strength. | Civitai's primary listing and API were inaccessible during verification. Verify the selectable file, compatible base, trigger, strength and permissions on the exact version before use. [Civitai listing from the earlier chat](https://civitai.com/models/676027) |
| Samaritan 3D Cartoon | Earlier checkpoint lead for bugs, animals and expressive organic shape. Look for the specific SDXL version if you test this. | Civitai's primary listing and API were inaccessible during verification. The original SDXL base is a separate documented comparator if you want an SDXL control. [Civitai listing from the earlier chat](https://civitai.com/models/81270) · [Stability AI SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| FLUX.2 Dev 32B | Heavier option from the earlier hardware comparison. | Leave it off the first-pass hardware plan. Consider it only for a model-quality experiment that justifies heavier offloading and a separate rights check. [ComfyUI FLUX.2 Dev workflow](https://docs.comfy.org/tutorials/flux/flux-2-dev) |

For current Klein workflows use the [official ComfyUI 4B text and image-edit tutorial](https://docs.comfy.org/tutorials/flux/flux-2-klein). Both older Comfy Hub workflow URLs from the source conversation were inaccessible during verification. The official tutorial includes the model files, text-to-image and distilled edit workflows, and example input images.

