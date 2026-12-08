# Strawberry Hollow LoRA Adapter (`FLUX.2 Klein 4B`)

![Strawberry Hollow LoRA v1.1 Benchmark Showcase](docs/showcase-v1.1.jpg)
*`strawberry-hollow-v1.1` (Step 750) rendered across 8 unseen benchmark prompts at strength `1.0` in ComfyUI (`flux-2-klein-4b-fp8`).*

Versioned style LoRA adapters, ComfyUI inference workflows, release manifests, and 16 GB VRAM training recipes for **Strawberry Hollow** — designed to plug cleanly into [**HollowForge**](https://github.com/NoobletsGaming/hollow-forge) or run standalone.

Original training artwork, prepared datasets, and heavy training checkpoints stay local (`.gitignore`d). Released `.safetensors` weights are hosted on [**GitHub Releases**](https://github.com/NoobletsGaming/lora-adapter/releases) and verified via SHA-256 manifests.

---

## Releases & HollowForge Integration

[`releases/active.json`](releases/active.json) is the single source of truth for which adapter snapshot is currently promoted:

| Release | Tag | Step | Base (Train / Infer) | Dataset Split | Status | Manifest |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`strawberry-hollow-v1.1`** | [`v1.1`](https://github.com/NoobletsGaming/lora-adapter/releases/tag/v1.1) | 750 | `FLUX.2-klein-base-4B` / `flux-2-klein-4b-fp8` | 88 train / 12 holdout | **Active** | [`strawberry-hollow-v1.1.json`](releases/strawberry-hollow-v1.1.json) |
| `strawberry-hollow-v1` | [`v1.0`](https://github.com/NoobletsGaming/lora-adapter/releases/tag/v1.0) | 750 | `FLUX.2-klein-base-4B` / `flux-2-klein-4b-fp8` | 24 train / 6 holdout | Archived | [`strawberry-hollow-v1.json`](releases/strawberry-hollow-v1.json) |

Automation in **HollowForge** (or your own scripts) can resolve `releases/active.json` → inspect `manifest`, `download_url`, `sha256`, `trigger_word` (`strawberryhollow`), `recommended_strength` (`1.0`), and `workflow_api` (`workflows/api/flux2_klein_4b_lora_api.json`).

---

## Quickstart (Inference & Verification)

Requires **Python 3.10+** (stdlib only for setup, verification, and ComfyUI API submission).

### 1. Clone and run the CPU-only offline smoke test
Validates release manifests, ComfyUI API workflow nodes, training YAML hygiene, and benchmark prompt sets without needing weights or a GPU:

```bash
git clone https://github.com/NoobletsGaming/lora-adapter.git
cd lora-adapter
python scripts/smoke_test.py
```

### 2. Download & verify the active LoRA release (and install into ComfyUI)
Downloads from GitHub Releases, verifies exact byte count and SHA-256, and optionally copies straight into ComfyUI's `models/loras` directory:

```bash
# List available releases
python scripts/fetch_release.py --list

# Download active release (v1.1) into releases/ and verify SHA-256
python scripts/fetch_release.py

# Also install into ComfyUI (uses COMFYUI_DIR env var or --comfy-dir)
python scripts/fetch_release.py --install-comfy --comfy-dir "C:\AI\ComfyUI_windows_portable"

# Roll back / switch to an earlier release
python scripts/fetch_release.py --version v1.0 --install-comfy
```

### 3. Generate an image with ComfyUI
Make sure your ComfyUI `models` directory has `flux-2-klein-4b-fp8.safetensors`, `qwen_3_4b.safetensors`, and `flux2-vae.safetensors`. With ComfyUI running on `http://127.0.0.1:8188`:

```bash
# Run the live 1-image smoke check (saves benchmarks/smoke_test_out.png)
python scripts/smoke_test.py --live

# Or submit any custom prompt using the pinned workflow
python scripts/comfy_run.py \
  --workflow workflows/api/flux2_klein_4b_lora_api.json \
  --out my_asset.png \
  --prompt "strawberryhollow. A tiny carved acorn lantern on a mossy twig hook, elevated three-quarter view against a plain warm ivory background." \
  --seed 127 \
  --wait
```

You can also drag [`workflows/ui/flux2_klein_4b_official_template.json`](workflows/ui/flux2_klein_4b_official_template.json) directly into the ComfyUI browser UI and attach `strawberry-hollow-v1.1.safetensors` at strength `1.0`.

---

## Repository Layout

```text
lora-adapter/
├── benchmarks/
│   ├── prompts.csv                  # v1 6-prompt holdout benchmark suite
│   └── prompts_v1_1.csv             # v1.1 8-prompt expanded benchmark suite
├── candidates/                      # Local candidate triage staging (.gitignore'd)
├── datasets/
│   └── specs/
│       ├── v1.json                  # Declarative v1 dataset manifest & split rules
│       └── v1.1.json                # Declarative v1.1 dataset manifest & split rules
├── docs/
│   └── showcase-v1.1.jpg            # Unseen v1.1 Step 750 benchmark preview grid
├── originals/                       # Approved source art + .txt captions (.gitignore'd)
├── releases/
│   ├── active.json                  # Active snapshot pointer + version registry
│   ├── strawberry-hollow-v1.1.json  # v1.1 SHA-256 manifest + GitHub Release URL
│   └── strawberry-hollow-v1.json    # v1.0 SHA-256 manifest + GitHub Release URL
├── runs/
│   ├── smoke_v1_512.yaml            # 40-step 512px GPU sanity check config
│   ├── strawberry_hollow_v1.yaml    # v1 1024px AI Toolkit config (24 images)
│   └── strawberry_hollow_v1_1.yaml  # v1.1 1024px AI Toolkit config (88 images)
├── scripts/
│   ├── benchmark.py                 # Render prompt sheets across checkpoints
│   ├── build_dataset.py             # Build & validate dataset splits from specs
│   ├── comfy_run.py                 # Stdlib ComfyUI API workflow runner
│   ├── fetch_release.py             # Download & SHA-256 verify LoRA releases
│   ├── lora_common.py               # Shared paths, hashing & version helpers
│   ├── publish_release.py           # Build-if-missing, promote & publish release
│   ├── run_aitk.py                  # AI Toolkit launcher with 16 GB VRAM cache guard
│   └── smoke_test.py                # Offline contract check + optional --live check
├── workflows/
│   ├── api/
│   │   ├── flux2_klein_4b_lora_api.json   # Pinned LoRA inference API graph
│   │   └── flux2_klein_4b_plain_api.json  # Control graph (no LoRA)
│   └── ui/
│       └── flux2_klein_4b_official_template.json
├── LICENSE                          # MIT (code) + CC BY-NC 4.0 (weights addendum)
└── strawberry-hollow-lora-guide.md  # Full architecture & training design notes
```

---

## DIY Training Guide (16 GB VRAM / AI Toolkit)

Tested on Windows with an RTX 4070 Ti SUPER (16 GB VRAM), using [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit) and `black-forest-labs/FLUX.2-klein-base-4B`:

1. **Stage your source art** in `originals/<category>/<slug>.png` with sidecar `<slug>.txt` captions (using the `strawberryhollow.` trigger prefix).
2. **Define & build a dataset split** in `datasets/specs/<version>.json`:
   ```powershell
   # List or validate specs offline
   python scripts/build_dataset.py --list
   python scripts/build_dataset.py v1_1 --validate-only

   # Copy approved pairs into datasets/<version>/ and generate manifest.csv
   python scripts/build_dataset.py v1_1 --clean
   ```
3. **Set tool paths** (or rely on defaults `C:\AI\ai-toolkit` and `C:\AI\ComfyUI_windows_portable`):
   ```powershell
   $env:AI_TOOLKIT_DIR = "C:\AI\ai-toolkit"
   $env:COMFYUI_DIR    = "C:\AI\ComfyUI_windows_portable"
   ```
4. **Run the 40-step smoke training check first**, then train `v1.1` (saves checkpoints every 250 steps into `runs/strawberry_hollow_v1_1/`):
   ```powershell
   & "$env:AI_TOOLKIT_DIR\.venv\Scripts\python.exe" scripts\run_aitk.py runs\smoke_v1_512.yaml
   & "$env:AI_TOOLKIT_DIR\.venv\Scripts\python.exe" scripts\run_aitk.py runs\strawberry_hollow_v1_1.yaml
   ```
   *(Use `scripts/run_aitk.py` rather than running `ai-toolkit/run.py` directly — it forces `TEXT_EMBED_CACHE_BATCH = 1` so text embedding caching fits cleanly inside 16 GB VRAM.)*
5. **Benchmark checkpoints** side-by-side against `benchmarks/prompts_<slug>.csv`:
   ```powershell
   & "$env:AI_TOOLKIT_DIR\.venv\Scripts\python.exe" scripts\benchmark.py v1_1 --steps 250 500 750 1000 --strength 1.0
   ```
6. See [`strawberry-hollow-lora-guide.md`](strawberry-hollow-lora-guide.md) for captioning guidelines, holdout methodology, and strength/step trade-offs.

---

## Publishing a New Release

`scripts/publish_release.py` automates snapshot completion, local promotion, SHA-256 manifest generation, `releases/active.json` activation, offline verification, Git commit/push, and GitHub Release upload:

```bash
# Preview what would run (builds & trains automatically if checkpoint is missing)
python scripts/publish_release.py v1.2 --step 750 --dry-run

# Build snapshot if not completed, promote as active, push metadata, and publish GitHub Release
python scripts/publish_release.py v1.2 --step 750 --notes "Expanded garden props & woodland foliage" --install-comfy
```

Use `--no-train` if you only want to promote an already-trained checkpoint, or `--no-activate` to publish an archived release without changing `releases/active.json`.

---

## License

- **Code, scripts, configs, ComfyUI workflows, and docs:** [MIT License](LICENSE)
- **Strawberry Hollow LoRA weights (`*.safetensors`) and showcase renders:** [CC BY-NC 4.0](LICENSE) — non-commercial evaluation and local use only; commercial rights remain with **NoobletsGaming**.
