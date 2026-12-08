"""Benchmark LoRA checkpoints side-by-side against unseen prompts via ComfyUI."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw
from safetensors.torch import load_file

import comfy_run
from lora_common import (
    DEFAULT_COMFY_DIR,
    LORA_ROOT,
    RUNS_DIR,
    WORKFLOW_API_DEFAULT,
    load_active_index,
    normalize_version,
)


def make_grid(image_paths: list[tuple[str, Path]], out_jpg: Path, title: str) -> None:
    tile = 320
    label_h = 28
    cols = 4
    rows = (len(image_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (245, 242, 235))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(image_paths):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile, r * (tile + label_h)
        with Image.open(path) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((tile - 8, tile - 8), Image.Resampling.LANCZOS)
            sheet.paste(im_rgb, (x0 + (tile - im_rgb.width) // 2, y0 + (tile - im_rgb.height) // 2))
        draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile + label_h - 1], outline=(210, 205, 195))
        draw.rectangle([x0 + 1, y0 + tile, x0 + tile - 2, y0 + tile + label_h - 2], fill=(232, 228, 220))
        draw.text((x0 + 8, y0 + tile + 7), f"{label} ({title})", fill=(30, 30, 30))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, "JPEG", quality=88)


def make_progression_sheet(
    bench_dir: Path,
    all_steps: list[int],
    prompts: list[tuple[str, str, str]],
    s_tag: str,
    out_jpg: Path,
) -> None:
    tile = 260
    label_h = 24
    cols = len(all_steps)
    rows = len(prompts)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (245, 242, 235))
    draw = ImageDraw.Draw(sheet)
    for r, (asset_id, _, _) in enumerate(prompts):
        for c, step in enumerate(all_steps):
            step_tag = f"step{step:04d}"
            img_path = bench_dir / step_tag / f"{asset_id}_{s_tag}.png"
            x0, y0 = c * tile, r * (tile + label_h)
            if img_path.exists():
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    im_rgb.thumbnail((tile - 6, tile - 6), Image.Resampling.LANCZOS)
                    sheet.paste(im_rgb, (x0 + (tile - im_rgb.width) // 2, y0 + (tile - im_rgb.height) // 2))
            draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile + label_h - 1], outline=(210, 205, 195))
            draw.rectangle([x0 + 1, y0 + tile, x0 + tile - 2, y0 + tile + label_h - 2], fill=(232, 228, 220))
            draw.text((x0 + 6, y0 + tile + 5), f"{asset_id} | {step_tag}", fill=(30, 30, 30))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, "JPEG", quality=88)


def resolve_checkpoint(run_dir: Path, run_name: str, step: int) -> Path:
    saved_dir = run_dir / "saved_checkpoints"
    saved_dir.mkdir(parents=True, exist_ok=True)
    step_tag = f"step{step:04d}"
    archived_ckpt = saved_dir / f"{run_name}_{step_tag}.safetensors"
    if archived_ckpt.exists():
        return archived_ckpt

    intermediate = run_dir / f"{run_name}_{step:09d}.safetensors"
    latest = run_dir / f"{run_name}.safetensors"
    if intermediate.exists():
        shutil.copy2(intermediate, archived_ckpt)
        return archived_ckpt
    if latest.exists():
        shutil.copy2(latest, archived_ckpt)
        return archived_ckpt
    raise FileNotFoundError(f"Could not locate checkpoint for {run_name} step {step} in {run_dir}")


def resolve_prompts_csv(slug: str, explicit_prompts: Path | None) -> Path:
    if explicit_prompts is not None:
        return explicit_prompts if explicit_prompts.is_absolute() else (LORA_ROOT / explicit_prompts)
    candidates = [
        LORA_ROOT / "benchmarks" / f"prompts_{slug}.csv",
        LORA_ROOT / "benchmarks" / "prompts.csv",
    ]
    return next((c for c in candidates if c.exists()), candidates[0])


def load_prompts(csv_path: Path, slug: str) -> list[tuple[str, str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Prompts CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        prompt_col = next(
            (c for c in (f"prompt_{slug}", "prompt", "prompt_v1_1", "prompt_v1") if c in fields),
            fields[-1],
        )
        id_col = "asset_id" if "asset_id" in fields else fields[0]
        cat_col = "category" if "category" in fields else None
        return [
            (row[id_col].strip(), (row.get(cat_col) or "").strip() if cat_col else "", row[prompt_col].strip())
            for row in reader
            if (row.get(prompt_col) or "").strip()
        ]


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark Strawberry Hollow LoRA checkpoints via ComfyUI")
    p.add_argument("version", nargs="?", default=None, help="Adapter version (e.g. v1_1, v1.1, v1). Defaults to active release.")
    p.add_argument("--steps", type=int, nargs="+", required=True, help="Checkpoint step numbers to render")
    p.add_argument("--compare-steps", type=int, nargs="*", default=[250, 500, 750, 1000], help="Steps to combine into comparison grid")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=127)
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--comfy-dir", type=Path, default=DEFAULT_COMFY_DIR, help="Path to ComfyUI installation (or set COMFYUI_DIR)")
    p.add_argument("--prompts", type=Path, default=None, help="Override benchmark prompts CSV path")
    p.add_argument("--run-dir", type=Path, default=None, help="Override training run directory under runs/")
    p.add_argument("--workflow", type=Path, default=WORKFLOW_API_DEFAULT)
    args = p.parse_args()

    raw_ver = args.version or load_active_index()["active_release"]
    norm = normalize_version(raw_ver)
    slug = norm["slug"]
    dataset_id = norm["dataset_id"]

    run_name = f"strawberry_hollow_{slug}"
    run_dir = args.run_dir or (RUNS_DIR / run_name)
    if not run_dir.is_absolute():
        run_dir = LORA_ROOT / run_dir
    bench_dir = LORA_ROOT / "benchmarks" / dataset_id
    prompts_csv = resolve_prompts_csv(slug, args.prompts)
    prompts = load_prompts(prompts_csv, slug)

    comfy_dir = args.comfy_dir
    comfy_py = comfy_dir / "python_embeded" / "python.exe"
    if not comfy_py.exists():
        comfy_py = Path(sys.executable)
    comfy_main = comfy_dir / "ComfyUI" / "main.py"
    comfy_loras = comfy_dir / "ComfyUI" / "models" / "loras"
    if not comfy_main.exists():
        raise FileNotFoundError(
            f"ComfyUI main.py not found at {comfy_main}. Pass --comfy-dir or set COMFYUI_DIR."
        )

    s_tag = f"s{int(round(args.strength * 10)):02d}"
    step_loras = []
    comfy_loras.mkdir(parents=True, exist_ok=True)
    for step in args.steps:
        step_tag = f"step{step:04d}"
        archived_ckpt = resolve_checkpoint(run_dir, run_name, step)
        lora_filename = archived_ckpt.name
        shutil.copy2(archived_ckpt, comfy_loras / lora_filename)

        sd = load_file(str(archived_ckpt))
        ups = [v.float().abs().mean().item() for k, v in sd.items() if "lora_up" in k or "lora_B" in k]
        print(f"[{step_tag}] mean|up|={sum(ups)/len(ups):.6f} max|up|={max(ups):.6f} ({len(ups)} tensors)")
        step_loras.append((step, step_tag, lora_filename))

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [
            str(comfy_py),
            "-s",
            str(comfy_main),
            "--windows-standalone-build",
            "--listen",
            "127.0.0.1",
            "--port",
            str(args.port),
        ],
        cwd=str(comfy_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        comfy_run.wait_for_server(base_url, timeout_s=120)
        for _, step_tag, lora_filename in step_loras:
            out_dir = bench_dir / step_tag
            out_dir.mkdir(parents=True, exist_ok=True)
            rendered = []
            print(f"--- Rendering {dataset_id} {step_tag} ({lora_filename}) ---")
            for asset_id, _, prompt in prompts:
                out_png = out_dir / f"{asset_id}_{s_tag}.png"
                info = comfy_run.submit_and_save(
                    base_url=base_url,
                    workflow_path=args.workflow,
                    out_path=out_png,
                    prompt=prompt,
                    seed=args.seed,
                    lora_name=lora_filename,
                    lora_strength=args.strength,
                )
                print(f"  {asset_id}: {info['seconds']}s")
                rendered.append((asset_id, out_png))
            grid_path = out_dir / f"contact_sheet_{s_tag}.jpg"
            make_grid(rendered, grid_path, f"{dataset_id} {step_tag} @{args.strength}")
            print(f"  sheet -> {grid_path}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(0.5)

    if args.compare_steps:
        comp_name = "comparison_" + "_".join(str(s) for s in args.compare_steps) + f"_{s_tag}.jpg"
        comp_path = bench_dir / comp_name
        make_progression_sheet(bench_dir, args.compare_steps, prompts, s_tag, comp_path)
        print(f"Master comparison sheet -> {comp_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
