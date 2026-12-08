import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from safetensors.torch import load_file

LORA_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = LORA_ROOT / "runs" / "strawberry_hollow_v1_1"
DEFAULT_COMFY_DIR = Path(os.environ.get("COMFYUI_DIR", r"C:\AI\ComfyUI_windows_portable"))
WORKFLOW = LORA_ROOT / "workflows" / "api" / "flux2_klein_4b_lora_api.json"
PROMPTS_CSV = LORA_ROOT / "benchmarks" / "prompts_v1_1.csv"

sys.path.insert(0, str(LORA_ROOT / "scripts"))
import comfy_run  # noqa: E402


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
    sheet.save(out_jpg, "JPEG", quality=88)


def make_progression_sheet(all_steps: list[int], prompts: list[tuple[str, str, str]], s_tag: str, out_jpg: Path) -> None:
    tile = 260
    label_h = 24
    cols = len(all_steps)
    rows = len(prompts)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (245, 242, 235))
    draw = ImageDraw.Draw(sheet)
    for r, (asset_id, _, _) in enumerate(prompts):
        for c, step in enumerate(all_steps):
            step_tag = f"step{step:04d}"
            img_path = LORA_ROOT / "benchmarks" / "v1.1" / step_tag / f"{asset_id}_{s_tag}.png"
            x0, y0 = c * tile, r * (tile + label_h)
            if img_path.exists():
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    im_rgb.thumbnail((tile - 6, tile - 6), Image.Resampling.LANCZOS)
                    sheet.paste(im_rgb, (x0 + (tile - im_rgb.width) // 2, y0 + (tile - im_rgb.height) // 2))
            draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile + label_h - 1], outline=(210, 205, 195))
            draw.rectangle([x0 + 1, y0 + tile, x0 + tile - 2, y0 + tile + label_h - 2], fill=(232, 228, 220))
            draw.text((x0 + 6, y0 + tile + 5), f"{asset_id} | {step_tag}", fill=(30, 30, 30))
    sheet.save(out_jpg, "JPEG", quality=88)


def resolve_checkpoint(step: int) -> Path:
    saved_dir = RUN_DIR / "saved_checkpoints"
    saved_dir.mkdir(parents=True, exist_ok=True)
    step_tag = f"step{step:04d}"
    archived_ckpt = saved_dir / f"strawberry_hollow_v1_1_{step_tag}.safetensors"
    if archived_ckpt.exists():
        return archived_ckpt

    intermediate = RUN_DIR / f"strawberry_hollow_v1_1_{step:09d}.safetensors"
    latest = RUN_DIR / "strawberry_hollow_v1_1.safetensors"
    if intermediate.exists():
        shutil.copy2(intermediate, archived_ckpt)
        return archived_ckpt
    if latest.exists():
        shutil.copy2(latest, archived_ckpt)
        return archived_ckpt
    raise FileNotFoundError(f"Could not locate checkpoint for step {step}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, nargs="+", required=True)
    p.add_argument("--compare-steps", type=int, nargs="*", default=[250, 500, 750, 1000])
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=127)
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--comfy-dir", type=Path, default=DEFAULT_COMFY_DIR, help="Path to ComfyUI installation (or set COMFYUI_DIR)")
    args = p.parse_args()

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

    prompts = []
    with PROMPTS_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts.append((row["asset_id"], row["category"], row["prompt_v1_1"]))

    s_tag = f"s{int(round(args.strength * 10)):02d}"
    step_loras = []
    for step in args.steps:
        step_tag = f"step{step:04d}"
        archived_ckpt = resolve_checkpoint(step)
        lora_filename = archived_ckpt.name
        comfy_ckpt = comfy_loras / lora_filename
        comfy_loras.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archived_ckpt, comfy_ckpt)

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
        for step, step_tag, lora_filename in step_loras:
            out_dir = LORA_ROOT / "benchmarks" / "v1.1" / step_tag
            out_dir.mkdir(parents=True, exist_ok=True)
            rendered = []
            print(f"--- Rendering {step_tag} ({lora_filename}) ---")
            for asset_id, category, prompt in prompts:
                out_png = out_dir / f"{asset_id}_{s_tag}.png"
                info = comfy_run.submit_and_save(
                    base_url=base_url,
                    workflow_path=WORKFLOW,
                    out_path=out_png,
                    prompt=prompt,
                    seed=args.seed,
                    lora_name=lora_filename,
                    lora_strength=args.strength,
                )
                print(f"  {asset_id}: {info['seconds']}s")
                rendered.append((asset_id, out_png))
            grid_path = out_dir / f"contact_sheet_{s_tag}.jpg"
            make_grid(rendered, grid_path, f"v1.1 {step_tag} @{args.strength}")
            print(f"  sheet -> {grid_path}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    if args.compare_steps:
        comp_name = "comparison_" + "_".join(str(s) for s in args.compare_steps) + f"_{s_tag}.jpg"
        comp_path = LORA_ROOT / "benchmarks" / "v1.1" / comp_name
        make_progression_sheet(args.compare_steps, prompts, s_tag, comp_path)
        print(f"Master comparison sheet -> {comp_path}")


if __name__ == "__main__":
    main()
