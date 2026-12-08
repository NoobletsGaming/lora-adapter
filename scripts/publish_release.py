"""Build (if needed), promote, verify, and publish a Strawberry Hollow LoRA release.

Stdlib-only orchestrator (uses AI Toolkit Python only when training is needed).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from build_dataset import build_from_spec, load_spec, validate_spec
from lora_common import (
    DEFAULT_AITK_DIR,
    DEFAULT_COMFY_DIR,
    LORA_ROOT,
    RELEASES_DIR,
    RUNS_DIR,
    WORKFLOW_API_DEFAULT,
    load_active_index,
    normalize_version,
    sha256_file,
)
import smoke_test

REPO_SLUG = "NoobletsGaming/lora-adapter"
DEFAULT_LICENSE = "CC-BY-NC-4.0 (commercial rights reserved to NoobletsGaming)"
DEFAULT_BASE_INFER = "flux-2-klein-4b-fp8.safetensors"


def infer_default_version() -> str:
    """Pick the highest versioned YAML under runs/strawberry_hollow_*.yaml, else active release."""
    candidates: list[tuple[tuple[int, int], str]] = []
    for p in RUNS_DIR.glob("strawberry_hollow_*.yaml"):
        suffix = p.stem.removeprefix("strawberry_hollow_")
        try:
            norm = normalize_version(suffix)
            maj, mino = (int(x) for x in norm["version"].split("."))
            candidates.append(((maj, mino), norm["tag"]))
        except ValueError:
            continue
    if candidates:
        candidates.sort()
        return candidates[-1][1]
    return load_active_index()["active_release"]


def parse_aitk_yaml(yaml_path: Path) -> dict:
    """Lightweight stdlib parser for key AI Toolkit YAML config fields."""
    text = yaml_path.read_text(encoding="utf-8")

    def _str(key: str, default: str = "") -> str:
        m = re.search(rf'^\s*-?\s*{re.escape(key)}:\s*["\']?([^"\'#\r\n]+?)["\']?\s*$', text, re.MULTILINE)
        return m.group(1).strip() if m else default

    def _int(key: str, default: int) -> int:
        val = _str(key)
        return int(val) if val.isdigit() else default

    def _float(key: str, default: float) -> float:
        val = _str(key)
        try:
            return float(val) if val else default
        except ValueError:
            return default

    res_match = re.search(r"^\s*resolution:\s*\[(\d+)\]", text, re.MULTILINE)
    return {
        "name": _str("name"),
        "training_folder": _str("training_folder", "runs"),
        "folder_path": _str("folder_path"),
        "trigger_word": _str("trigger_word", "strawberryhollow"),
        "lora_rank": _int("linear", 32),
        "lora_alpha": _int("linear_alpha", 32),
        "learning_rate": _float("lr", 0.0001),
        "steps": _int("steps", 1000),
        "resolution": int(res_match.group(1)) if res_match else 1024,
        "base_model_train": _str("name_or_path", "black-forest-labs/FLUX.2-klein-base-4B"),
    }


def find_checkpoint(
    run_dir: Path,
    run_name: str,
    release_filename: str,
    step: int | None,
    config_steps: int,
) -> tuple[Path | None, int | None, list[Path]]:
    """Search known checkpoint locations in priority order."""
    searched: list[Path] = []
    if step is not None:
        cands = [
            run_dir / "saved_checkpoints" / f"{run_name}_step{step:04d}.safetensors",
            run_dir / f"{run_name}_{step:09d}.safetensors",
        ]
        if step == config_steps:
            cands.append(run_dir / f"{run_name}.safetensors")
        cands.append(RELEASES_DIR / release_filename)
        for p in cands:
            searched.append(p)
            if p.exists():
                return p, step, searched
        return None, step, searched

    final_ckpt = run_dir / f"{run_name}.safetensors"
    searched.append(final_ckpt)
    if final_ckpt.exists():
        return final_ckpt, config_steps, searched

    saved_re = re.compile(rf"^{re.escape(run_name)}_step(\d+)\.safetensors$")
    stepped: list[tuple[int, Path]] = []
    for p in (run_dir / "saved_checkpoints").glob(f"{run_name}_step*.safetensors"):
        m = saved_re.match(p.name)
        if m:
            stepped.append((int(m.group(1)), p))

    raw_re = re.compile(rf"^{re.escape(run_name)}_(\d+)\.safetensors$")
    for p in run_dir.glob(f"{run_name}_*.safetensors"):
        m = raw_re.match(p.name)
        if m:
            stepped.append((int(m.group(1)), p))

    if stepped:
        stepped.sort()
        best_step, best_path = stepped[-1]
        return best_path, best_step, searched

    rel_ckpt = RELEASES_DIR / release_filename
    searched.append(rel_ckpt)
    if rel_ckpt.exists():
        return rel_ckpt, None, searched

    return None, None, searched


def compute_dataset_revision(dataset_id: str, manifest_csv: Path) -> str:
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        tr = sum(1 for r in rows if r.get("split") == "train")
        ho = sum(1 for r in rows if r.get("split") == "holdout")
        if tr or ho:
            return f"{dataset_id} ({tr} train, {ho} holdout)"
    try:
        sp, sp_path = load_spec(dataset_id)
        counts = validate_spec(sp, sp_path.name)
        return f"{dataset_id} ({counts['train']} train, {counts['holdout']} holdout)"
    except Exception:
        return dataset_id


def compute_mean_abs_lora_up(weights_path: Path) -> float | None:
    try:
        from safetensors.torch import load_file  # type: ignore
    except ImportError:
        return None
    sd = load_file(str(weights_path))
    ups = [v.float().abs().mean().item() for k, v in sd.items() if "lora_up" in k or "lora_B" in k]
    if not ups:
        return None
    return round(sum(ups) / len(ups), 6)


def resolve_aitk_python(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    venv_py = DEFAULT_AITK_DIR / ".venv" / "Scripts" / "python.exe"
    return venv_py if venv_py.exists() else Path(sys.executable)


def upsert_active_index(norm: dict[str, str], manifest_rel: str, activate: bool) -> dict:
    index = load_active_index()
    entries = index.get("available_releases", [])
    existing = next((e for e in entries if e.get("release") == norm["release_name"] or e.get("tag") == norm["tag"]), None)

    if activate:
        for e in entries:
            if e.get("status") == "active":
                e["status"] = "archived"
        index["active_release"] = norm["release_name"]
        index["active_tag"] = norm["tag"]
        index["manifest"] = manifest_rel
        new_status = "active"
    else:
        new_status = "active" if index.get("active_release") == norm["release_name"] else "archived"

    if existing is not None:
        existing["release"] = norm["release_name"]
        existing["tag"] = norm["tag"]
        existing["manifest"] = manifest_rel
        existing["status"] = new_status
    else:
        entries.append(
            {
                "release": norm["release_name"],
                "tag": norm["tag"],
                "manifest": manifest_rel,
                "status": new_status,
            }
        )
    index["available_releases"] = entries
    return index


def update_workflow_default(filename: str, strength: float) -> None:
    wf = json.loads(WORKFLOW_API_DEFAULT.read_text(encoding="utf-8"))
    updated = False
    for node in wf.values():
        if isinstance(node, dict) and node.get("class_type") == "LoraLoaderModelOnly":
            node.setdefault("inputs", {})["lora_name"] = filename
            node["inputs"]["strength_model"] = float(strength)
            updated = True
    if not updated:
        raise RuntimeError(f"No LoraLoaderModelOnly node found in {WORKFLOW_API_DEFAULT}")
    WORKFLOW_API_DEFAULT.write_text(json.dumps(wf, indent=2) + "\n", encoding="utf-8")


def run_cmd(cmd: list[str], cwd: Path = LORA_ROOT, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(cwd), check=check)


def main() -> int:
    p = argparse.ArgumentParser(description="Build (if missing), promote, verify, and publish a LoRA release")
    p.add_argument("version", nargs="?", default=None, help="Release version (e.g. v1.2, v1_2, 1.2). Defaults to latest run YAML.")
    p.add_argument("--step", type=int, default=None, help="Checkpoint step to promote (defaults to final or highest saved step)")
    p.add_argument("--config", type=Path, default=None, help="Override AI Toolkit run YAML path")
    p.add_argument("--notes", type=str, default="", help="Release notes summary")
    p.add_argument("--dataset-revision", type=str, default=None, help="Override dataset_revision description in manifest")
    p.add_argument("--strength", type=float, default=1.0, help="Recommended LoRA inference strength (default: 1.0)")
    p.add_argument("--no-train", action="store_true", help="Fail instead of building dataset/training if checkpoint is missing")
    p.add_argument("--no-activate", action="store_true", help="Publish as archived/non-latest without switching active.json")
    p.add_argument("--install-comfy", action="store_true", help="Copy promoted weights into ComfyUI models/loras/")
    p.add_argument("--comfy-dir", type=Path, default=DEFAULT_COMFY_DIR)
    p.add_argument("--aitk-python", type=Path, default=None, help="Python executable for scripts/run_aitk.py")
    p.add_argument("--skip-git", action="store_true", help="Skip git add/commit/push of release metadata")
    p.add_argument("--skip-github", action="store_true", help="Skip gh release create/upload")
    p.add_argument("--replace", action="store_true", help="Replace an existing GitHub release tag if it already exists")
    p.add_argument("--dry-run", action="store_true", help="Print plan and checks without modifying files, training, or pushing")
    args = p.parse_args()

    raw_ver = args.version or infer_default_version()
    norm = normalize_version(raw_ver)
    release_name = norm["release_name"]
    release_filename = f"{release_name}.safetensors"
    manifest_rel = f"releases/{release_name}.json"
    manifest_path = LORA_ROOT / manifest_rel
    promote_dest = RELEASES_DIR / release_filename
    yaml_path = (
        (args.config if args.config.is_absolute() else (LORA_ROOT / args.config))
        if args.config
        else (RUNS_DIR / f"strawberry_hollow_{norm['slug']}.yaml")
    )

    print(f"=== Publish Snapshot: {release_name} ({norm['tag']}) ===")
    print(f"  YAML config : {yaml_path}")

    if not yaml_path.exists():
        msg = f"Training config not found: {yaml_path}"
        if args.dry_run:
            print(f"[DRY-RUN] {msg}")
            print(f"[DRY-RUN] To build & publish {norm['tag']}, first add:")
            print(f"  1. datasets/specs/{norm['dataset_id']}.json")
            print(f"  2. runs/strawberry_hollow_{norm['slug']}.yaml")
            print(f"[DRY-RUN] Then re-run: python scripts/publish_release.py {norm['tag']}")
            return 0
        raise FileNotFoundError(msg)

    cfg = parse_aitk_yaml(yaml_path)
    run_name = cfg["name"] or f"strawberry_hollow_{norm['slug']}"
    training_folder = Path(cfg["training_folder"])
    if not training_folder.is_absolute():
        training_folder = LORA_ROOT / training_folder
    run_dir = training_folder / run_name
    dataset_train_dir = Path(cfg["folder_path"]) if cfg["folder_path"] else (LORA_ROOT / "datasets" / norm["dataset_id"] / "train")
    if not dataset_train_dir.is_absolute():
        dataset_train_dir = LORA_ROOT / dataset_train_dir
    dataset_manifest_csv = dataset_train_dir.parent / "manifest.csv"

    ckpt, resolved_step, searched = find_checkpoint(run_dir, run_name, release_filename, args.step, cfg["steps"])

    # --- Step 1: Build dataset & train if checkpoint is not yet built ---
    if ckpt is None:
        print("  Checkpoint  : not found yet; snapshot build needed")
        if args.no_train:
            paths_str = "\n    ".join(str(s) for s in searched)
            raise FileNotFoundError(
                f"Snapshot checkpoint not found (--no-train set). Searched:\n    {paths_str}"
            )
        has_pngs = dataset_train_dir.exists() and any(dataset_train_dir.glob("*.png"))
        aitk_py = resolve_aitk_python(args.aitk_python)
        if args.dry_run:
            if not has_pngs:
                print(f"[DRY-RUN] Would build dataset '{norm['dataset_id']}' via build_dataset.py (train dir empty/missing: {dataset_train_dir})")
            else:
                print(f"[DRY-RUN] Dataset already present in {dataset_train_dir}")
            print(f"[DRY-RUN] Would train via: {aitk_py} scripts/run_aitk.py {yaml_path}")
        else:
            if not has_pngs:
                spec, spec_path = load_spec(norm["dataset_id"])
                build_from_spec(spec, spec_path)
            run_cmd([str(aitk_py), str(LORA_ROOT / "scripts" / "run_aitk.py"), str(yaml_path)])
            ckpt, resolved_step, searched = find_checkpoint(run_dir, run_name, release_filename, args.step, cfg["steps"])
            if ckpt is None:
                raise FileNotFoundError(f"Training completed but checkpoint still missing for {run_name} step={args.step}")
    else:
        print(f"  Checkpoint  : FOUND {ckpt} (step={resolved_step})")

    # --- Preserve existing manifest metadata when re-publishing an existing release ---
    prior_manifest: dict = {}
    if manifest_path.exists():
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    activate = not args.no_activate
    final_step = resolved_step or prior_manifest.get("selected_step") or cfg["steps"]
    notes = args.notes or prior_manifest.get("notes") or f"Promoted {release_name} (step {final_step})."
    dataset_rev = args.dataset_revision or prior_manifest.get("dataset_revision") or compute_dataset_revision(norm["dataset_id"], dataset_manifest_csv)
    rel_manifest_csv = str(dataset_manifest_csv.relative_to(LORA_ROOT)).replace("\\", "/") if dataset_manifest_csv.exists() else prior_manifest.get("dataset_manifest")

    if args.dry_run:
        if ckpt is not None:
            print(f"  Size / SHA  : {ckpt.stat().st_size:,} bytes / {sha256_file(ckpt)[:16]}...")
        print(f"[DRY-RUN] Would write {promote_dest} and {manifest_rel} (activate={activate})")
        if activate:
            print(f"[DRY-RUN] Would update releases/active.json -> {norm['tag']} and {WORKFLOW_API_DEFAULT.relative_to(LORA_ROOT)}")
        if args.install_comfy:
            print(f"[DRY-RUN] Would copy to {args.comfy_dir / 'ComfyUI' / 'models' / 'loras' / release_filename}")
        print("[DRY-RUN] Would run smoke_test.run_offline_checks()")
        if not args.skip_git:
            print(f"[DRY-RUN] Would commit release metadata and push origin main")
        if not args.skip_github:
            print(f"[DRY-RUN] Would publish GitHub Release {norm['tag']} to {REPO_SLUG} (--latest={'false' if args.no_activate else 'true'})")
        return 0

    # --- Step 2: Promote weights locally ---
    RELEASES_DIR.mkdir(parents=True, exist_ok=True)
    if ckpt.resolve() != promote_dest.resolve():
        shutil.copy2(ckpt, promote_dest)
        print(f"  [OK] Copied weights -> {promote_dest}")

    saved_archive = run_dir / "saved_checkpoints" / f"{run_name}_step{final_step:04d}.safetensors"
    if not saved_archive.exists() and run_dir.exists():
        saved_archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(promote_dest, saved_archive)

    size_bytes = promote_dest.stat().st_size
    sha256 = sha256_file(promote_dest)
    mean_up = compute_mean_abs_lora_up(promote_dest) or prior_manifest.get("mean_abs_lora_up")

    manifest_data: dict = {
        "release": release_name,
        "version": norm["version"],
        "tag": norm["tag"],
        "filename": release_filename,
        "size_bytes": size_bytes,
        "selected_step": final_step,
        "sha256": sha256,
        "download_url": f"https://github.com/{REPO_SLUG}/releases/download/{norm['tag']}/{release_filename}",
        "base_model_train": cfg["base_model_train"],
        "base_model_infer": prior_manifest.get("base_model_infer", DEFAULT_BASE_INFER),
        "trigger_word": cfg["trigger_word"],
        "recommended_strength": float(args.strength),
        "dataset_revision": dataset_rev,
    }
    if rel_manifest_csv:
        manifest_data["dataset_manifest"] = rel_manifest_csv
    manifest_data.update(
        {
            "training_resolution": cfg["resolution"],
            "lora_rank": cfg["lora_rank"],
            "lora_alpha": cfg["lora_alpha"],
            "learning_rate": cfg["learning_rate"],
        }
    )
    if mean_up is not None:
        manifest_data["mean_abs_lora_up"] = mean_up
    manifest_data.update(
        {
            "workflow_api": "workflows/api/flux2_klein_4b_lora_api.json",
            "license": prior_manifest.get("license", DEFAULT_LICENSE),
            "notes": notes,
        }
    )
    manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [OK] Wrote {manifest_path}")

    index = upsert_active_index(norm, manifest_rel, activate=activate)
    (RELEASES_DIR / "active.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"  [OK] Updated releases/active.json (active={index['active_tag']})")

    if activate:
        update_workflow_default(release_filename, args.strength)
        print(f"  [OK] Updated default LoRA in {WORKFLOW_API_DEFAULT.relative_to(LORA_ROOT)}")

    if args.install_comfy:
        comfy_loras = args.comfy_dir / "ComfyUI" / "models" / "loras"
        comfy_loras.mkdir(parents=True, exist_ok=True)
        shutil.copy2(promote_dest, comfy_loras / release_filename)
        print(f"  [OK] Installed into ComfyUI -> {comfy_loras / release_filename}")

    # --- Step 3: Offline integrity check before touching Git/GitHub ---
    print("\nRunning offline contract & SHA-256 verification...")
    smoke_test.run_offline_checks()

    # --- Step 4: Git commit & push metadata ---
    if not args.skip_git:
        to_stage = [manifest_rel, "releases/active.json", "workflows/api/flux2_klein_4b_lora_api.json"]
        spec_rel = f"datasets/specs/{norm['dataset_id']}.json"
        if (LORA_ROOT / spec_rel).exists():
            to_stage.append(spec_rel)
        to_stage.append(str(yaml_path.relative_to(LORA_ROOT)).replace("\\", "/"))
        run_cmd(["git", "add", *to_stage])
        diff_res = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(LORA_ROOT))
        if diff_res.returncode != 0:
            run_cmd(["git", "commit", "-m", f"Release {release_name} ({norm['tag']}, step {final_step})"])
            run_cmd(["git", "push", "origin", "main"])
        else:
            print("  [git] No metadata changes to commit.")

    # --- Step 5: Publish GitHub Release ---
    if not args.skip_github:
        rel_notes = (
            f"{notes}\n\n"
            f"- **Trigger word:** `{cfg['trigger_word']}` (recommended strength `{args.strength}`)\n"
            f"- **Dataset:** {dataset_rev}\n"
            f"- **Selected step:** `{final_step}`\n"
            f"- **SHA-256:** `{sha256}`\n"
            f"- **License:** {manifest_data['license']}\n\n"
            f"Install with:\n```bash\npython scripts/fetch_release.py --version {norm['tag']} --install-comfy\n```\n"
        )
        exists = subprocess.run(
            ["gh", "release", "view", norm["tag"], "--repo", REPO_SLUG],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0

        if exists:
            if not args.replace:
                raise RuntimeError(
                    f"GitHub Release '{norm['tag']}' already exists on {REPO_SLUG}. Pass --replace to overwrite it."
                )
            run_cmd(["gh", "release", "upload", norm["tag"], str(promote_dest), "--repo", REPO_SLUG, "--clobber"])
            run_cmd(
                [
                    "gh",
                    "release",
                    "edit",
                    norm["tag"],
                    "--repo",
                    REPO_SLUG,
                    "--title",
                    f"Strawberry Hollow LoRA {norm['tag']}",
                    "--notes",
                    rel_notes,
                    f"--latest={'false' if args.no_activate else 'true'}",
                ]
            )
        else:
            run_cmd(
                [
                    "gh",
                    "release",
                    "create",
                    norm["tag"],
                    str(promote_dest),
                    "--repo",
                    REPO_SLUG,
                    "--title",
                    f"Strawberry Hollow LoRA {norm['tag']}",
                    "--notes",
                    rel_notes,
                    f"--latest={'false' if args.no_activate else 'true'}",
                ]
            )
        print(f"\nPublished https://github.com/{REPO_SLUG}/releases/tag/{norm['tag']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
