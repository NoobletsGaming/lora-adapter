"""Build and validate versioned Strawberry Hollow datasets from declarative JSON specs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

from lora_common import LORA_ROOT, SPECS_DIR, normalize_version, sha256_file

REQUIRED_ITEM_KEYS = ("image_id", "family_id", "category", "split", "src", "caption")


def load_spec(version_or_path: str | None = None, spec_path: Path | None = None) -> tuple[dict, Path]:
    if spec_path is not None:
        resolved = spec_path if spec_path.is_absolute() else (LORA_ROOT / spec_path)
    else:
        if not version_or_path:
            raise ValueError("Provide a dataset version (e.g. v1_1, v1) or --spec <path>")
        norm = normalize_version(version_or_path)
        candidates = [
            SPECS_DIR / f"{norm['dataset_id']}.json",
            SPECS_DIR / f"v{norm['version']}.json",
            SPECS_DIR / f"{norm['slug']}.json",
        ]
        resolved = next((c for c in candidates if c.exists()), candidates[0])

    if not resolved.exists():
        raise FileNotFoundError(f"Dataset spec not found: {resolved}")
    return json.loads(resolved.read_text(encoding="utf-8")), resolved


def validate_spec(spec: dict, spec_label: str = "spec") -> dict[str, int]:
    """Validate spec structure offline: required keys, unique IDs, zero train/holdout family overlap."""
    for key in ("dataset_id", "trigger_word", "items"):
        if key not in spec:
            raise ValueError(f"{spec_label}: missing required top-level key '{key}'")

    trigger = spec["trigger_word"]
    items = spec["items"]
    if not items:
        raise ValueError(f"{spec_label}: 'items' is empty")

    seen_ids: set[str] = set()
    train_families: set[str] = set()
    holdout_families: set[str] = set()
    counts = {"train": 0, "holdout": 0, "smoke": 0}

    for idx, item in enumerate(items):
        for k in REQUIRED_ITEM_KEYS:
            if not item.get(k):
                raise ValueError(f"{spec_label}: item #{idx} missing/empty '{k}'")
        img_id = item["image_id"]
        if img_id in seen_ids:
            raise ValueError(f"{spec_label}: duplicate image_id '{img_id}'")
        seen_ids.add(img_id)

        split = item["split"]
        if split not in ("train", "holdout"):
            raise ValueError(f"{spec_label}: invalid split '{split}' on '{img_id}'")
        counts[split] += 1

        if trigger not in item["caption"]:
            raise ValueError(f"{spec_label}: caption for '{img_id}' missing trigger '{trigger}'")

        fam = item["family_id"]
        if split == "train":
            train_families.add(fam)
        else:
            holdout_families.add(fam)

        if item.get("smoke"):
            if split != "train":
                raise ValueError(f"{spec_label}: smoke item '{img_id}' must belong to train split")
            counts["smoke"] += 1

    overlap = sorted(train_families & holdout_families)
    if overlap:
        raise ValueError(f"{spec_label}: family leakage across train & holdout splits: {overlap}")

    return counts


def build_from_spec(
    spec: dict,
    spec_path: Path,
    source_dir: Path | None = None,
    clean: bool = False,
    skip_prompts: bool = False,
) -> Path:
    counts = validate_spec(spec, spec_path.name)
    dataset_id = spec["dataset_id"]
    out_root = LORA_ROOT / "datasets" / dataset_id
    train_dir = out_root / "train"
    holdout_dir = out_root / "holdout"
    smoke_dir = out_root / "smoke"

    if source_dir is None:
        env_var = spec.get("default_source_env")
        default_rel = spec.get("default_source_rel", "originals")
        if env_var and os.environ.get(env_var):
            source_dir = Path(os.environ[env_var])
        else:
            source_dir = LORA_ROOT / default_rel

    if not source_dir.exists():
        raise FileNotFoundError(
            f"Source art directory not found: {source_dir}. "
            "Populate originals/ or pass --source-dir <path>."
        )

    if clean and out_root.exists():
        shutil.rmtree(out_root)

    train_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)
    has_smoke = bool(spec.get("has_smoke_split")) or counts["smoke"] > 0
    if has_smoke:
        smoke_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    cat_counts: dict[str, int] = {}
    source_type = spec.get("source_type")
    src_prefix = source_dir.name

    for item in spec["items"]:
        src_path = source_dir / item["src"]
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source image: {src_path}")

        dest_dir = train_dir if item["split"] == "train" else holdout_dir
        dest_img = dest_dir / f"{item['image_id']}.png"
        dest_txt = dest_dir / f"{item['image_id']}.txt"

        shutil.copy2(src_path, dest_img)
        dest_txt.write_text(item["caption"], encoding="utf-8", newline="\n")

        if item["split"] == "train":
            cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1
            if item.get("smoke"):
                shutil.copy2(src_path, smoke_dir / f"{item['image_id']}.png")
                (smoke_dir / f"{item['image_id']}.txt").write_text(
                    item["caption"], encoding="utf-8", newline="\n"
                )

        row: dict[str, str] = {
            "image_id": item["image_id"],
            "family_id": item["family_id"],
            "category": item["category"],
            "split": item["split"],
        }
        if has_smoke:
            row["in_smoke"] = "yes" if item.get("smoke") else "no"
        if source_type:
            row["source_type"] = source_type
        row["source_relpath"] = f"{src_prefix}/{item['src']}"
        row["dataset_relpath"] = str(dest_img.relative_to(LORA_ROOT)).replace("\\", "/")
        row["sha256"] = sha256_file(dest_img)
        row["caption_preview"] = item["caption"][:80] + "..."
        manifest_rows.append(row)

    manifest_path = out_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    prompts_rel = spec.get("prompts_csv")
    prompts = spec.get("benchmark_prompts")
    if prompts_rel and prompts and not skip_prompts:
        prompts_path = LORA_ROOT / prompts_rel
        prompts_path.parent.mkdir(parents=True, exist_ok=True)
        col = spec.get("prompts_column", f"prompt_{dataset_id.replace('.', '_')}")
        with prompts_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["asset_id", "category", col])
            writer.writerows(prompts)

    print(f"Dataset {dataset_id} built successfully:")
    print(f"  train:   {counts['train']} image+caption pairs -> {train_dir}")
    for cat in sorted(cat_counts):
        print(f"    - {cat}: {cat_counts[cat]}")
    print(f"  holdout: {counts['holdout']} image+caption pairs -> {holdout_dir}")
    if has_smoke:
        print(f"  smoke:   {counts['smoke']} image+caption pairs -> {smoke_dir}")
    print(f"  manifest -> {manifest_path}")
    if prompts_rel and prompts and not skip_prompts:
        print(f"  prompts  -> {LORA_ROOT / prompts_rel}")

    return manifest_path


def list_specs() -> int:
    specs = sorted(SPECS_DIR.glob("*.json"))
    if not specs:
        print(f"No dataset specs found in {SPECS_DIR}")
        return 0
    print(f"Dataset specs in {SPECS_DIR}:")
    for sp_path in specs:
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
        c = validate_spec(sp, sp_path.name)
        smoke_note = f", smoke={c['smoke']}" if c["smoke"] else ""
        print(f"  - {sp['dataset_id']:<8} (v{sp.get('version', '?')})  train={c['train']}, holdout={c['holdout']}{smoke_note}  [{sp_path.name}]")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Build or validate a Strawberry Hollow training dataset from datasets/specs/")
    p.add_argument("version", nargs="?", default=None, help="Dataset version (e.g. v1_1, v1.1, v1, v1.0)")
    p.add_argument("--spec", type=Path, default=None, help="Explicit path to a dataset spec JSON file")
    p.add_argument("--list", action="store_true", help="List and validate all specs under datasets/specs/")
    p.add_argument("--validate-only", action="store_true", help="Validate spec integrity without requiring source PNGs")
    p.add_argument("--source-dir", type=Path, default=None, help="Override source artwork root (default: originals/)")
    p.add_argument("--clean", action="store_true", help="Remove existing datasets/<id>/ before building")
    p.add_argument("--skip-prompts", action="store_true", help="Do not overwrite benchmarks/prompts*.csv")
    args = p.parse_args()

    if args.list:
        return list_specs()

    spec, spec_path = load_spec(args.version, args.spec)
    counts = validate_spec(spec, spec_path.name)
    if args.validate_only:
        print(
            f"[OK] {spec_path.name}: valid spec "
            f"(train={counts['train']}, holdout={counts['holdout']}, smoke={counts['smoke']})"
        )
        return 0

    build_from_spec(
        spec,
        spec_path,
        source_dir=args.source_dir,
        clean=args.clean,
        skip_prompts=args.skip_prompts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
