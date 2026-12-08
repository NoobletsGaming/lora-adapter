"""CPU-only smoke test for Strawberry Hollow lora-adapter contracts, specs & configs.

Runs completely offline with Python stdlib only (no GPU or weights required).
Pass --live to also run 1 fixed generation test against a running ComfyUI server.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

from build_dataset import validate_spec
from lora_common import LORA_ROOT, RELEASES_DIR, RUNS_DIR, SPECS_DIR, load_active_index, sha256_file

REQUIRED_RELEASE_KEYS = (
    "release",
    "tag",
    "filename",
    "sha256",
    "download_url",
    "trigger_word",
    "recommended_strength",
    "workflow_api",
)
PERSONAL_PATH_RE = re.compile(r"([A-Za-z]:[/\\]Users[/\\])", re.IGNORECASE)
LIVE_SMOKE_PROMPT = (
    "strawberryhollow. A tiny fairy woodland mailbox carved from a curved honey wood log "
    "on a mossy twig post, topped with a shingled leaf lid and a tiny brass flag, "
    "single complete asset, elevated three-quarter view against a plain warm ivory background."
)


def run_offline_checks() -> dict:
    active = load_active_index()
    for key in ("schema_version", "repository", "active_release", "active_tag", "manifest", "available_releases"):
        assert key in active, f"releases/active.json missing key: {key}"

    active_manifest_path = LORA_ROOT / active["manifest"]
    assert active_manifest_path.exists(), f"Missing active manifest: {active_manifest_path}"

    manifests: dict[str, dict] = {}
    for entry in active["available_releases"]:
        mp = LORA_ROOT / entry["manifest"]
        assert mp.exists(), f"Missing manifest listed in active.json: {mp}"
        m = json.loads(mp.read_text(encoding="utf-8"))
        for key in REQUIRED_RELEASE_KEYS:
            assert key in m and m[key] not in ("", None), f"{mp.name} missing key: {key}"
        wf_path = LORA_ROOT / m["workflow_api"]
        assert wf_path.exists(), f"{mp.name} points to missing workflow_api: {wf_path}"
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        ctypes = {node.get("class_type") for node in wf.values() if isinstance(node, dict)}
        for req_node in ("CLIPTextEncode", "LoraLoaderModelOnly", "RandomNoise"):
            assert req_node in ctypes, f"{wf_path.name} missing ComfyUI node class_type: {req_node}"
        manifests[m["release"]] = m
    print(f"[OK] Release index & manifests ({len(manifests)} releases + workflow API nodes valid)")

    specs = sorted(SPECS_DIR.glob("*.json"))
    assert specs, f"No dataset specs found under {SPECS_DIR}"
    for sp_path in specs:
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
        validate_spec(sp, sp_path.name)
    print(f"[OK] Dataset specs valid ({len(specs)} specs, zero family overlap or duplicate IDs)")

    yamls = sorted(RUNS_DIR.glob("*.yaml"))
    assert yamls, "No training YAML configs found under runs/"
    for yp in yamls:
        text = yp.read_text(encoding="utf-8")
        m = PERSONAL_PATH_RE.search(text)
        assert not m, f"Personal local path found in {yp.name}: {m.group(0)}"
        assert 'trigger_word: "strawberryhollow"' in text, f"{yp.name} missing trigger_word"
    print(f"[OK] Training configs clean ({len(yamls)} YAML files, zero personal paths)")

    for csv_name, col in (("prompts.csv", "prompt_v1"), ("prompts_v1_1.csv", "prompt_v1_1")):
        cp = LORA_ROOT / "benchmarks" / csv_name
        assert cp.exists(), f"Missing benchmark CSV: {cp}"
        with cp.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows and all((r.get(col) or "").strip() for r in rows), f"{csv_name} has empty {col} rows"
    print("[OK] Benchmark prompt CSVs parsed cleanly")

    active_m = manifests[active["active_release"]]
    weights_path = RELEASES_DIR / active_m["filename"]
    if weights_path.exists():
        actual = sha256_file(weights_path).lower()
        expected = active_m["sha256"].lower()
        assert actual == expected, f"SHA-256 mismatch on {weights_path}: got {actual}, expected {expected}"
        print(f"[OK] Local active weights verified ({weights_path.name}, sha256={actual[:12]}...)")
    else:
        print(f"[SKIP] Active weights not present locally ({weights_path.name}); run scripts/fetch_release.py to download")

    return active_m


def run_live_comfy_smoke(active_m: dict, url: str, out_path: Path) -> None:
    weights_path = RELEASES_DIR / active_m["filename"]
    if not weights_path.exists():
        print(
            f"[WARN] {weights_path} not in local releases/; assuming {active_m['filename']} is already in ComfyUI/models/loras/"
        )
    cmd = [
        sys.executable,
        str(LORA_ROOT / "scripts" / "comfy_run.py"),
        "--url",
        url,
        "--workflow",
        str(LORA_ROOT / active_m["workflow_api"]),
        "--out",
        str(out_path),
        "--prompt",
        LIVE_SMOKE_PROMPT,
        "--seed",
        "127",
        "--lora",
        active_m["filename"],
        "--strength",
        str(active_m["recommended_strength"]),
        "--wait",
    ]
    subprocess.run(cmd, check=True)
    assert out_path.exists() and out_path.stat().st_size > 10_000, f"Smoke output missing or too small: {out_path}"
    print(f"[OK] Live ComfyUI smoke image saved -> {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description="Strawberry Hollow lora-adapter smoke test")
    p.add_argument("--live", action="store_true", help="Also run 1 live inference check against running ComfyUI")
    p.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server URL for --live")
    p.add_argument("--out", type=Path, default=LORA_ROOT / "benchmarks" / "smoke_test_out.png")
    args = p.parse_args()

    active_m = run_offline_checks()
    if args.live:
        run_live_comfy_smoke(active_m, args.url, args.out)
    print("\nSmoke test PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
