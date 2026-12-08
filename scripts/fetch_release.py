"""Download and SHA-256 verify Strawberry Hollow LoRA release weights.

Stdlib-only helper for standalone users and HollowForge automation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from lora_common import (
    DEFAULT_COMFY_DIR,
    LORA_ROOT,
    RELEASES_DIR,
    load_active_index,
    resolve_release_manifest,
    sha256_file,
)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "hollow-lora-adapter/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -10
            with tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 10 or downloaded == total:
                            last_pct = pct
                            mb = downloaded / (1024 * 1024)
                            tot_mb = total / (1024 * 1024)
                            print(f"  [download] {mb:.1f} / {tot_mb:.1f} MB ({pct}%)")
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch and verify Strawberry Hollow LoRA weights")
    p.add_argument("--list", action="store_true", help="List available LoRA releases from releases/active.json")
    p.add_argument("--version", default=None, help="Release tag or name (e.g. v1.1, v1_1, v1.0, strawberry-hollow-v1.1)")
    p.add_argument("--dest", type=Path, default=None, help="Optional folder to copy the verified .safetensors into")
    p.add_argument("--install-comfy", action="store_true", help="Copy verified weights into <COMFYUI_DIR>/ComfyUI/models/loras/")
    p.add_argument(
        "--comfy-dir",
        type=Path,
        default=DEFAULT_COMFY_DIR,
        help="ComfyUI installation root when using --install-comfy (default: COMFYUI_DIR env or C:\\AI\\ComfyUI_windows_portable)",
    )
    p.add_argument("--verify-only", action="store_true", help="Verify local releases/<filename> SHA-256 without downloading")
    p.add_argument("--force", action="store_true", help="Re-download even if local file already matches SHA-256")
    args = p.parse_args()

    index = load_active_index()
    if args.list:
        print(f"Repository: {index['repository']} (active: {index['active_tag']} / {index['active_release']})")
        for entry in index.get("available_releases", []):
            marker = "*" if entry["release"] == index["active_release"] else " "
            m = json.loads((LORA_ROOT / entry["manifest"]).read_text(encoding="utf-8"))
            print(f"  {marker} {entry['tag']:<6} {entry['release']:<24} [{entry['status']}]  sha256:{m['sha256'][:12]}...")
        return 0

    manifest, status = resolve_release_manifest(index, args.version)
    filename = manifest["filename"]
    expected_sha = manifest["sha256"].lower()
    expected_size = int(manifest.get("size_bytes", 0))
    download_url = manifest["download_url"]
    local_weights = RELEASES_DIR / filename

    print(f"Target release: {manifest['release']} ({manifest['tag']}, {status})")
    print(f"Expected SHA-256: {expected_sha}")

    need_download = args.force or not local_weights.exists()
    if local_weights.exists() and not args.force:
        actual_sha = sha256_file(local_weights).lower()
        if actual_sha == expected_sha:
            print(f"[OK] Verified existing {local_weights}")
        else:
            if args.verify_only:
                print(f"[FAIL] SHA-256 mismatch for {local_weights}: got {actual_sha}", file=sys.stderr)
                return 1
            print(f"[WARN] Local file hash mismatch ({actual_sha}); re-downloading...")
            need_download = True

    if args.verify_only:
        if not local_weights.exists():
            print(f"[FAIL] Local weights missing for --verify-only: {local_weights}", file=sys.stderr)
            return 1
        return 0

    if need_download:
        print(f"Downloading {download_url} -> {local_weights}")
        download_file(download_url, local_weights)
        if expected_size and local_weights.stat().st_size != expected_size:
            local_weights.unlink(missing_ok=True)
            print(f"[FAIL] Downloaded size mismatch (expected {expected_size} bytes)", file=sys.stderr)
            return 1
        actual_sha = sha256_file(local_weights).lower()
        if actual_sha != expected_sha:
            local_weights.unlink(missing_ok=True)
            print(f"[FAIL] Downloaded SHA-256 mismatch: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
            return 1
        print(f"[OK] Downloaded & verified {local_weights} ({local_weights.stat().st_size:,} bytes)")

    if args.dest is not None:
        args.dest.mkdir(parents=True, exist_ok=True)
        dest_file = args.dest / filename
        shutil.copy2(local_weights, dest_file)
        print(f"[OK] Copied to {dest_file}")

    if args.install_comfy:
        loras_dir = args.comfy_dir / "ComfyUI" / "models" / "loras"
        loras_dir.mkdir(parents=True, exist_ok=True)
        comfy_file = loras_dir / filename
        shutil.copy2(local_weights, comfy_file)
        print(f"[OK] Installed to ComfyUI LoRA folder: {comfy_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
