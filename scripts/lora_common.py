"""Shared paths, version normalization, hashing, and release manifest helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

LORA_ROOT = Path(__file__).resolve().parent.parent
RELEASES_DIR = LORA_ROOT / "releases"
ACTIVE_MANIFEST = RELEASES_DIR / "active.json"
SPECS_DIR = LORA_ROOT / "datasets" / "specs"
RUNS_DIR = LORA_ROOT / "runs"
WORKFLOW_API_DEFAULT = LORA_ROOT / "workflows" / "api" / "flux2_klein_4b_lora_api.json"

DEFAULT_COMFY_DIR = Path(os.environ.get("COMFYUI_DIR", r"C:\AI\ComfyUI_windows_portable"))
DEFAULT_AITK_DIR = Path(os.environ.get("AI_TOOLKIT_DIR", r"C:\AI\ai-toolkit"))

_VER_RE = re.compile(
    r"^(?:strawberry-hollow-)?v?(?P<major>\d+)(?:[._](?P<minor>\d+))?$",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_version(raw: str) -> dict[str, str]:
    """Normalize a version token (e.g. 'v1', 'v1_1', '1.1', 'strawberry-hollow-v1.1')."""
    token = raw.strip()
    m = _VER_RE.match(token)
    if not m:
        raise ValueError(
            f"Unrecognized version format '{raw}'. Expected e.g. v1, v1.0, v1_1, v1.1, or 1.2."
        )
    major = m.group("major")
    minor = m.group("minor") if m.group("minor") is not None else "0"
    version = f"{major}.{minor}"
    tag = f"v{version}"
    if minor == "0" and major == "1":
        dataset_id = "v1"
        slug = "v1"
        release_name = "strawberry-hollow-v1"
    else:
        dataset_id = f"v{version}"
        slug = f"v{major}_{minor}"
        release_name = f"strawberry-hollow-v{version}"
    return {
        "version": version,
        "tag": tag,
        "dataset_id": dataset_id,
        "slug": slug,
        "release_name": release_name,
    }


def load_active_index() -> dict:
    """Load releases/active.json."""
    if not ACTIVE_MANIFEST.exists():
        raise FileNotFoundError(f"Missing release index: {ACTIVE_MANIFEST}")
    return json.loads(ACTIVE_MANIFEST.read_text(encoding="utf-8"))


def resolve_release_manifest(index: dict, version: str | None) -> tuple[dict, str]:
    """Resolve a release manifest dict + status by tag, release name, or normalized version."""
    target = version or index["active_release"]
    if target == "active":
        target = index["active_release"]

    candidates = {target}
    try:
        norm = normalize_version(target)
        candidates.update({norm["version"], norm["tag"], norm["release_name"], norm["dataset_id"]})
    except ValueError:
        pass

    for entry in index.get("available_releases", []):
        manifest_path = LORA_ROOT / entry["manifest"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry_keys = {
            entry.get("release", ""),
            entry.get("tag", ""),
            manifest.get("version", ""),
        }
        if candidates & entry_keys:
            return manifest, entry.get("status", "unknown")

    known = ", ".join(f"{e['tag']} ({e['release']})" for e in index.get("available_releases", []))
    raise ValueError(f"Unknown release '{target}'. Available releases: {known}")
