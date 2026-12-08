import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def wait_for_server(base_url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/system_stats", timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"ComfyUI server at {base_url} did not become ready within {timeout_s}s")


def submit_and_save(
    base_url: str,
    workflow_path: Path,
    out_path: Path,
    prompt: str | None = None,
    seed: int | None = None,
    lora_name: str | None = None,
    lora_strength: float | None = None,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    timeout_s: int = 300,
) -> dict:
    graph = json.loads(workflow_path.read_text(encoding="utf-8"))

    for node_id, node in graph.items():
        ctype = node.get("class_type")
        inputs = node.get("inputs", {})
        if ctype == "CLIPTextEncode" and prompt is not None:
            inputs["text"] = prompt
        elif ctype == "RandomNoise" and seed is not None:
            inputs["noise_seed"] = seed
        elif ctype == "LoraLoaderModelOnly":
            if lora_name is not None:
                inputs["lora_name"] = lora_name
            if lora_strength is not None:
                inputs["strength_model"] = lora_strength
        elif ctype in ("Flux2Scheduler", "EmptyFlux2LatentImage"):
            if width is not None:
                inputs["width"] = width
            if height is not None:
                inputs["height"] = height
            if ctype == "Flux2Scheduler" and steps is not None:
                inputs["steps"] = steps
        elif ctype == "CFGGuider" and cfg is not None:
            inputs["cfg"] = cfg

    payload = json.dumps({"prompt": graph}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI rejected prompt ({e.code}): {body}") from e

    prompt_id = res["prompt_id"]
    deadline = time.time() + timeout_s
    history_entry = None
    while time.time() < deadline:
        with urllib.request.urlopen(f"{base_url}/history/{prompt_id}", timeout=10) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        if prompt_id in hist:
            history_entry = hist[prompt_id]
            break
        time.sleep(0.5)

    if history_entry is None:
        raise TimeoutError(f"Prompt {prompt_id} did not finish within {timeout_s}s")

    status = history_entry.get("status", {})
    if status.get("status_str") == "error":
        raise RuntimeError(f"ComfyUI execution error: {json.dumps(status, indent=2)}")

    elapsed = time.time() - t0
    saved_image = None
    for node_id, out in history_entry.get("outputs", {}).items():
        imgs = out.get("images", [])
        if imgs:
            saved_image = imgs[0]
            break

    if not saved_image:
        raise RuntimeError(f"No output images found in history for {prompt_id}")

    query = urllib.parse.urlencode(
        {
            "filename": saved_image["filename"],
            "subfolder": saved_image.get("subfolder", ""),
            "type": saved_image.get("type", "output"),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base_url}/view?{query}", timeout=30) as resp:
        out_path.write_bytes(resp.read())

    return {"prompt_id": prompt_id, "seconds": round(elapsed, 2), "out": str(out_path)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--workflow", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prompt", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--lora", default=None)
    p.add_argument("--strength", type=float, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--cfg", type=float, default=None)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()

    if args.wait:
        wait_for_server(args.url)

    info = submit_and_save(
        base_url=args.url,
        workflow_path=args.workflow,
        out_path=args.out,
        prompt=args.prompt,
        seed=args.seed,
        lora_name=args.lora,
        lora_strength=args.strength,
        width=args.width,
        height=args.height,
        steps=args.steps,
        cfg=args.cfg,
    )
    print(json.dumps(info))


if __name__ == "__main__":
    main()
