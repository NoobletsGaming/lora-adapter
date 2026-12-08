import os
import sys
from pathlib import Path

LORA_ROOT = Path(__file__).resolve().parent.parent
AITK_DIR = Path(os.environ.get("AI_TOOLKIT_DIR", r"C:\AI\ai-toolkit"))
if not AITK_DIR.exists():
    raise FileNotFoundError(
        f"AI Toolkit directory not found at {AITK_DIR}. "
        "Set the AI_TOOLKIT_DIR environment variable to your ai-toolkit checkout."
    )

os.chdir(LORA_ROOT)
sys.path.insert(0, str(AITK_DIR))

import toolkit.dataloader_mixins as dm

# Flux2Klein returns plain PromptEmbeds (not AdvancedPromptEmbeds), so AI Toolkit's
# default TEXT_EMBED_CACHE_BATCH=16 spikes VRAM on 16GB GPUs only to discard the
# batch and fall back to batch=1 anyway. Force batch=1 from the start.
dm.TEXT_EMBED_CACHE_BATCH = 1

import run  # noqa: E402

if __name__ == "__main__":
    run.main()
