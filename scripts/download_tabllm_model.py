"""Download google/flan-t5-base once (retries; plain HTTP instead of the 'xet' protocol, which failed 9 Nov)."""
import os, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from huggingface_hub import snapshot_download
for attempt in range(1, 11):
    try:
        p = snapshot_download("google/flan-t5-base",
                              allow_patterns=["config.json", "model.safetensors", "spiece.model", "tokenizer.json",
                                              "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"])
        print("Model hazir:", p); break
    except Exception as e:
        print(f"Deneme {attempt}/10 basarisiz: {str(e)[:200]} -> 15 sn sonra tekrar"); time.sleep(15)
else:
    raise SystemExit("Model indirilemedi")
