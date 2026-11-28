"""Shared paths and helpers. Large data lives outside OneDrive (ACIDS_DATA, default C:/acids_data)."""
import json, os, platform, sys, time
from pathlib import Path

DATA = Path(os.environ.get("ACIDS_DATA", "C:/acids_data"))
RAW_VEREMI = DATA / "raw" / "veremi_ext_0709"
RAW_TON = DATA / "raw" / "ton_iot" / "Processed_Network_dataset" / "Processed_Network_dataset"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
EMB = DATA / "embeddings"
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

# Protocol from Frimpong et al. (2025), Sec. 4.2-4.3: 80/20 stratified hold-out, 5 repetitions.
TRAIN_FRACTION = 0.80
SEEDS = [0, 1, 2, 3, 4]          # paper does not report its seeds -> our choice
SAMPLING_SEED = 42               # seed for building the dataset subsets (fixed once)

# Paper sizes (used as sampling targets, see notes for why they cannot be matched exactly)
VEREMI_TARGET_MSGS = 3_146_076
TON_TARGET_ROWS = 2_690_120


def save_table(df, path: Path):
    """Parquet when pyarrow is available (normal case), pickle otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
        return path.with_suffix(".parquet")
    except ImportError:
        df.to_pickle(path.with_suffix(".pkl"))
        return path.with_suffix(".pkl")


def load_table(path: Path):
    import pandas as pd
    p = path.with_suffix(".parquet")
    return pd.read_parquet(p) if p.exists() else pd.read_pickle(path.with_suffix(".pkl"))


def write_log(name: str, info: dict):
    """Every preparation step leaves a JSON record for the Reproducibility section."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    info = dict(info, python=sys.version.split()[0], platform=platform.platform(),
                written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (RESULTS / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, indent=2, ensure_ascii=False))


def keep_awake():
    """10 Nov: ask Windows not to sleep while this process runs (the computer slept on 9 Nov and
    stopped the overnight run). No effect on other systems; released automatically at exit."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass
