"""Create the train/test splits ONCE; every experiment (M1-M4) reads these same files.

Protocol (Frimpong et al., 2025, Sec. 4.2-4.3): 80/20 stratified hold-out, repeated with 5
random seeds, results averaged. No validation set is described in the paper; if a model needs
early stopping, its validation part is carved out of the TRAINING indices only.
Output: <DATA>/splits/<dataset>_seed<k>.npz with train_idx, test_idx (row positions in
processed/<dataset>.parquet) + a fingerprint so later stages can verify they use the same data.
Usage: python -m src.make_splits
"""
import hashlib
import numpy as np
from sklearn.model_selection import train_test_split
from .common import PROCESSED, SPLITS, SEEDS, TRAIN_FRACTION, load_table, write_log


def fingerprint(df):
    h = hashlib.sha256()
    h.update(str(len(df)).encode())
    h.update(np.ascontiguousarray(df["label"].to_numpy()).tobytes())
    return h.hexdigest()[:16]


def main():
    SPLITS.mkdir(parents=True, exist_ok=True)
    log = {}
    for name in ["veremi", "ton"]:
        df = load_table(PROCESSED / name)
        y = df["label"].to_numpy()
        fp = fingerprint(df)
        log[name] = {"rows": len(df), "fingerprint": fp, "seeds": {}}
        for s in SEEDS:
            tr, te = train_test_split(np.arange(len(df)), train_size=TRAIN_FRACTION,
                                      stratify=y, random_state=s, shuffle=True)
            tr.sort(); te.sort()
            np.savez_compressed(SPLITS / f"{name}_seed{s}.npz", train_idx=tr, test_idx=te,
                                fingerprint=fp)
            log[name]["seeds"][s] = dict(train=len(tr), test=len(te),
                                         train_attack_ratio=round(float(y[tr].mean()), 4),
                                         test_attack_ratio=round(float(y[te].mean()), 4))
    write_log("make_splits", log)


if __name__ == "__main__":
    main()
