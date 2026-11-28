"""Build the ToN-IoT (Network, processed) subset used in all experiments.

Decision (notes, 8 Nov): sample from the WHOLE time range (attacks occur in phases, so any
contiguous window would contain only 1-2 attack types). Keep ALL normal flows + a balanced
quota per attack type; total = paper size (2,690,120). The `ts` column is kept so that the
TCN can build per-source-IP sequences in time order.

Columns: 44 features (ts ... weird_notice), + label (0/1) + type (attack name).
`type` is for analysis only and is NEVER a model input (it reveals the label).
Usage: python -m src.prepare_ton
"""
import numpy as np
import pandas as pd
from .common import RAW_TON, PROCESSED, SAMPLING_SEED, TON_TARGET_ROWS, save_table, write_log

# Official per-type totals (Statistics of Network Records.xlsx), verified by our own count on 8 Nov.
TOTALS = {"normal": 796_380, "scanning": 7_140_161, "ddos": 6_165_008, "dos": 3_375_328,
          "xss": 2_108_944, "password": 1_718_568, "backdoor": 508_116, "injection": 452_659,
          "ransomware": 72_805, "mitm": 1_052}


def quotas():
    """All normal; attack budget split equally, small types taken whole (water-filling)."""
    budget = TON_TARGET_ROWS - TOTALS["normal"]
    att = {k: v for k, v in TOTALS.items() if k != "normal"}
    q, left = {}, dict(att)
    while left:
        share = budget / len(left)
        small = {k: v for k, v in left.items() if v <= share}
        if not small:
            base, extra = divmod(int(budget), len(left))
            for i, k in enumerate(sorted(left)):
                q[k] = base + (1 if i < extra else 0)
            break
        for k, v in small.items():
            q[k] = v; budget -= v; del left[k]
    q["normal"] = TOTALS["normal"]
    return q


def main():
    q = quotas()
    rng = np.random.default_rng(SAMPLING_SEED)
    # Exact-size sampling without loading 22M rows: decide, per type, WHICH global row
    # positions to keep, then stream the files once.
    keep_pos = {t: np.sort(rng.choice(TOTALS[t], size=q[t], replace=False)) for t in TOTALS}
    seen = {t: 0 for t in TOTALS}
    files = sorted(RAW_TON.glob("Network_dataset_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
    assert len(files) == 23, f"23 CSV bekleniyordu, {len(files)} bulundu"
    parts = []
    for f in files:
        df = pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        # Network_dataset_6.csv alone carries an extra Zeek connection id column `uid`
        # (found 8 Nov). It is an identifier, not a feature, and missing elsewhere -> drop.
        df = df.drop(columns=["uid"], errors="ignore")
        mask = np.zeros(len(df), dtype=bool)
        for t, idx in df.groupby("type").indices.items():
            pos = seen[t] + np.arange(len(idx))
            lo, hi = np.searchsorted(keep_pos[t], [pos[0], pos[-1] + 1])
            mask[idx[np.isin(pos, keep_pos[t][lo:hi])]] = True
            seen[t] += len(idx)
        parts.append(df[mask])
        print(f"{f.name}: {mask.sum():7d} / {len(df)} satir secildi", flush=True)
    assert seen == TOTALS, f"Beklenmeyen satir sayilari: {seen}"
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = df["ts"].astype("int64")
    df["label"] = df["label"].astype("int8")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    out = save_table(df, PROCESSED / "ton")
    features = [c for c in df.columns if c not in ("label", "type")]
    assert len(features) == 44, f"44 ozellik bekleniyordu, {len(features)} var: {features}"
    write_log("prepare_ton", dict(
        output=str(out), rows=len(df), n_features=len(features), features=features,
        attack_rows=int(df.label.sum()), normal_rows=int((df.label == 0).sum()),
        attack_ratio=round(float(df.label.mean()), 4),
        per_type={k: int(v) for k, v in df["type"].value_counts().items()},
        quotas=q, sampling_seed=SAMPLING_SEED,
        excluded_from_inputs=["label", "type"]))


if __name__ == "__main__":
    main()
