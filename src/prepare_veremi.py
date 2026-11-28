"""Build the VeReMi_Extension (07:00-09:00) subset used in all experiments.

Decision (notes, 8 Nov): sample RECEIVER vehicles from each of the 19 attack files and keep
ALL messages those receivers got, so every (receiver, sender) time series stays intact for
the TCN. Equal message quota per attack file; total ~= paper size (3,146,076).

Output: <DATA>/processed/veremi.parquet, one row per received BSM (type 3):
  ids / grouping (NOT model inputs): attack_file, hour, receiver, sender, sender_pseudo, message_id
  time:  rcv_time, send_time
  kinematics (model inputs): pos_x, pos_y, pos_noise_x, ... hed_noise_y   (z is always 0 -> dropped)
  label: 1 if the SENDER is an attacker vehicle (A!=0 in its trace file name), else 0
Usage: python -m src.prepare_veremi
"""
import io, json, re, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .common import RAW_VEREMI, PROCESSED, SAMPLING_SEED, VEREMI_TARGET_MSGS, save_table, write_log

FNAME = re.compile(r"traceJSON-(\d+)-(\d+)-A(\d+)-")
VEC = ["pos", "pos_noise", "spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise"]


def process_file(args):
    path, quota = args
    attack = path.name.replace("_0709.zip", "")
    rng = np.random.default_rng(SAMPLING_SEED + zlib.crc32(attack.encode()))
    outer = zipfile.ZipFile(path)
    inners, attackers_by_hour, candidates = {}, {}, []
    for h, inner_name in enumerate(sorted(outer.namelist())):
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
        inners[h] = inner
        attackers = set()
        for n in inner.namelist():
            m = FNAME.search(n)
            if m:
                if m.group(3) != "0":
                    attackers.add(int(m.group(1)))
                candidates.append((h, n, int(m.group(1))))
        attackers_by_hour[h] = attackers
    order = rng.permutation(len(candidates))
    rows, chosen, n_msgs = [], [], 0
    for i in order:
        if n_msgs >= quota:
            break
        h, n, receiver = candidates[i]
        att = attackers_by_hour[h]
        got = 0
        for line in inners[h].read(n).splitlines():
            if not line.startswith(b'{"type":3'):
                continue
            j = json.loads(line)
            r = [attack, h, receiver, j["sender"], j["senderPseudo"], j["messageID"],
                 j["rcvTime"], j["sendTime"]]
            for v in VEC:
                r += j[v][:2]
            r.append(int(j["sender"] in att))
            rows.append(r)
            got += 1
        if got:
            chosen.append((h, receiver))
            n_msgs += got
    cols = ["attack_file", "hour", "receiver", "sender", "sender_pseudo", "message_id",
            "rcv_time", "send_time"] + [f"{v}_{a}" for v in VEC for a in "xy"] + ["label"]
    df = pd.DataFrame(rows, columns=cols)
    return attack, df, chosen


def main():
    files = sorted(RAW_VEREMI.glob("*_0709.zip"))
    assert len(files) == 19, f"19 ZIP bekleniyordu, {len(files)} bulundu"
    quota = int(np.ceil(VEREMI_TARGET_MSGS / len(files)))
    parts, receivers = [], {}
    with ProcessPoolExecutor(4) as ex:
        for attack, df, chosen in ex.map(process_file, [(f, quota) for f in files]):
            print(f"{attack:20s} alici={len(chosen):4d} mesaj={len(df):8d} saldiri%={df.label.mean():.3f}", flush=True)
            parts.append(df)
            receivers[attack] = chosen
    df = pd.concat(parts, ignore_index=True)
    for c in ["hour", "label"]:
        df[c] = df[c].astype("int8")
    for c in ["receiver", "sender", "sender_pseudo", "message_id"]:
        df[c] = df[c].astype("int64")
    df["attack_file"] = df["attack_file"].astype("category")
    # chronological order inside every receiver's stream (needed for TCN windows)
    df = df.sort_values(["attack_file", "hour", "receiver", "rcv_time"], kind="stable").reset_index(drop=True)
    out = save_table(df, PROCESSED / "veremi")
    (PROCESSED / "veremi_receivers.json").write_text(json.dumps(receivers))
    write_log("prepare_veremi", dict(
        output=str(out), rows=len(df), attack_rows=int(df.label.sum()),
        normal_rows=int((df.label == 0).sum()), attack_ratio=round(float(df.label.mean()), 4),
        quota_per_file=quota, receivers=sum(len(v) for v in receivers.values()),
        per_file={k: int(v) for k, v in df.attack_file.value_counts().sort_index().items()},
        sampling_seed=SAMPLING_SEED,
        model_input_columns=[c for c in df.columns if c.split("_")[0] in {"pos", "spd", "acl", "hed"}],
        excluded_from_inputs=["attack_file", "hour", "receiver", "sender", "sender_pseudo", "message_id", "label"]))


if __name__ == "__main__":
    main()
