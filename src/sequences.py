"""Numeric per-step features and causal windows for the TCN branch.

Sequences (decision 8 Nov):
  VeReMi : one sequence per (attack_file, hour, receiver, sender), ordered by rcv_time
  ToN-IoT: one sequence per src_ip, ordered by ts
A window for row t = the last K rows of its sequence ending at t (causal: only the past).
Identifiers / time stamps are used ONLY for grouping and ordering, never as features; the
time GAP between consecutive messages of a sequence (dt) is a feature.
"""
import numpy as np
import pandas as pd

K = 10

VEREMI_NUM = [f"{v}_{a}" for v in ["pos", "pos_noise", "spd", "spd_noise", "acl", "acl_noise",
                                   "hed", "hed_noise"] for a in "xy"]
TON_LOG = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
           "dst_pkts", "dst_ip_bytes", "http_trans_depth", "http_request_body_len",
           "http_response_body_len"]
TON_RAW = ["dns_qclass", "dns_qtype", "dns_rcode", "http_status_code"]
TON_PORTS = ["src_port", "dst_port"]
TON_ONEHOT = {"proto": ["tcp", "udp", "icmp"],
              "conn_state": ["S0", "SF", "REJ", "OTH", "RSTR", "RSTO", "SH", "S1", "RSTOS0",
                             "S3", "SHR", "S2", "RSTRH"]}


def _num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(np.float64)


def group_and_time(df, dataset):
    if dataset == "veremi":
        gid = df.groupby(["attack_file", "hour", "receiver", "sender"], observed=True, sort=False).ngroup().to_numpy()
        t = df["rcv_time"].to_numpy(np.float64)
    else:
        gid = df.groupby("src_ip", sort=False).ngroup().to_numpy()
        t = df["ts"].to_numpy(np.float64)
    return gid, t


def step_features(df, dataset, gid, t):
    """Per-row numeric vector (before standardisation)."""
    order = np.lexsort((np.arange(len(df)), t, gid))
    dt = np.zeros(len(df))
    same = gid[order][1:] == gid[order][:-1]
    dt[order[1:]] = np.where(same, t[order][1:] - t[order][:-1], 0.0)
    if dataset == "veremi":
        cols = [df[c].to_numpy(np.float64) for c in VEREMI_NUM]
        cols += [np.log1p(np.clip(dt, 0, None)),
                 (df["rcv_time"] - df["send_time"]).to_numpy(np.float64)]
        names = VEREMI_NUM + ["log_dt", "rcv_minus_send"]
    else:
        cols = [np.log1p(np.clip(_num(df[c]), 0, None)) for c in TON_LOG]
        cols += [_num(df[c]) for c in TON_RAW]
        cols += [_num(df[c]) / 65535.0 for c in TON_PORTS]
        names = [f"log_{c}" for c in TON_LOG] + TON_RAW + [f"{c}_scaled" for c in TON_PORTS]
        for col, vals in TON_ONEHOT.items():
            v = df[col].astype(str).to_numpy()
            for val in vals:
                cols.append((v == val).astype(np.float64)); names.append(f"{col}={val}")
        cols.append(np.log1p(np.clip(dt, 0, None))); names.append("log_dt")
    return np.stack(cols, 1).astype(np.float32), names


def window_index(gid, t, rows, k=K):
    """(len(rows), k) matrix of row ids; window of rows[i] built ONLY from `rows` (others invisible).
    Column k-1 is the row itself, earlier columns its predecessors in the same sequence, -1 = padding."""
    rows = np.asarray(rows)
    o = rows[np.lexsort((rows, t[rows], gid[rows]))]          # sorted by (group, time)
    g = gid[o]
    W = np.full((len(o), k), -1, dtype=np.int64)
    W[:, k - 1] = o
    for lag in range(1, k):
        ok = np.zeros(len(o), dtype=bool)
        ok[lag:] = g[lag:] == g[:-lag]
        W[lag:, k - 1 - lag] = np.where(ok[lag:], o[:-lag], -1)
    pos = np.empty(len(gid), dtype=np.int64)
    pos[o] = np.arange(len(o))
    return W[pos[rows]]
