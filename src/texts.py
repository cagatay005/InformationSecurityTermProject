"""Row -> text for the RoBERTa branch (log-style, text/categorical content only).

Decision (notes, 8 Nov): RoBERTa reads only textual/categorical 'log' content; the TabLLM
branch (M2-M4) will read the full row (numbers included) as natural-language sentences with a
different language model. Identifiers and time are never part of any input:
  ToN-IoT : ts, src_ip, dst_ip excluded (attack phases / fixed attacker IPs leak the label)
  VeReMi  : receiver, sender, sender_pseudo, message_id, attack_file, hour, times excluded
"""
import numpy as np
import pandas as pd

TON_TEXT_FIELDS = ["proto", "service", "conn_state", "dns_query", "dns_qclass", "dns_qtype",
                   "dns_rcode", "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version",
                   "ssl_cipher", "ssl_resumed", "ssl_established", "ssl_subject", "ssl_issuer",
                   "http_method", "http_uri", "http_referrer", "http_version", "http_status_code",
                   "http_user_agent", "http_orig_mime_types", "http_resp_mime_types",
                   "weird_name", "weird_addl", "weird_notice"]
TON_EXCLUDED = ["ts", "src_ip", "dst_ip", "label", "type"]
VEREMI_VECS = ["pos", "pos_noise", "spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise"]


def ton_texts(df: pd.DataFrame) -> pd.Series:
    """'proto=tcp service=http conn_state=SF http_method=GET http_uri=/index.php ...' ('-' and 0 placeholders skipped)."""
    out = None
    for c in TON_TEXT_FIELDS:
        v = df[c].astype(str)
        part = pd.Series(np.where(v.isin(["-", "", "0", "nan"]), "", c + "=" + v + " "), index=df.index)
        out = part if out is None else out + part
    return out.str.strip().replace("", "empty")


def veremi_texts(df: pd.DataFrame) -> pd.Series:
    """'BSM pos=(964.23,903.76) pos_noise=(4.13,3.92) spd=(-0.04,-0.03) ...' (2 decimals)."""
    s = pd.Series("BSM", index=df.index)
    for v in VEREMI_VECS:
        s = s + " " + v + "=(" + df[f"{v}_x"].round(2).astype(str) + "," + df[f"{v}_y"].round(2).astype(str) + ")"
    return s


# ---------------- TabLLM branch (M2-M4), decision 9 Nov ----------------
# TabLLM (Hegselmann et al., AISTATS 2023) serialises a table row with its "text template":
# one sentence "The <column> is <value>." per feature, numbers included. We use the same template
# for the FULL row (all features, unlike the log-style RoBERTa text). Missing values ('-', '', nan)
# are skipped. Identifiers, time stamps and the label are excluded exactly as for RoBERTa.
TON_TABLLM_NAMES = {"src_port": "source port", "dst_port": "destination port", "proto": "protocol",
                    "conn_state": "connection state", "src_bytes": "source bytes",
                    "dst_bytes": "destination bytes", "src_pkts": "source packets",
                    "dst_pkts": "destination packets", "src_ip_bytes": "source IP bytes",
                    "dst_ip_bytes": "destination IP bytes"}
VEREMI_TABLLM = [(f"{v}_{a}", f"{name} {a}")
                 for v, name in [("pos", "position"), ("pos_noise", "position noise"), ("spd", "speed"),
                                 ("spd_noise", "speed noise"), ("acl", "acceleration"),
                                 ("acl_noise", "acceleration noise"), ("hed", "heading"),
                                 ("hed_noise", "heading noise")] for a in "xy"]
MISSING = ["-", "", "nan", "None", "<NA>"]


def _fmt(s: pd.Series, dec: int) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        v = s.astype(float).round(dec) + 0.0          # + 0.0 turns -0.0 into 0.0 ('-0' in the text)
        txt = v.astype(str).str.replace(r"\.0$", "", regex=True)
        return txt.where(v.notna(), "")
    return s.astype(str)


def tabllm_columns(df: pd.DataFrame, dataset: str):
    if dataset == "veremi":
        return VEREMI_TABLLM + [("_delay_ms", "message delay in ms")]
    return [(c, TON_TABLLM_NAMES.get(c, c.replace("_", " "))) for c in df.columns if c not in TON_EXCLUDED]


def tabllm_texts(df: pd.DataFrame, dataset: str) -> pd.Series:
    """'The position x is 964.23. The position y is 903.76. ...' / 'The protocol is tcp. The duration is 0.0012. ...'"""
    if dataset == "veremi":
        df = df.assign(_delay_ms=((df["rcv_time"] - df["send_time"]) * 1000).round(3))
    dec = 2 if dataset == "veremi" else 4
    out = pd.Series("", index=df.index)
    for c, name in tabllm_columns(df, dataset):
        v = _fmt(df[c], 3 if c == "_delay_ms" else dec)
        out = out + pd.Series(np.where(v.isin(MISSING), "", "The " + name + " is " + v + ". "), index=df.index)
    return out.str.strip().replace("", "empty")
