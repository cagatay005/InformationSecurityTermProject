"""RoBERTa branch: frozen roberta-base, mean-pooled last hidden state (768-d), fp16.

The model is FROZEN (no training), so the embedding of a row does not depend on the split:
it is computed once for all rows and reused by every seed / experiment (no leakage).
Identical texts are embedded once (ToN-IoT has many repeated log lines).
Output: <DATA>/embeddings/roberta_<ds>_unique.npy  (n_unique x 768, float16)
        <DATA>/embeddings/roberta_<ds>_index.npy   (n_rows, int32) -> row i uses unique[index[i]]
Usage: python -m src.embed_roberta veremi   |   python -m src.embed_roberta ton   [--limit N]
"""
import argparse, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from .common import PROCESSED, EMB, load_table, write_log
from .texts import ton_texts, veremi_texts

MODEL = "roberta-base"
MAX_LEN = {"veremi": 128, "ton": 256}   # ToN: 6.9% of unique log lines exceed 128 tokens (8 Nov)


@torch.inference_mode()
def embed(texts, max_len, batch=256):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    lengths = np.array([len(t) for t in texts])
    order = np.argsort(lengths)                    # length-sorted batches -> little padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    t0, done = time.time(), 0
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to("cuda")
        h = model(**enc).last_hidden_state                       # (b, L, 768)
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)          # mean over real tokens
        out[idx] = pooled.float().cpu().numpy().astype(np.float16)
        done += len(idx)
        if (i // batch) % 200 == 0:
            rate = done / (time.time() - t0)
            print(f"  {done:>9,}/{len(texts):,}  {rate:,.0f} metin/s  kalan ~{(len(texts)-done)/rate/60:.1f} dk", flush=True)
    return out, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["veremi", "ton"])
    ap.add_argument("--limit", type=int, default=0, help="test icin ilk N satir")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    df = load_table(PROCESSED / a.dataset)
    if a.limit:
        df = df.iloc[: a.limit]
    texts = (veremi_texts(df) if a.dataset == "veremi" else ton_texts(df)).to_numpy()
    uniq, index = np.unique(texts, return_inverse=True)
    print(f"{a.dataset}: {len(texts):,} satir, {len(uniq):,} benzersiz metin. Ornek: {texts[0][:150]}")
    t0 = time.time()
    vecs, tok = embed(list(uniq), MAX_LEN[a.dataset], a.batch)
    EMB.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{a.limit}" if a.limit else ""
    np.save(EMB / f"roberta_{a.dataset}{suffix}_unique.npy", vecs)
    np.save(EMB / f"roberta_{a.dataset}{suffix}_index.npy", index.astype(np.int32))
    ntok = [len(tok(t, truncation=False, verbose=False)["input_ids"]) for t in uniq[:2000]]
    write_log(f"embed_roberta_{a.dataset}{suffix}", dict(
        model=MODEL, frozen=True, pooling="mean(last_hidden_state, attention_mask)", dim=int(vecs.shape[1]),
        dtype="float16", max_len=MAX_LEN[a.dataset], rows=len(texts), unique_texts=len(uniq),
        tokens_mean=float(np.mean(ntok)), tokens_max=int(np.max(ntok)),
        truncated_share=float(np.mean(np.array(ntok) > MAX_LEN[a.dataset])),
        seconds=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__, nan_rows=int(np.isnan(vecs.astype(np.float32)).any(1).sum()),
        example_text=str(texts[0])))


if __name__ == "__main__":
    main()
