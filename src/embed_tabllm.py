"""TabLLM branch (M2-M4): frozen FLAN-T5 encoder, INTERMEDIATE-layer embedding (decision 9 Nov).

TabLLM (Hegselmann et al., 2023) serialises a row as text ("The <column> is <value>.") and lets a
T5-family LLM (T0) predict the class. We do NOT classify: the row text is passed through the
encoder of google/flan-t5-base (T5 family like T0; fits the 6 GB GPU) and the hidden states of an
INTERMEDIATE encoder layer (LAYER = 6 of 12, i.e. output of block 6, before the final layer norm)
are mean-pooled over real tokens -> 768-d vector per row. The model is frozen (no training, no
labels), so the embedding does not depend on the split (no leakage) and is computed once.
Precision: bfloat16 (T5 overflows in float16). Identical texts are embedded once.
Output: <DATA>/embeddings/tabllm_<ds>_unique.npy (float16) + tabllm_<ds>_index.npy (int32)
Usage: python -m src.embed_tabllm ton [--limit N]
"""
import argparse, time
import numpy as np
import torch
from transformers import AutoTokenizer, T5EncoderModel
from .common import PROCESSED, EMB, load_table, write_log
from .texts import tabllm_texts

MODEL = "google/flan-t5-base"
LAYER = 6
MAX_LEN = 512


@torch.inference_mode()
def embed(texts, batch=128):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = T5EncoderModel.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    order = np.argsort(np.array([len(t) for t in texts]))
    out = np.zeros((len(texts), model.config.d_model), dtype=np.float16)
    t0, done, trunc = time.time(), 0, 0
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to("cuda")
        trunc += int((enc["attention_mask"].sum(1) >= MAX_LEN).sum())
        h = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()   # (b, L, 768)
        m = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out[idx] = np.clip(pooled.cpu().numpy(), -6e4, 6e4).astype(np.float16)
        done += len(idx)
        if (i // batch) % 400 == 0:
            rate = done / (time.time() - t0)
            print(f"  {done:>9,}/{len(texts):,}  {rate:,.0f} metin/s  kalan ~{(len(texts) - done) / rate / 60:.1f} dk", flush=True)
    return out, tok, trunc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["veremi", "ton"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    df = load_table(PROCESSED / a.dataset)
    if a.limit:
        df = df.iloc[: a.limit]
    texts = tabllm_texts(df, a.dataset).to_numpy(); del df
    uniq, index = np.unique(texts, return_inverse=True)
    print(f"{a.dataset}: {len(texts):,} satir, {len(uniq):,} benzersiz metin.\nOrnek: {texts[0][:400]}", flush=True)
    t0 = time.time()
    vecs, tok, trunc = embed(list(uniq), a.batch)
    EMB.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{a.limit}" if a.limit else ""
    np.save(EMB / f"tabllm_{a.dataset}{suffix}_unique.npy", vecs)
    np.save(EMB / f"tabllm_{a.dataset}{suffix}_index.npy", index.astype(np.int32))
    ntok = [len(tok(t, truncation=False, verbose=False)["input_ids"]) for t in uniq[:2000]]
    write_log(f"embed_tabllm_{a.dataset}{suffix}", dict(
        model=MODEL, frozen=True, layer=LAYER, n_layers=12,
        pooling=f"mean(hidden_states[{LAYER}], attention_mask)", serialization="The <column> is <value>.",
        dim=int(vecs.shape[1]), dtype="bfloat16 compute / float16 storage", max_len=MAX_LEN,
        rows=len(texts), unique_texts=len(uniq), truncated_texts=trunc,
        tokens_mean=float(np.mean(ntok)), tokens_max=int(np.max(ntok)),
        seconds=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        nan_rows=int(np.isnan(vecs.astype(np.float32)).any(1).sum()),
        saturated_values=int((np.abs(vecs.astype(np.float32)) >= 6e4).sum()),
        example_text=str(texts[0])))


if __name__ == "__main__":
    main()
