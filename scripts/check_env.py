"""Prints the software/hardware facts we must report (Reproducibility section)."""
import platform, sys

print("Python      :", sys.version.split()[0])
print("Platform    :", platform.platform())
try:
    import torch
    print("PyTorch     :", torch.__version__)
    print("CUDA ok     :", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("GPU         :", p.name, f"{p.total_memory / 2**30:.1f} GB")
        x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        print("GPU test    :", float((x @ x).float().mean()) is not None)
except Exception as e:
    print("PyTorch HATA:", e)
for mod in ["numpy", "pandas", "sklearn", "umap", "transformers"]:
    try:
        m = __import__(mod)
        print(f"{mod:12s}:", getattr(m, "__version__", "?"))
    except Exception as e:
        print(f"{mod:12s}: HATA {e}")
