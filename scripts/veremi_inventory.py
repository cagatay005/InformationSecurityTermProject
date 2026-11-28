"""Integrity check + message inventory for the VeReMi Extension 0709 ZIPs.

For every outer ZIP (one per attack) and its two inner hourly ZIPs:
  * verifies CRCs (detects truncated/corrupted downloads),
  * counts received BSMs (type 3) and own-GPS records (type 2),
  * labels each received BSM by its SENDER: attacker if the sender vehicle's
    trace file name carries A<k> with k != 0 (ground truth from the file name,
    never used as a model input).
Writes results/veremi_inventory.csv. Usage:
    python scripts/veremi_inventory.py C:/acids_data/raw/veremi_ext_0709
"""
import csv, io, os, re, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor

FNAME = re.compile(r"traceJSON-(\d+)-(\d+)-A(\d+)-")
SENDER = re.compile(rb'"sender":(\d+)')

def scan(path):
    t0 = time.time()
    attack = os.path.basename(path).replace("_0709.zip", "")
    row = dict(attack=attack, crc_ok=True, vehicles=0, attackers=0,
               bsm_total=0, bsm_from_attacker=0, gps=0, seconds=0.0)
    outer = zipfile.ZipFile(path)
    if outer.testzip() is not None:
        row["crc_ok"] = False
    for inner_name in outer.namelist():
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
        if inner.testzip() is not None:
            row["crc_ok"] = False
        traces = [n for n in inner.namelist() if "traceJSON-" in n]
        attackers = set()
        for n in traces:
            m = FNAME.search(n)
            row["vehicles"] += 1
            if m and m.group(3) != "0":
                attackers.add(int(m.group(1)))
        row["attackers"] += len(attackers)
        for n in traces:
            for line in inner.read(n).splitlines():
                if line.startswith(b'{"type":3'):
                    row["bsm_total"] += 1
                    s = SENDER.search(line)
                    if s and int(s.group(1)) in attackers:
                        row["bsm_from_attacker"] += 1
                elif line.startswith(b'{"type":2'):
                    row["gps"] += 1
    row["seconds"] = round(time.time() - t0, 1)
    return row

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "C:/acids_data/raw/veremi_ext_0709"
    zips = sorted(os.path.join(root, f) for f in os.listdir(root) if f.endswith("_0709.zip"))
    os.makedirs("results", exist_ok=True)
    rows = []
    workers = int(os.environ.get("WORKERS", min(4, os.cpu_count() or 1)))
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(scan, zips):
            rows.append(r); print(r, flush=True)
    tot = {k: sum(r[k] for r in rows) for k in ("vehicles", "attackers", "bsm_total", "bsm_from_attacker", "gps")}
    tot.update(attack="TOTAL", crc_ok=all(r["crc_ok"] for r in rows), seconds=0)
    rows.append(tot); print(tot)
    with open("results/veremi_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("Yazildi: results/veremi_inventory.csv")
