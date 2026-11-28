"""Collect all result JSON files into results/all_results_bundle.json (input of src.analyze).
Usage: python -m src.bundle"""
import glob, json, os
from .common import EMB, RESULTS


def main():
    B = {"runs": {}, "probes": {}, "paper_threshold": {}, "other": {}}
    for f in glob.glob(str(RESULTS / "runs" / "M?_*_seed?.json")):
        B["runs"][os.path.basename(f)] = json.load(open(f))
    for f in glob.glob(str(RESULTS / "probes" / "M?_*_seed?.json")):
        B["probes"][os.path.basename(f)] = json.load(open(f))
    for f in glob.glob(str(RESULTS / "paper_threshold" / "M?_*_seed?.json")):   # 28 Nov, src.paper_threshold
        B["paper_threshold"][os.path.basename(f)] = json.load(open(f))
    for f in glob.glob(str(RESULTS / "*.json")) + glob.glob(str(EMB / "tcn_*_seed?.json")):
        if not f.endswith("all_results_bundle.json"):
            B["other"][os.path.basename(f)] = json.load(open(f))
    (RESULTS / "all_results_bundle.json").write_text(json.dumps(B))
    print({k: len(v) for k, v in B.items()})


if __name__ == "__main__":
    main()
