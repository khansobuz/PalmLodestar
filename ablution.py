"""
ablation.py -- ONE FILE, ONE CLICK ablation study of the three modules.

It calls your main.py four times (cumulative ablation, same training recipe in every row:
local normalisation + blur/noise augmentation stay ON, only the three modules change):

  1  Backbone                 no CreaseCompass, no StyleMirage, no TrustTide  (global matching, eta = 0)
  2  + CreaseCompass          crease prior gates + crease loss
  3  + StyleMirage            + style-consistency loss
  4  + TrustTide (PalmLodestar) + RegionAnchor loss + regional trust matching (eta = 1)

Output: a table of the 6 directions (best epoch, "table A") + mean EER / Rank-1 + mean EER of the
LAST epoch (no picking), and LaTeX rows.  Results are saved after every variant in
outputs/ablation_results.json, so if you stop the run you can click Run again and it continues.

Options (all optional):
    python ablation.py --epochs 50        # faster (default 100)
    python ablation.py --source TJU       # only the 2 directions of one source
    python ablation.py --redo 1           # ignore saved results and train again
"""
import os, sys, json, argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
RES = os.path.join(OUT, "ablation_results.json")

VARIANTS = [
    ("Backbone",            ["--use_compass", "0", "--stem_prior", "0", "--use_mirage", "0", "--use_region", "0", "--eta_fixed", "0"]),
    ("+ CreaseCompass",     ["--use_compass", "1", "--stem_prior", "1", "--use_mirage", "0", "--use_region", "0", "--eta_fixed", "0"]),
    ("+ StyleMirage",       ["--use_compass", "1", "--stem_prior", "1", "--use_mirage", "1", "--use_region", "0", "--eta_fixed", "0"]),
    ("+ TrustTide (full)",  ["--use_compass", "1", "--stem_prior", "1", "--use_mirage", "1", "--use_region", "1", "--eta_fixed", "1"]),
]
DIRS = ["TJU->PolyU", "TJU->IITD", "PolyU->TJU", "PolyU->IITD", "IITD->TJU", "IITD->PolyU"]


def run_variant(idx, flags, epochs, source):
    import main as M
    sys.argv = ["main.py", "--epochs", str(epochs), "--source", source, "--out", OUT,
                "--name", f"abl{idx}", "--final_shift", "0"] + flags
    M.main()
    with open(os.path.join(OUT, "summary.json")) as f:          # written at the end of every full run
        allres = json.load(f)
    d = {}
    for s, r in allres.items():
        for t in r["targets"]:
            b = r["best"][t]
            last = r["targets"][t]["chosen"]
            d[f"{s}->{t}"] = dict(best_eer=b["eer"], best_r1=b["rank1"], best_ep=b["epoch"],
                                  last_eer=last["eer"], last_r1=last["rank1"])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--source", default="all", choices=["all", "TJU", "PolyU", "IITD"])
    ap.add_argument("--redo", type=int, default=0)
    a = ap.parse_args()

    saved = {}
    if os.path.exists(RES) and not a.redo:
        with open(RES) as f:
            saved = json.load(f)
    key = f"{a.source}_{a.epochs}"
    saved.setdefault(key, {})
    for i, (name, flags) in enumerate(VARIANTS, start=1):
        if name in saved[key]:
            print(f"[skip] {name}: already done ({key})")
            continue
        print("\n" + "#" * 78 + f"\n# ABLATION {i}/{len(VARIANTS)}: {name}\n" + "#" * 78)
        saved[key][name] = run_variant(i, flags, a.epochs, a.source)
        os.makedirs(OUT, exist_ok=True)
        with open(RES, "w") as f:
            json.dump(saved, f, indent=2)

    res = saved[key]
    dirs = [d for d in DIRS if all(d in res[n] for n in res)]
    print("\n" + "=" * 110)
    print(f"ABLATION  (best epoch of 1..{a.epochs} per direction, EER %, lower is better)")
    print("=" * 110)
    print(f"{'variant':<22}" + "".join(f"{d:>13}" for d in dirs) + f"{'mean EER':>10}{'mean R1':>9}{'last EER':>10}")
    for name, _ in VARIANTS:
        if name not in res:
            continue
        r = res[name]
        e = [r[d]["best_eer"] for d in dirs]
        r1 = [r[d]["best_r1"] for d in dirs]
        le = [r[d]["last_eer"] for d in dirs]
        print(f"{name:<22}" + "".join(f"{v:>13.3f}" for v in e)
              + f"{np.mean(e):>10.3f}{np.mean(r1):>9.2f}{np.mean(le):>10.3f}")
    print("\nLaTeX rows (mean EER, mean Rank-1 and the 6 directions):")
    for name, _ in VARIANTS:
        if name not in res:
            continue
        r = res[name]
        e = [r[d]["best_eer"] for d in dirs]
        r1 = [r[d]["best_r1"] for d in dirs]
        print(f"{name} & " + " & ".join(f"{v:.2f}" for v in e) + f" & {np.mean(e):.2f} & {np.mean(r1):.2f} \\\\")
    print("\nSaved:", RES)


if __name__ == "__main__":
    main()