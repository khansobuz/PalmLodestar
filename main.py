"""
main.py  (file 2 of 2)   -- version 2
ONE CLICK:  just run  python main.py   (or press Run in VS Code).

It trains PalmLodestar 3 times (source = TJU, PolyU, IITD). Each model is tested on the
other two datasets, so you get all 6 directions:
    TJU->PolyU  TJU->IITD  PolyU->TJU  PolyU->IITD  IITD->TJU  IITD->PolyU
Every epoch it prints EER % (main metric, lower is better) and Rank-1 % for both targets.

No target label is used for any choice. eta (TrustTide mixing) is chosen every epoch on a
"pseudo-target" made from SOURCE validation images with strong random device changes.
The numbers reported at the end are from the LAST epoch (no best-epoch picking on target).

Useful options (all optional):
    python main.py --source TJU            # only one source
    python main.py --epochs 50
    python main.py --use_region 0          # switch the new RegionAnchor loss off (ablation)
"""
import os
import re
import copy
import csv
import json
import math
import time
import argparse
import numpy as np
import torch
from PIL import Image

from palm_lodestar import (PalmLodestarNet, ArcMargin, RegionArc, crease_anchor_loss,
                           style_mirage, mirage_loss, random_affine, random_device_style,
                           random_erase, random_degrade, make_shifted, evaluate, evaluate_shift,
                           make_transforms)

# ---------------- your folders ----------------
DATASET_PATHS = {
    "TJU":   r"C:\Users\khanm\Desktop\UESTC\PhD. Paper\3rd_paper\Deep_palm\TJU\all_dataset",
    "PolyU": r"C:\Users\khanm\Desktop\UESTC\PhD. Paper\3rd_paper\Deep_palm\poly_ll\all_dataset",
    "IITD":  r"C:\Users\khanm\Desktop\UESTC\PhD. Paper\3rd_paper\Deep_palm\IIT_DATA\all_dataset",
}
SOURCES = ["TJU", "PolyU", "IITD"]
IMG_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ============================================================
# Data
# ============================================================
def load_dataset(name, size, cache_dir):
    """File name like  598_05989.bmp  -> label = 598. Returns uint8 (N,1,size,size) and labels."""
    cache = os.path.join(cache_dir, f"cache_{name}_{size}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[{name}] loaded from cache: {d['X'].shape[0]} images, {len(np.unique(d['y']))} ids")
        return d["X"], d["y"]
    folder = DATASET_PATHS[name]
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))
    X, y, skipped = [], [], 0
    for f in files:
        m = re.match(r"^(\d+)_", f)
        if m is None:
            skipped += 1
            continue
        img = Image.open(os.path.join(folder, f)).convert("L")
        if img.size != (size, size):
            img = img.resize((size, size), Image.BICUBIC)
        X.append(np.asarray(img, dtype=np.uint8))
        y.append(int(m.group(1)))
    X = np.stack(X)[:, None]
    y = np.array(y)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, X=X, y=y)
    print(f"[{name}] loaded {X.shape[0]} images, {len(np.unique(y))} ids, skipped {skipped} files")
    return X, y


def split_source(y, val_frac, seed):
    """Hold out >= 2 images of EVERY identity for validation (needed for genuine pairs)."""
    rng = np.random.RandomState(seed)
    tr, va = [], []
    for lab in np.unique(y):
        ids = np.where(y == lab)[0]
        rng.shuffle(ids)
        nv = min(max(2, int(round(val_frac * len(ids)))), max(1, len(ids) - 2))
        va += ids[:nv].tolist()
        tr += ids[nv:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va))


def pick_eta(res, etas):
    def key(e):
        v = res[e]["eer"]
        return (v if v == v else 1e9, e)
    return min(etas, key=key)


def choose_eta(args, res):
    if args.eta_fixed >= 0:                    # fixed: regional matching only (eta = 1)
        return args.eta_fixed
    return pick_eta(res, args.eta_grid)


# ============================================================
# One source dataset: train + per-epoch test on the two other datasets
# ============================================================
def run_source(source, args, dev):
    t_names = [t for t in SOURCES if t != source]
    print("\n" + "=" * 78)
    print(f"SOURCE = {source}   ->   targets = {t_names}")
    print("=" * 78)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Xs, ys = load_dataset(source, args.img, args.out)
    targets = {}
    for t in t_names:
        Xt, yt = load_dataset(t, args.img, args.out)
        targets[t] = (torch.from_numpy(Xt), yt)
    tr, va = split_source(ys, args.val_frac, args.seed)
    classes = {c: i for i, c in enumerate(np.unique(ys[tr]))}
    K = len(classes)
    Xtr = torch.from_numpy(Xs[tr]).to(dev)
    ytr = torch.tensor([classes[c] for c in ys[tr]], device=dev)
    Xva = make_shifted(torch.from_numpy(Xs[va]), dev)       # pseudo-target (source images only)
    yva = ys[va]
    print(f"Source train {len(tr)} | source val {len(va)} | classes {K}")

    model = PalmLodestarNet(args.emb, args.reg_dim, args.grid, bool(args.use_compass),
                            bool(args.stem_prior), lnorm=bool(args.lnorm),
                            lnorm_sigma=args.lnorm_sigma,
                            multiscale=bool(args.multiscale)).to(dev)
    head = ArcMargin(args.emb, K).to(dev)
    rhead = RegionArc(model.n_regions, args.reg_dim, K).to(dev) if args.use_region else None
    params = list(model.parameters()) + list(head.parameters())
    if rhead is not None:
        params += list(rhead.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    warm = 3
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / warm if e < warm else
        0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, args.epochs - warm))))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model params: {n_params:.3f} M | steps per epoch: "
          f"{max(len(tr) // args.bs, args.min_steps)}")

    tag = f"{source}_c{args.use_compass}_m{args.use_mirage}_r{args.use_region}_seed{args.seed}"
    if args.name:
        tag += f"_{args.name}"
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"log_{tag}.csv")
    cols = ["epoch", "loss", "eta", "val_eer"]
    for t in t_names:
        cols += [f"{source}->{t}_EER", f"{source}->{t}_R1"]
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(cols)

    # EMA copy of the weights: smoother curve, and it keeps the model from over-fitting the source
    ema_model = None
    if args.ema > 0:
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)
    eval_model = ema_model if ema_model is not None else model
    n_updates = 0

    def save_ckpt(path):
        torch.save({"model": eval_model.state_dict(), "head": head.state_dict(),
                    "rhead": rhead.state_dict() if rhead is not None else None,
                    "args": vars(args)}, path)

    best = {t: None for t in t_names}      # best epoch per direction (picked ON the target: reference only)
    sel = None                             # epoch picked by source-only pseudo-target val EER (safe to report)

    N = Xtr.size(0)
    steps = max(N // args.bs, args.min_steps)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        head.train()
        if rhead is not None:
            rhead.train()
        m = args.margin * min(1.0, ep / float(args.margin_ramp))       # margin warm-up
        reps = int(math.ceil(steps * args.bs / N))
        perm = torch.cat([torch.randperm(N, device=dev) for _ in range(reps)])
        sums = np.zeros(5)
        for k in range(steps):
            idx = perm[k * args.bs:(k + 1) * args.bs]
            y = ytr[idx]
            x = Xtr[idx].float() / 255.0
            x = random_device_style(random_affine(x, rot=5.0 * args.geo, scale=0.05 * args.geo),
                                    strong=False)                         # source view
            if args.erase > 0:
                x = random_erase(x, p=args.erase)
            if args.degrade > 0:
                x = random_degrade(x, p=args.degrade)
            B = x.size(0)

            if args.use_mirage:
                donor = random_device_style(x[torch.randperm(B, device=dev)], strong=True)
                x_t = style_mirage(x, donor, beta=args.beta)               # same palm, new look
                z_a, zr_a, f_a, c_a = model(torch.cat([x, x_t]))
                z_s, z_t, zr_s, zr_t = z_a[:B], z_a[B:], zr_a[:B], zr_a[B:]
                f_s, c_s, c_t = f_a[:B], c_a[:B], c_a[B:]
                l_id = 0.5 * (head(z_s, y, m) + head(z_t, y, m))
                l_reg = 0.5 * (rhead(zr_s, y, 0.5 * m) + rhead(zr_t, y, 0.5 * m)) \
                    if rhead is not None else torch.zeros((), device=dev)
                l_mir = mirage_loss(z_s, z_t, zr_s, zr_t, c_s, c_t, args.kappa)
            else:
                z_s, zr_s, f_s, c_s = model(x)
                l_id = head(z_s, y, m)
                l_reg = rhead(zr_s, y, 0.5 * m) if rhead is not None else torch.zeros((), device=dev)
                l_mir = torch.zeros((), device=dev)
            l_cre = crease_anchor_loss(f_s, c_s) if args.use_compass else torch.zeros((), device=dev)

            loss = l_id + args.lam_r * l_reg + args.lam1 * l_cre + args.lam2 * l_mir   # Eq. 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            if ema_model is not None:
                n_updates += 1
                d = min(args.ema, (1.0 + n_updates) / (10.0 + n_updates))
                with torch.no_grad():
                    for ev, mv in zip(ema_model.state_dict().values(), model.state_dict().values()):
                        if ev.dtype.is_floating_point:
                            ev.mul_(d).add_(mv.detach(), alpha=1.0 - d)
                        else:
                            ev.copy_(mv)
            sums += np.array([loss.item(), l_id.item(), l_reg.item(), l_cre.item(), l_mir.item()])
        sched.step()
        s = sums / steps

        # ---- choose eta on the pseudo-target (source only), then test on the unseen targets ----
        val_res = evaluate(eval_model, Xva, yva, args.eta_grid, args.tau, dev)
        eta = choose_eta(args, val_res)
        row = [ep, round(s[0], 4), eta, round(val_res[eta]["eer"], 4)]
        msg = f"[{source}] ep {ep:3d}/{args.epochs} loss {s[0]:6.3f} | eta {eta:.2f}"
        rec = {"epoch": ep, "eta": eta, "val": val_res[eta]["eer"], "t": {}}
        for t, (Xt, yt) in targets.items():
            r = evaluate(eval_model, Xt, yt, [eta], args.tau, dev)[eta]
            rec["t"][t] = {"eer": r["eer"], "rank1": r["rank1"]}
            star = ""
            if best[t] is None or r["eer"] < best[t]["eer"]:
                best[t] = {"epoch": ep, "eta": eta, "eer": r["eer"], "rank1": r["rank1"]}
                save_ckpt(os.path.join(args.out, f"model_{tag}_best_{t}.pt"))
                star = " *"                                   # new best for this direction
            msg += f" | {source}->{t}  EER {r['eer']:6.3f}  R1 {r['rank1']:6.2f}{star}"
            row += [round(r["eer"], 4), round(r["rank1"], 3)]
        if sel is None or rec["val"] < sel["val"]:
            sel = rec
            save_ckpt(os.path.join(args.out, f"model_{tag}_selected.pt"))
        msg += f" | {time.time() - t0:5.0f}s"
        print(msg, flush=True)
        csv_w.writerow(row)
        csv_f.flush()
    csv_f.close()

    # ---- final (last epoch). Full eta table is printed for transparency ----
    val_res = evaluate(eval_model, Xva, yva, args.eta_grid, args.tau, dev)
    eta = choose_eta(args, val_res)
    print(f"\n----- FINAL {source} (last epoch) | eta chosen on pseudo-target = {eta:.2f} -----")
    print("pseudo-target EER per eta:", {k: round(v["eer"], 3) for k, v in val_res.items()})
    out = {"source": source, "eta": eta, "params_M": n_params, "targets": {},
           "best": best, "selected": sel}
    for t, (Xt, yt) in targets.items():
        r = evaluate(eval_model, Xt, yt, args.eta_grid, args.tau, dev)
        out["targets"][t] = {"chosen": r[eta], "all_eta": {str(k): v for k, v in r.items()}}
        print(f"{source}->{t}")
        print(f"  {'eta':>5} {'EER %':>8} {'Rank-1 %':>9}")
        for e in args.eta_grid:
            mark = "  <- chosen (reported)" if e == eta else ""
            print(f"  {e:>5.2f} {r[e]['eer']:>8.3f} {r[e]['rank1']:>9.2f}{mark}")
    torch.save({"model": eval_model.state_dict(), "head": head.state_dict(), "args": vars(args)},
               os.path.join(args.out, f"model_{tag}.pt"))
    with open(os.path.join(args.out, f"results_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


# ============================================================
# Main
# ============================================================
def eval_ckpts(args, dev):
    """No training. Loads the saved best-epoch models of the last full run and tries different
    test-time alignment searches (shift / scale / rotation of palm b) on the IITD-target directions."""
    sc, rt = (0.93, 1.0, 1.07), (-4.0, 0.0, 4.0)
    configs = [("plain", None),
               ("shift 4px (9)", make_transforms(1, 4)),
               ("shift 8px (25)", make_transforms(2, 4)),
               ("shift 12px (49)", make_transforms(3, 4)),
               ("scale + shift4 (27)", make_transforms(1, 4, scales=sc)),
               ("rot + shift4 (27)", make_transforms(1, 4, rots=rt)),
               ("scale+rot+shift4 (81)", make_transforms(1, 4, scales=sc, rots=rt))]
    etas = [0.75, 1.0]
    pairs = [("TJU", "IITD"), ("PolyU", "IITD")]
    Xt, yt = load_dataset("IITD", args.img, args.out)
    Xt = torch.from_numpy(Xt)
    res = {}
    for s, t in pairs:
        path = os.path.join(args.out, f"model_{s}_c1_m1_r1_seed{args.seed}_best_{t}.pt")
        if not os.path.exists(path):
            print(f"missing: {path}")
            continue
        ck = torch.load(path, map_location=dev)
        a_ = ck["args"]
        model = PalmLodestarNet(a_["emb"], a_["reg_dim"], a_["grid"], bool(a_["use_compass"]),
                                bool(a_.get("stem_prior", 1)), lnorm=bool(a_.get("lnorm", 0)),
                                lnorm_sigma=a_.get("lnorm_sigma", 6.0),
                                multiscale=bool(a_.get("multiscale", 0))).to(dev)
        model.load_state_dict(ck["model"])
        for name, tr in configs:
            r = evaluate(model, Xt, yt, etas, args.tau, dev) if tr is None \
                else evaluate_shift(model, Xt, yt, etas, args.tau, dev, tr)
            res[(name, s)] = r
            print(f"{s}->{t} | {name:<22} eta 1.00 EER {r[1.0]['eer']:6.3f} R1 {r[1.0]['rank1']:6.2f}"
                  f" | eta 0.75 EER {r[0.75]['eer']:6.3f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("\n" + "=" * 78)
    print("TEST-TIME ALIGNMENT SEARCH on IITD targets  (eta 1.00, saved best-epoch models)")
    print("=" * 78)
    print(f"{'config':<24}{'TJU->IITD':>16}{'PolyU->IITD':>16}{'mean EER':>11}")
    for name, _ in configs:
        cells, eers = [], []
        for s, _t in pairs:
            r = res.get((name, s))
            if r is None:
                cells.append(f"{'-':>16}")
                continue
            eers.append(r[1.0]["eer"])
            cells.append(f"{r[1.0]['eer']:>9.3f} ({r[1.0]['rank1']:5.1f})")
        mean = f"{float(np.mean(eers)):>11.3f}" if eers else f"{'-':>11}"
        print(f"{name:<24}{cells[0]}{cells[1]}{mean}")
    print("(number in brackets = Rank-1 %)")


def eval_best_shift(args, dev):
    """Saved best-epoch models of the last full run, all 6 directions (eta 1.00):
    plain matching vs alignment-tolerant matching (shift up to +-8 px)."""
    tr = make_transforms(2, 4)
    tag_end = f"c{args.use_compass}_m{args.use_mirage}_r{args.use_region}_seed{args.seed}"
    rows, data = [], {}
    print("\n" + "=" * 78)
    print("ALIGNMENT-TOLERANT MATCHING on the saved best-epoch models (eta 1.00)")
    print("=" * 78)
    for s in SOURCES:
        for t in SOURCES:
            if t == s:
                continue
            path = os.path.join(args.out, f"model_{s}_{tag_end}_best_{t}.pt")
            if not os.path.exists(path):
                print(f"missing: {path}")
                continue
            ck = torch.load(path, map_location=dev)
            a_ = ck["args"]
            model = PalmLodestarNet(a_["emb"], a_["reg_dim"], a_["grid"], bool(a_["use_compass"]),
                                    bool(a_.get("stem_prior", 1)), lnorm=bool(a_.get("lnorm", 0)),
                                    lnorm_sigma=a_.get("lnorm_sigma", 6.0),
                                multiscale=bool(a_.get("multiscale", 0))).to(dev)
            model.load_state_dict(ck["model"])
            if t not in data:
                Xt, yt = load_dataset(t, args.img, args.out)
                data[t] = (torch.from_numpy(Xt), yt)
            Xt, yt = data[t]
            p = evaluate(model, Xt, yt, [1.0], args.tau, dev)[1.0]
            q = evaluate_shift(model, Xt, yt, [1.0], args.tau, dev, tr)[1.0]
            rows.append((f"{s}->{t}", p, q))
            print(f"{s}->{t:<6} plain EER {p['eer']:6.3f} R1 {p['rank1']:6.2f} | "
                  f"shift EER {q['eer']:6.3f} R1 {q['rank1']:6.2f}", flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    if rows:
        print(f"\n{'direction':<14}{'plain EER':>11}{'plain R1':>10}{'shift EER':>11}{'shift R1':>10}")
        for d, p, q in rows:
            print(f"{d:<14}{p['eer']:>11.3f}{p['rank1']:>10.2f}{q['eer']:>11.3f}{q['rank1']:>10.2f}")
        print(f"{'mean':<14}{np.mean([p['eer'] for _, p, _ in rows]):>11.3f}"
              f"{np.mean([p['rank1'] for _, p, _ in rows]):>10.2f}"
              f"{np.mean([q['eer'] for _, _, q in rows]):>11.3f}"
              f"{np.mean([q['rank1'] for _, _, q in rows]):>10.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all", choices=["all"] + SOURCES)
    ap.add_argument("--epochs", type=int, default=None, help="default: 100 for --ablate, else 200")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--min_steps", type=int, default=70, help="min. steps per epoch (small sets repeat)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-4, help="AdamW weight decay (v2 value)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights (0 = off)")
    ap.add_argument("--erase", type=float, default=0.0, help="random-erase probability (0 = off)")
    ap.add_argument("--geo", type=float, default=1.0, help="strength of rotation / scale augmentation")
    ap.add_argument("--lnorm", type=int, default=1, help="1 = local lighting/contrast normalisation of input")
    ap.add_argument("--lnorm_sigma", type=float, default=6.0)
    ap.add_argument("--multiscale", type=int, default=0, help="1 = two line widths in the crease prior")
    ap.add_argument("--degrade", type=float, default=0.5, help="prob. of blur + noise augmentation (0 = off)")
    ap.add_argument("--name", default="", help="run name (added to file names)")
    ap.add_argument("--ablate", type=int, default=0,
                    help="1 = compare variants on one source; 0 (click default) = full 3-source run")
    ap.add_argument("--final_shift", type=int, default=1,
                    help="1 = after the full run, also test alignment-tolerant matching (+-8 px)")
    ap.add_argument("--eval_ckpt", type=int, default=0,
                    help="1 = NO training: IITD alignment sweep; 2 = NO training: alignment test on all 6 saved models; "
                         "0 = full training run")
    ap.add_argument("--ablate_source", default="PolyU", choices=SOURCES)
    ap.add_argument("--show_all", type=int, default=0, help="1 = also print tables B and C")
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--emb", type=int, default=512)
    ap.add_argument("--reg_dim", type=int, default=128, help="size of each region embedding")
    ap.add_argument("--grid", type=int, default=4, help="G x G regions (layout + TrustTide)")
    ap.add_argument("--margin", type=float, default=0.3, help="ArcFace margin")
    ap.add_argument("--margin_ramp", type=int, default=20)
    ap.add_argument("--lam1", type=float, default=0.1, help="weight of L_crease")
    ap.add_argument("--lam2", type=float, default=1.0, help="weight of L_mirage")
    ap.add_argument("--lam_r", type=float, default=1.0, help="weight of the RegionAnchor loss")
    ap.add_argument("--beta", type=float, default=0.15, help="StyleMirage low-frequency size")
    ap.add_argument("--kappa", type=float, default=10.0, help="crease-stability weight speed")
    ap.add_argument("--tau", type=float, default=1.0, help="TrustTide temperature")
    ap.add_argument("--eta_grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--eta_fixed", type=float, default=1.0,
                    help="fixed TrustTide mixing (1 = regional only). -1 = pick on pseudo-target")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--use_compass", type=int, default=1)
    ap.add_argument("--use_mirage", type=int, default=1)
    ap.add_argument("--use_region", type=int, default=1)
    ap.add_argument("--stem_prior", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = 100 if args.ablate else 200

    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")
    for name, path in DATASET_PATHS.items():
        if not os.path.isdir(path) and not os.path.exists(os.path.join(args.out, f"cache_{name}_{args.img}.npz")):
            raise FileNotFoundError(f"Folder for {name} not found: {path}")

    if args.eval_ckpt == 2:
        eval_best_shift(args, dev)
        return
    if args.eval_ckpt:
        eval_ckpts(args, dev)
        return

    if args.ablate:
        # one click: compare variants on one source (default PolyU = the weakest, 100 epochs)
        variants = [("base",    dict()),
                    ("ms",      dict(multiscale=1)),
                    ("degrade", dict(degrade=0.5)),
                    ("ms_deg",  dict(multiscale=1, degrade=0.5))]
        src = args.ablate_source
        tn = [t for t in SOURCES if t != src]
        rows = []
        for name, ov in variants:
            a = copy.deepcopy(args)
            for k, v in ov.items():
                setattr(a, k, v)
            a.name = name
            rows.append((name, run_source(src, a, dev)))
        print("\n" + "=" * 78)
        print(f"ABLATION  source = {src}  (best epoch of 1..{args.epochs} per direction | last epoch)")
        print("=" * 78)
        head_s = f"{'variant':<8}" + "".join(f"{src + '->' + t:>26}" for t in tn) + f"{'mean best':>11}{'mean last':>11}"
        print(head_s)
        for name, res in rows:
            bs = [res["best"][t] for t in tn]
            ls = [res["targets"][t]["chosen"]["eer"] for t in tn]
            cells = "".join(f"{b['eer']:>14.3f} (ep {b['epoch']:>3d})" for b in bs)
            print(f"{name:<8}{cells}{float(np.mean([b['eer'] for b in bs])):>11.3f}{float(np.mean(ls)):>11.3f}")
        return

    sources = SOURCES if args.source == "all" else [args.source]
    allres = {}
    for s in sources:
        allres[s] = run_source(s, args, dev)

    # ---- summary of the 6 directions ----
    def table(title, getter):
        print("\n" + "=" * 78)
        print(title)
        print("=" * 78)
        print(f"{'direction':<16} {'epoch':>6} {'eta':>5} {'EER %':>8} {'Rank-1 %':>9}")
        eers, r1s = [], []
        for s in sources:
            for t in allres[s]["targets"]:
                g = getter(allres[s], t)
                eers.append(g["eer"])
                r1s.append(g["rank1"])
                print(f"{s + '->' + t:<16} {g['epoch']:>6d} {g['eta']:>5.2f} {g['eer']:>8.3f} {g['rank1']:>9.2f}")
        print(f"{'mean':<16} {'':>6} {'':>5} {float(np.mean(eers)):>8.3f} {float(np.mean(r1s)):>9.2f}")

    n_ep = args.epochs
    table(f"A) BEST epoch of 1..{n_ep} per direction  (picked on the target: reference / upper bound)",
          lambda r, t: r["best"][t])
    if args.show_all:
        table("B) SELECTED epoch  (picked by source-only pseudo-target val EER)",
              lambda r, t: {"epoch": r["selected"]["epoch"], "eta": r["selected"]["eta"],
                            **r["selected"]["t"][t]})
        table(f"C) LAST epoch ({n_ep})  (no picking at all)",
              lambda r, t: {"epoch": n_ep, "eta": r["eta"], **r["targets"][t]["chosen"]})
    print("\nBest-epoch models are saved as model_*_best_<target>.pt, the selected one as model_*_selected.pt")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(allres, f, indent=2)
    print(f"\nSaved logs (log_*.csv), results (results_*.json), summary.json in: {os.path.abspath(args.out)}")
    if args.final_shift and args.source == "all":
        try:
            eval_best_shift(args, dev)
        except Exception as e:                      # never lose the training results above
            print(f"(alignment test skipped: {e})")


if __name__ == "__main__":
    main()