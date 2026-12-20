"""
make_figure.py  -- qualitative images for the paper (NO combined figure, every image is a separate file).

Folders (inside  figures/ ):
    a_input/<Dataset>/            original ROI
    b_creasecompass/<Dataset>/    crease-strength map + orientation line segments
    c_stylemirage/<Dataset>/      Fourier-style-perturbed palm (low-frequency look changed, phase kept)
    d_trusttide/<Dataset>/        4x4 reliability heat-map (real region trust values) + colour bar
    ranking_<Dataset>.csv         scores of ALL images

The same palm has the SAME file name in a, b, c, d  (rank001_... = best one).
How to know which image is "perfect"?  Every image gets 3 scores (0..1, higher = better):
    crease_clarity  : how clear and strong the crease lines are            (for b)
    mirage_score    : look changed a lot AND crease structure still kept    (for c)
    trust_contrast  : the 16 regions have clearly different reliability     (for d)
overall = mean of the 3.  Files are named rank001, rank002, ...  -> use the first ones in the paper.

Run:  put this file next to main.py / palm_lodestar.py and click Run (it uses your saved TJU model).
"""
import os, glob, csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from PIL import Image

from palm_lodestar import (PalmLodestarNet, style_mirage, random_device_style,
                           local_norm, gaussian_blur)
from main import load_dataset

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_MODELS = os.path.join(BASE, "outputs")
OUT_FIG = os.path.join(BASE, "figures_best20")
MODEL_SOURCE = "TJU"            # model trained on this dataset (caption: "Model trained on TJU only.")
DATASETS = ["TJU", "PolyU", "IITD"]
N_PER = 20                      # best images saved per dataset in every folder
UP = 512                        # saved image size in pixels
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    cands = [os.path.join(OUT_MODELS, f"model_{MODEL_SOURCE}_c1_m1_r1_seed42.pt")] + \
        sorted(glob.glob(os.path.join(OUT_MODELS, f"model_{MODEL_SOURCE}*.pt")))
    path = next((p for p in cands if os.path.exists(p)), None)
    if path is None:
        raise SystemExit(f"No model_{MODEL_SOURCE}*.pt found in {OUT_MODELS}")
    ck = torch.load(path, map_location=dev)
    a = ck["args"]
    model = PalmLodestarNet(a["emb"], a["reg_dim"], a["grid"], bool(a["use_compass"]),
                            bool(a.get("stem_prior", 1)), lnorm=bool(a.get("lnorm", 0)),
                            lnorm_sigma=a.get("lnorm_sigma", 6.0),
                            multiscale=bool(a.get("multiscale", 0))).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print("model:", os.path.basename(path))
    return model


@torch.no_grad()
def crease_maps(model, x01):
    """Same input path as the network: (optional) local normalisation, then the fixed Gabor prior."""
    xin = local_norm(x01, model.lnorm_sigma) if model.lnorm else x01
    P, c = model.prior(xin)
    return P, c


def pearson(a, b):
    a = a.flatten() - a.mean()
    b = b.flatten() - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-8))


def mirage_of(x01, donor01, idx):
    """Deterministic StyleMirage for one image (same recipe as training)."""
    torch.manual_seed(1000 + idx)
    np.random.seed(1000 + idx)
    donor = random_device_style(donor01, strong=True)
    return style_mirage(x01, donor, beta=0.15)


def pct_rank(v):
    v = np.asarray(v, dtype=np.float64)
    r = np.argsort(np.argsort(v))
    return r / max(1, len(v) - 1)


@torch.no_grad()
def score_dataset(model, X, y):
    N = X.shape[0]
    clarity, mirage, tcont = np.zeros(N), np.zeros(N), np.zeros(N)
    for i in range(N):
        x = X[i:i + 1].to(dev).float() / 255.0
        _, c = crease_maps(model, x)
        flat = c.flatten()
        clarity[i] = float(torch.quantile(flat, 0.9) - torch.quantile(flat, 0.5))
        t = F.adaptive_avg_pool2d(c, model.grid).flatten()
        tcont[i] = float(t.std() / (t.mean() + 1e-6))
        j = (i * 7 + 13) % N
        xd = X[j:j + 1].to(dev).float() / 255.0
        xm = mirage_of(x, xd, i)
        _, cm = crease_maps(model, xm)
        keep = pearson(c, cm)                                       # crease structure kept
        change = float((gaussian_blur(x, 8.0) - gaussian_blur(xm, 8.0)).abs().mean())  # look changed
        mirage[i] = max(keep, 0.0) * change
    s_b, s_c, s_d = pct_rank(clarity), pct_rank(mirage), pct_rank(tcont)
    overall = (s_b + s_c + s_d) / 3.0
    return dict(clarity=s_b, mirage=s_c, trust=s_d, overall=overall,
                raw_clarity=clarity, raw_mirage=mirage, raw_trust=tcont)


# ---------------- savers (one image = one file) ----------------
def save_gray(arr01, path):
    """Save as it is (128x128, no resize, no filter)."""
    Image.fromarray((np.clip(arr01, 0, 1) * 255).astype(np.uint8)).save(path)


def save_crease(c, P, path, step=8, thr=0.45):
    c = c[0, 0].cpu().numpy().copy()
    c[:8, :] = 0; c[-8:, :] = 0; c[:, :8] = 0; c[:, -8:] = 0       # hide filter border (display only)
    th = 0.5 * np.arctan2(P[0, 2].cpu().numpy(), P[0, 1].cpu().numpy())   # filter axis angle
    fig = plt.figure(figsize=(UP / 128, UP / 128), dpi=128)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(c, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    segs = []
    H, W = c.shape
    for yy in range(step // 2, H, step):
        for xx in range(step // 2, W, step):
            s = c[yy, xx]
            if s < thr:
                continue
            L = 0.45 * step * (0.5 + s)                       # longer line = stronger crease
            dx, dy = -np.sin(th[yy, xx]), np.cos(th[yy, xx])  # crease runs perpendicular to filter axis
            segs.append([(xx - L * dx, yy - L * dy), (xx + L * dx, yy + L * dy)])
    ax.add_collection(LineCollection(segs, colors="#ff7a00", linewidths=1.3))
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.axis("off")
    fig.savefig(path, dpi=128); plt.close(fig)


def save_trust(x01, c, grid, path):
    img = x01[0, 0].cpu().numpy()
    t = F.adaptive_avg_pool2d(c, grid)[0, 0].cpu().numpy()          # real regional crease strength
    tn = (t - t.min()) / (t.max() - t.min() + 1e-8)      # colour; numbers = t / max(t) (relative trust)
    H, W = img.shape
    fig = plt.figure(figsize=(4.2, 4.7), dpi=130)
    ax = fig.add_axes([0.02, 0.17, 0.96, 0.81])
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(0, W, H, 0))
    hm = ax.imshow(tn, cmap="inferno", vmin=0, vmax=1, alpha=0.42, extent=(0, W, H, 0),
                   interpolation="nearest")
    for k in range(1, grid):
        ax.axhline(k * H / grid, color="white", lw=0.8); ax.axvline(k * W / grid, color="white", lw=0.8)
    for r in range(grid):
        for q in range(grid):
            ax.text((q + 0.5) * W / grid, (r + 0.5) * H / grid, f"{t[r, q] / t.max():.2f}", ha="center",
                    va="center", fontsize=12, color="white" if tn[r, q] < 0.6 else "black",
                    fontweight="bold")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cax = fig.add_axes([0.20, 0.07, 0.60, 0.04])
    cb = fig.colorbar(hm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["Low Reliability", "High Reliability"])
    cb.ax.tick_params(labelsize=8)
    fig.savefig(path, dpi=130); plt.close(fig)


def save_feature(x01, f, path):
    """(e) smooth heat-map of the last-layer response (mean |feature| over channels, as used by L_crease)."""
    img = x01[0, 0].cpu().numpy()
    h = f.abs().mean(dim=1, keepdim=True)
    h = F.interpolate(h, size=img.shape, mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    fig = plt.figure(figsize=(4.2, 4.7), dpi=130)
    ax = fig.add_axes([0.02, 0.17, 0.96, 0.81])
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    hm = ax.imshow(h, cmap="jet", vmin=0, vmax=1, alpha=0.5, interpolation="bilinear")
    ax.axis("off")
    cax = fig.add_axes([0.20, 0.07, 0.60, 0.04])
    sm = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="jet")   # full-colour bar
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["Low Response", "High Response"])
    cb.ax.tick_params(labelsize=8)
    fig.savefig(path, dpi=130); plt.close(fig)


def main():
    os.makedirs(OUT_FIG, exist_ok=True)
    model = load_model()
    for name in DATASETS:
        X_np, y = load_dataset(name, 128, OUT_MODELS)
        X = torch.from_numpy(X_np)
        N = X.shape[0]
        print(f"[{name}] scoring {N} images ...")
        sc = score_dataset(model, X, y)
        order = np.argsort(-sc["overall"])
        rank_of = np.empty(N, dtype=int); rank_of[order] = np.arange(1, N + 1)

        with open(os.path.join(OUT_FIG, f"ranking_{name}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "index", "label", "overall", "crease_clarity", "mirage_score", "trust_contrast"])
            for i in order:
                w.writerow([rank_of[i], int(i), int(y[i]), f"{sc['overall'][i]:.3f}",
                            f"{sc['clarity'][i]:.3f}", f"{sc['mirage'][i]:.3f}", f"{sc['trust'][i]:.3f}"])

        for sub in ("a_input", "b_creasecompass", "c_stylemirage", "d_trusttide", "e_featuremap"):
            os.makedirs(os.path.join(OUT_FIG, sub, name), exist_ok=True)
        for r, i in enumerate(order[:N_PER], start=1):
            i = int(i)
            stem = f"rank{r:03d}_{name}_id{int(y[i])}_idx{i}.png"
            x = X[i:i + 1].to(dev).float() / 255.0
            P, c = crease_maps(model, x)
            with torch.no_grad():
                _, _, f_last, _ = model(x)
            j = (i * 7 + 13) % N
            xm = mirage_of(x, X[j:j + 1].to(dev).float() / 255.0, i)
            save_gray(x[0, 0].cpu().numpy(), os.path.join(OUT_FIG, "a_input", name, stem))
            save_crease(c, P, os.path.join(OUT_FIG, "b_creasecompass", name, stem))
            save_gray(xm[0, 0].cpu().numpy(), os.path.join(OUT_FIG, "c_stylemirage", name, stem))
            save_trust(x, c, model.grid, os.path.join(OUT_FIG, "d_trusttide", name, stem))
            save_feature(x, f_last, os.path.join(OUT_FIG, "e_featuremap", name, stem))
        print(f"[{name}] saved {min(N_PER, N)} images in each of the 5 folders. Best 5 palms:")
        for i in order[:5]:
            print(f"    rank{rank_of[i]:03d}  id {int(y[i])}  idx {int(i)}  overall {sc['overall'][i]:.3f}")
    print("\nDone. Folder:", OUT_FIG)
    print("Open  a_input/<Dataset>/rank001_*.png  then the same file name in b, c, d.")
    print("Use the first ranks (rank001, rank002, ...) in the paper.")


if __name__ == "__main__":
    main()