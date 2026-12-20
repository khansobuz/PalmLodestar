"""
palm_lodestar.py  (file 1 of 2)   -- version 2
PalmLodestar building blocks:
  - CreasePrior        : Gabor crease map + doubled-angle orientation      (Eq. 3-6)
  - CreaseGate         : residual gate  F * (1 + A)                        (Eq. 7)
  - crease_anchor_loss : L_crease                                          (Eq. 8)
  - style_mirage       : Fourier amplitude swap, keep phase                (Eq. 9-11)
  - mirage_loss        : crease-stability weight + consistency (global + regional)
  - RegionArc          : NEW  ArcFace on every palm region (RegionAnchor loss)
  - evaluate           : TrustTide trust-weighted matching, EER + Rank-1 for all etas at once
What is new in v2 (all small, near the old method):
  1. The embedding keeps the palm layout (4x4 grid -> flatten) instead of global average pooling.
  2. Each of the 16 regions gets its own embedding and its own ArcFace loss, so TrustTide
     compares regions that were really trained to identify people.
  3. The crease prior is also given to the first conv layer (not only to the gates).
  4. EER is computed on the GPU with histograms (fast enough to run every epoch).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Eq. 3-6  Crease prior (fixed filters, no training)
# ============================================================
class CreasePrior(nn.Module):
    """Fixed Gabor line detector. scales = list of (sigma, lambda): several line widths
    (multi-scale) make the crease map less dependent on how thick the lines look on a device."""

    def __init__(self, K=8, ksize=15, sigma=3.0, lam=8.0, gamma=0.5, eps=1e-6, scales=None):
        super().__init__()
        self.eps = eps
        self.K = K
        scales = scales if scales else [(sigma, lam)]
        half = ksize // 2
        v, u = torch.meshgrid(torch.arange(-half, half + 1, dtype=torch.float32),
                              torch.arange(-half, half + 1, dtype=torch.float32),
                              indexing="ij")
        kernels = []
        for sg, lm in scales:
            for k in range(K):
                th = k * math.pi / K
                uk = u * math.cos(th) + v * math.sin(th)
                vk = -u * math.sin(th) + v * math.cos(th)
                g = torch.exp(-(uk ** 2 + (gamma ** 2) * vk ** 2) / (2 * sg ** 2)) \
                    * torch.cos(2 * math.pi * uk / lm)
                g = g - g.mean()                 # zero-mean: flat area -> zero response
                g = g / g.abs().sum()
                kernels.append(g)
        self.register_buffer("kernels", torch.stack(kernels).unsqueeze(1))   # (S*K,1,ks,ks)
        self.register_buffer("thetas", torch.arange(K, dtype=torch.float32) * math.pi / K)
        self.pad = half

    @torch.no_grad()
    def forward(self, x):
        """x: (B,1,H,W). Returns P (B,3,H,W) = [c, o_cos, o_sin] and c (B,1,H,W)."""
        r = F.relu(-F.conv2d(x, self.kernels, padding=self.pad))             # Eq. 4
        rmax, kstar = r.max(dim=1, keepdim=True)
        c = rmax / (rmax.amax(dim=(2, 3), keepdim=True) + self.eps)         # Eq. 5
        th = self.thetas[kstar % self.K]                                     # (B,1,H,W)
        o = torch.cat([c * torch.cos(2 * th), c * torch.sin(2 * th)], 1)     # Eq. 6
        return torch.cat([c, o], 1), c


# ============================================================
# Eq. 7  Residual crease gate:  F~ = F * (1 + A)
# ============================================================
class CreaseGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 1)

    def forward(self, f, P):
        P = F.adaptive_avg_pool2d(P, f.shape[-2:])
        return f * (1.0 + torch.sigmoid(self.conv(P)))


# ============================================================
# Encoder
# ============================================================
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                    nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class PalmLodestarNet(nn.Module):
    def __init__(self, emb_dim=512, reg_dim=128, grid=4, use_compass=True, stem_prior=True,
                 widths=(32, 64, 128, 256), strides=(1, 2, 2, 1), lnorm=False, lnorm_sigma=6.0, multiscale=False):
        super().__init__()
        self.use_compass = use_compass
        self.stem_prior = bool(stem_prior and use_compass)
        self.lnorm = bool(lnorm)                 # local lighting / contrast normalisation of the input
        self.lnorm_sigma = float(lnorm_sigma)
        self.grid = grid
        self.n_regions = grid * grid
        self.prior = CreasePrior(ksize=21, scales=[(3.0, 8.0), (4.5, 12.0)]) if multiscale \
            else CreasePrior()
        in_ch = 4 if self.stem_prior else 1
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        stages, gates, cin = [], [], widths[0]
        for w, s in zip(widths, strides):
            stages.append(nn.Sequential(BasicBlock(cin, w, s), BasicBlock(w, w, 1)))
            gates.append(CreaseGate(w) if use_compass else nn.Identity())
            cin = w
        self.stages = nn.ModuleList(stages)
        self.gates = nn.ModuleList(gates)
        # global embedding keeps the palm layout: grid x grid cells are flattened (no global pooling)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                nn.Linear(cin * grid * grid, emb_dim), nn.BatchNorm1d(emb_dim))
        # one small embedding per palm region (shared 1x1 projection)
        self.reg_proj = nn.Conv2d(cin, reg_dim, 1)
        self.reg_dim = reg_dim

    def forward(self, x01):
        """x01: (B,1,H,W) in [0,1].
        Returns z (B,D) unit, zr (B,R,d) unit, last feature map f, crease map c."""
        xin = local_norm(x01, self.lnorm_sigma) if self.lnorm else (x01 - 0.5) / 0.5
        P, c = self.prior(xin if self.lnorm else x01)
        inp = xin
        if self.stem_prior:
            inp = torch.cat([inp, P], dim=1)
        f = self.stem(inp)
        for stage, gate in zip(self.stages, self.gates):
            f = stage(f)
            if self.use_compass:
                f = gate(f, P)
        fg = F.adaptive_avg_pool2d(f, self.grid)                              # (B,C,G,G)
        z = F.normalize(self.fc(fg), dim=1)
        zr = F.normalize(self.reg_proj(fg).flatten(2).transpose(1, 2), dim=2)  # (B,R,d)
        return z, zr, f, c


# ============================================================
# Eq. 2  ArcFace identity loss (global) + RegionAnchor loss (per region)
# ============================================================
def _arc_logits(cos, onehot, m, s):
    cos = cos.clamp(-1 + 1e-7, 1 - 1e-7)
    sin = torch.sqrt(1.0 - cos ** 2)
    phi = cos * math.cos(m) - sin * math.sin(m)                  # cos(theta + m)
    th, mm = math.cos(math.pi - m), math.sin(math.pi - m) * m
    phi = torch.where(cos > th, phi, cos - mm)                   # keep it monotonic
    return torch.where(onehot, phi, cos) * s


class ArcMargin(nn.Module):
    def __init__(self, emb_dim, num_classes, s=30.0):
        super().__init__()
        self.s = s
        self.num_classes = num_classes
        self.W = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, z, y, m):
        cos = F.linear(z, F.normalize(self.W))
        onehot = F.one_hot(y, self.num_classes).bool()
        return F.cross_entropy(_arc_logits(cos, onehot, m, self.s), y)


class RegionArc(nn.Module):
    """ArcFace on every region: region r of a palm must already tell who the person is."""

    def __init__(self, n_regions, dim, num_classes, s=24.0):
        super().__init__()
        self.s = s
        self.num_classes = num_classes
        self.W = nn.Parameter(torch.randn(n_regions, num_classes, dim) * 0.05)

    def forward(self, zr, y, m):
        B, R, _ = zr.shape
        cos = torch.einsum("brd,rkd->brk", zr, F.normalize(self.W, dim=-1))      # (B,R,K)
        onehot = F.one_hot(y, self.num_classes).bool().unsqueeze(1)             # (B,1,K)
        logits = _arc_logits(cos, onehot, m, self.s)                            # broadcast -> (B,R,K)
        return F.cross_entropy(logits.reshape(B * R, self.num_classes), y.repeat_interleave(R))


# ============================================================
# Eq. 8  Crease anchoring loss
# ============================================================
def crease_anchor_loss(f, c):
    h = f.abs().mean(dim=1, keepdim=True)                            # channel-averaged energy
    cL = F.adaptive_avg_pool2d(c, f.shape[-2:])
    return (1.0 - F.cosine_similarity(h.flatten(1), cL.flatten(1), dim=1)).mean()


# ============================================================
# Eq. 9-11  StyleMirage: swap low-frequency amplitude, keep phase
# ============================================================
@torch.no_grad()
def style_mirage(x, donor, beta=0.15):
    B, _, H, W = x.shape
    fx, fd = torch.fft.fft2(x), torch.fft.fft2(donor)
    ax, px = torch.fft.fftshift(fx.abs(), dim=(-2, -1)), fx.angle()
    ad = torch.fft.fftshift(fd.abs(), dim=(-2, -1))
    b = max(1, int(beta * min(H, W) / 2))
    mask = torch.zeros(1, 1, H, W, device=x.device)
    mask[:, :, H // 2 - b:H // 2 + b + 1, W // 2 - b:W // 2 + b + 1] = 1.0   # M_beta
    alpha = torch.rand(B, 1, 1, 1, device=x.device)
    a_mix = mask * ((1 - alpha) * ax + alpha * ad) + (1 - mask) * ax          # Eq. 10
    a_mix = torch.fft.ifftshift(a_mix, dim=(-2, -1))
    out = torch.fft.ifft2(torch.polar(a_mix, px)).real                        # Eq. 11
    return out.clamp(0, 1)


# ============================================================
# Eq. 12-13  crease-stability weight and consistency loss (global + regional)
# ============================================================
def mirage_loss(z, z_t, zr, zr_t, c_s, c_t, kappa=10.0):
    omega = torch.exp(-kappa * (c_s - c_t).abs().mean(dim=(1, 2, 3))).detach()   # Eq. 12
    l_glob = 1.0 - (z * z_t).sum(1)                                              # (B,)
    l_reg = 1.0 - (zr * zr_t).sum(2).mean(1)                                     # (B,)
    return (omega * 0.5 * (l_glob + l_reg)).mean()                               # Eq. 13


# ============================================================
# Augmentations (all on GPU)
# ============================================================
def random_affine(x, rot=5.0, trans=0.06, scale=0.05):
    B, dev = x.size(0), x.device
    a = (torch.rand(B, device=dev) * 2 - 1) * rot * math.pi / 180
    s = 1 + (torch.rand(B, device=dev) * 2 - 1) * scale
    tx = (torch.rand(B, device=dev) * 2 - 1) * trans * 2
    ty = (torch.rand(B, device=dev) * 2 - 1) * trans * 2
    theta = torch.stack([torch.stack([torch.cos(a) / s, -torch.sin(a) / s, tx], 1),
                         torch.stack([torch.sin(a) / s, torch.cos(a) / s, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def random_erase(x, p=0.3, lo=0.10, hi=0.30):
    """Cut out one random rectangle (filled with the image mean) in a fraction p of the images.
    Teaches the model to survive shiny / blocked regions, like the regional matching needs."""
    B, _, H, W = x.shape
    dev = x.device
    ys = torch.arange(H, device=dev).view(1, 1, H, 1).float()
    xs = torch.arange(W, device=dev).view(1, 1, 1, W).float()
    eh = torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi) * H
    ew = torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi) * W
    cy = torch.rand(B, 1, 1, 1, device=dev) * H
    cx = torch.rand(B, 1, 1, 1, device=dev) * W
    m = ((ys - cy).abs() < eh / 2) & ((xs - cx).abs() < ew / 2)               # (B,1,H,W)
    m = m & (torch.rand(B, 1, 1, 1, device=dev) < p)
    fill = x.mean(dim=(2, 3), keepdim=True)
    return torch.where(m, fill, x)


def gaussian_blur(x, sigma):
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def random_degrade(x, p=0.5):
    """Make a fraction p of the images blurrier and noisier (like a cheaper / contactless camera)."""
    B, dev = x.size(0), x.device
    xb = gaussian_blur(x, float(np.random.uniform(0.6, 2.0)))
    x = torch.where(torch.rand(B, 1, 1, 1, device=dev) < p, xb, x)
    amp = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.0, 0.03) \
        * (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    return (x + torch.randn_like(x) * amp).clamp(0, 1)


def local_norm(x, sigma=6.0, eps=1e-3):
    """Remove slow lighting and contrast changes: (x - local mean) / local std.
    x: (B,1,H,W). Lines stay dark (negative), flat skin goes to about 0."""
    d = x - gaussian_blur(x, sigma)
    return d / torch.sqrt(gaussian_blur(d * d, sigma) + eps)


def random_device_style(x, strong=False):
    """Change gamma, contrast, brightness (and blur / low-res if strong) to mimic another device."""
    B, dev = x.size(0), x.device
    lo, hi = (0.6, 1.7) if strong else (0.8, 1.25)
    gamma = torch.exp(torch.empty(B, 1, 1, 1, device=dev).uniform_(math.log(lo), math.log(hi)))
    x = x.clamp(1e-4, 1.0) ** gamma
    cl, ch = (0.6, 1.4) if strong else (0.8, 1.2)
    contrast = torch.empty(B, 1, 1, 1, device=dev).uniform_(cl, ch)
    bright = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.1, 0.1) if strong else 0.0
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean + bright).clamp(0, 1)
    if strong:
        if np.random.rand() < 0.5:
            x = gaussian_blur(x, float(np.random.uniform(0.5, 1.5)))
        if np.random.rand() < 0.5:
            h, w = x.shape[-2:]
            sc = float(np.random.uniform(0.4, 0.8))
            x = F.interpolate(x, size=(max(8, int(h * sc)), max(8, int(w * sc))),
                              mode="bilinear", align_corners=False)
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x.clamp(0, 1)


@torch.no_grad()
def make_shifted(X_u8, device, seed=1234, bs=16):
    """Pseudo-target set: source-validation images with strong random device changes.
    Fixed seed, so every epoch sees the same set. Used ONLY to choose eta (no target data)."""
    out = []
    np_state = np.random.get_state()
    devs = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(seed)
        np.random.seed(seed)
        for i in range(0, X_u8.size(0), bs):
            x = X_u8[i:i + bs].to(device).float() / 255.0
            x = random_device_style(x, strong=True)
            out.append((x * 255.0).round().clamp(0, 255).to(torch.uint8).cpu())
    np.random.set_state(np_state)
    return torch.cat(out)


# ============================================================
# Eq. 14-17  TrustTide matching  +  EER / Rank-1 (GPU, histogram based)
# ============================================================
@torch.no_grad()
def extract_all(model, X_u8, device, bs=256):
    """Returns z (N,D), regional vectors zr (N,R,d), trust t (N,R)."""
    model.eval()
    zs, zrs, ts = [], [], []
    for i in range(0, X_u8.size(0), bs):
        x = X_u8[i:i + bs].to(device).float() / 255.0
        z, zr, f, c = model(x)
        ts.append(F.adaptive_avg_pool2d(c, model.grid).flatten(1))            # Eq. 15 (B,R)
        zs.append(z)
        zrs.append(zr)
    return torch.cat(zs), torch.cat(zrs), torch.cat(ts)


def _eer_from_hist(hg, hi):
    ng, ni = float(hg.sum().item()), float(hi.sum().item())
    if ng == 0 or ni == 0:
        return float("nan")
    frr = torch.cumsum(hg, 0).double() / ng              # genuine pairs at or below bin i
    far = 1.0 - torch.cumsum(hi, 0).double() / ni        # impostor pairs above bin i
    i = int(torch.argmin((frr - far).abs()).item())
    return float(100.0 * (frr[i] + far[i]).item() / 2.0)


@torch.no_grad()
def evaluate_all(z, zr, t, labels, etas, tau, bins=4000, chunk=128):
    """All pairs i<j. Returns {eta: {"eer": EER %, "rank1": Rank-1 %}}.
    Rank-1 = leave-one-out nearest neighbour inside the set.
    Global and regional scores are computed once and mixed for every eta."""
    N, dev = z.size(0), z.device
    lab = torch.as_tensor(np.asarray(labels), device=dev)
    logt = torch.log(t.clamp_min(1e-6))
    idx = torch.arange(N, device=dev)
    need_local = any(e > 0 for e in etas)
    hg = {e: torch.zeros(bins, dtype=torch.long, device=dev) for e in etas}
    hi = {e: torch.zeros(bins, dtype=torch.long, device=dev) for e in etas}
    hits = {e: torch.zeros((), dtype=torch.long, device=dev) for e in etas}
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        s_g = z[i0:i1] @ z.T                                                  # global cosine
        s_l = None
        if need_local:
            if zr.dim() == 4:                                                 # shift-tolerant: best of S shifts
                s_reg = torch.einsum("crd,nsrd->cnsr", zr[i0:i1, 0], zr).amax(dim=2)
            else:
                s_reg = torch.einsum("crd,nrd->cnr", zr[i0:i1], zr)           # region cosines
            w = torch.softmax((logt[i0:i1, None, :] + logt[None, :, :]) / (2 * tau), dim=-1)  # Eq. 16
            s_l = (w * s_reg).sum(-1)
            del s_reg, w
        rows = torch.arange(i1 - i0, device=dev)
        upper = idx[None, :] > idx[i0:i1, None]
        same = lab[i0:i1, None] == lab[None, :]
        gen_m, imp_m = upper & same, upper & ~same
        for e in etas:
            s = s_g if e == 0 else (1.0 - e) * s_g + e * s_l                  # Eq. 17
            sn = s.clone()
            sn[rows, idx[i0:i1]] = -1e9                                       # ignore the query itself
            hits[e] += (lab[sn.argmax(1)] == lab[i0:i1]).sum()
            b = ((s.clamp(-1, 1) + 1.0) * 0.5 * (bins - 1)).long()
            hg[e] += torch.bincount(b[gen_m], minlength=bins)
            hi[e] += torch.bincount(b[imp_m], minlength=bins)
    return {e: {"eer": _eer_from_hist(hg[e], hi[e]), "rank1": 100.0 * hits[e].item() / N}
            for e in etas}


def evaluate(model, X_u8, labels, etas, tau, device):
    z, zr, t = extract_all(model, X_u8, device)
    return evaluate_all(z, zr, t, labels, etas, tau)


# ============================================================
# Alignment-tolerant TrustTide (test time only, no retraining)
# Different datasets crop / scale the palm a little differently. Region r of palm a is compared
# with region r of palm b after b is moved / zoomed / turned a little; the best one counts.
# ============================================================
def make_transforms(n=1, step=4, scales=(1.0,), rots=(0.0,)):
    """Identity first, then every (dx, dy, scale, rotation_deg) combination."""
    out = [(0, 0, 1.0, 0.0)]
    for r in rots:
        for sc in scales:
            for dy in range(-n, n + 1):
                for dx in range(-n, n + 1):
                    t = (dx * step, dy * step, float(sc), float(r))
                    if t != out[0]:
                        out.append(t)
    return out


def _warp(x, dx, dy, sc, rot):
    B, _, H, W = x.shape
    a = math.radians(rot)
    theta = x.new_tensor([[math.cos(a) / sc, -math.sin(a) / sc, 2.0 * dx / W],
                          [math.sin(a) / sc, math.cos(a) / sc, 2.0 * dy / H]])
    theta = theta.unsqueeze(0).expand(B, -1, -1).contiguous()
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def extract_shifted(model, X_u8, device, transforms, bs=64):
    """transforms: list of (dx, dy, scale, rot); the FIRST one must be the identity.
    Returns z (N,D), zr (N,S,R,d), trust t (N,R)."""
    model.eval()
    zs, zrs, ts = [], [], []
    for i in range(0, X_u8.size(0), bs):
        x = X_u8[i:i + bs].to(device).float() / 255.0
        z, zr0, f, c = model(x)
        zs.append(z)
        ts.append(F.adaptive_avg_pool2d(c, model.grid).flatten(1))
        per = [zr0]
        for dx, dy, sc, rot in transforms[1:]:
            per.append(model(_warp(x, dx, dy, sc, rot))[1])
        zrs.append(torch.stack(per, dim=1))                                   # (B,S,R,d)
    return torch.cat(zs), torch.cat(zrs), torch.cat(ts)


def evaluate_shift(model, X_u8, labels, etas, tau, device, transforms):
    z, zrs, t = extract_shifted(model, X_u8, device, transforms)
    chunk = int(max(4, min(128, 1.5e8 / (z.size(0) * zrs.size(1) * zrs.size(2)))))
    return evaluate_all(z, zrs, t, labels, etas, tau, chunk=chunk)