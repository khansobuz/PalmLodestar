"""Computational cost of: Backbone | Backbone + CC (CreaseCompass) | PalmLodestar.
Click Run (same folder as palm_lodestar.py). Prints the table and the LaTeX rows.
Params / FLOPs: one 128x128 image.  Timing: warm-up + median, CUDA-synchronised.
"""
import time, statistics
import torch
from palm_lodestar import (PalmLodestarNet, ArcMargin, RegionArc, crease_anchor_loss,
                           style_mirage, mirage_loss, random_device_style)

NUM_CLASSES = 600      # TJU source (training heads only; not used at inference)
BS_TRAIN, BS_INFER = 64, 64
WARM, ITERS = 15, 40
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VARIANTS = {
    # name: (model kwargs, use_mirage, use_region)
    "Backbone":      (dict(use_compass=False, stem_prior=False, lnorm=False), False, False),
    "Backbone + CC": (dict(use_compass=True,  stem_prior=True,  lnorm=False), False, False),
    "PalmLodestar":  (dict(use_compass=True,  stem_prior=True,  lnorm=True),  True,  True),
}


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn):
    for _ in range(WARM):
        fn()
    sync()
    ts = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def count_flops(model):
    """FLOPs of one forward pass for ONE image (2 x MACs)."""
    x = torch.rand(1, 1, 128, 128, device=dev)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model(x)
        return fc.get_total_flops()
    except Exception:
        macs = [0]
        def hook(m, i, o):
            if isinstance(m, torch.nn.Conv2d):
                macs[0] += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
            else:
                macs[0] += m.in_features * m.out_features
        hs = [m.register_forward_hook(hook) for m in model.modules()
              if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        with torch.no_grad():
            model(x)
        for h in hs:
            h.remove()
        return 2 * macs[0]


def measure(name, kw, use_mirage, use_region):
    model = PalmLodestarNet(512, 128, 4, **kw).to(dev)
    head = ArcMargin(512, NUM_CLASSES).to(dev)
    rhead = RegionArc(model.n_regions, 128, NUM_CLASSES).to(dev) if use_region else None
    use_cc = kw["use_compass"]
    params_m = sum(p.numel() for p in model.parameters()) / 1e6      # deployed network
    flops = count_flops(model.eval())

    # ---- training step (forward + loss + backward + optimizer), ms per source image
    params = list(model.parameters()) + list(head.parameters()) + (list(rhead.parameters()) if rhead else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=5e-4)
    x = torch.rand(BS_TRAIN, 1, 128, 128, device=dev)
    y = torch.randint(0, NUM_CLASSES, (BS_TRAIN,), device=dev)
    m = 0.3
    model.train()

    def step():
        B = x.size(0)
        if use_mirage:
            donor = random_device_style(x[torch.randperm(B, device=dev)], strong=True)
            x_t = style_mirage(x, donor, beta=0.15)
            z_a, zr_a, f_a, c_a = model(torch.cat([x, x_t]))
            z_s, z_t, zr_s, zr_t = z_a[:B], z_a[B:], zr_a[:B], zr_a[B:]
            f_s, c_s, c_t = f_a[:B], c_a[:B], c_a[B:]
            loss = 0.5 * (head(z_s, y, m) + head(z_t, y, m))
            if rhead is not None:
                loss = loss + 0.5 * (rhead(zr_s, y, 0.5 * m) + rhead(zr_t, y, 0.5 * m))
            loss = loss + mirage_loss(z_s, z_t, zr_s, zr_t, c_s, c_t, 10.0)
        else:
            z_s, zr_s, f_s, c_s = model(x)
            loss = head(z_s, y, m)
        if use_cc:
            loss = loss + 0.1 * crease_anchor_loss(f_s, c_s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    t_train = timeit(step) / BS_TRAIN * 1000

    # ---- inference: embedding extraction, batch of 64 and batch of 1
    model.eval()
    xb = torch.rand(BS_INFER, 1, 128, 128, device=dev)
    x1 = torch.rand(1, 1, 128, 128, device=dev)
    with torch.no_grad():
        t_inf = timeit(lambda: model(xb)) / BS_INFER * 1000
        t_inf1 = timeit(lambda: model(x1)) * 1000
    return dict(name=name, params=params_m, flops=flops / 1e9, macs=flops / 2e9,
                train=t_train, infer=t_inf, infer1=t_inf1)


def main():
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == 'cuda' else ""))
    rows = []
    for name, (kw, mir, reg) in VARIANTS.items():
        r = measure(name, kw, mir, reg)
        rows.append(r)
        print(f"done {name}")
    print("\n" + "=" * 86)
    print(f"{'Metric':<24}" + "".join(f"{r['name']:>20}" for r in rows))
    print("-" * 86)
    print(f"{'Params (M)':<24}" + "".join(f"{r['params']:>20.3f}" for r in rows))
    print(f"{'FLOPs (G) = 2xMACs':<24}" + "".join(f"{r['flops']:>20.3f}" for r in rows))
    print(f"{'MACs (G)':<24}" + "".join(f"{r['macs']:>20.3f}" for r in rows))
    print(f"{'Training (ms/img)':<24}" + "".join(f"{r['train']:>20.3f}" for r in rows))
    print(f"{'Inference (ms/img,b64)':<24}" + "".join(f"{r['infer']:>20.3f}" for r in rows))
    print(f"{'Inference (ms, b=1)':<24}" + "".join(f"{r['infer1']:>20.3f}" for r in rows))
    print("=" * 86)
    print("\nLaTeX rows (FLOPs here = MACs, as most papers report; use 'flops' if you prefer 2xMACs):")
    print(r"Params (M)          & " + " & ".join(f"{r['params']:.2f}" for r in rows) + r" \\")
    print(r"FLOPs (G)           & " + " & ".join(f"{r['macs']:.2f}" for r in rows) + r" \\")
    print(r"Training (ms/img)   & " + " & ".join(f"{r['train']:.2f}" for r in rows) + r" \\")
    print(r"Inference (ms/img)  & " + " & ".join(f"{r['infer']:.2f}" for r in rows) + r" \\")
    print("\nNote: PalmLodestar uses the same network at test time as Backbone + CC plus the local "
          "normalisation; StyleMirage and RegionAnchor add cost only during training.")


if __name__ == "__main__":
    main()