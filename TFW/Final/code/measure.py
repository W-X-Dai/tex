"""Measured and predicted retention (Tables 4, 8, 11, 12, Figure 10)."""
import os, sys
from multiprocessing import Pool
import numpy as np
from scipy import ndimage

ROOT = sys.argv[1]                  # raw/, mask/, samples/<model>/s<level>/, one .npy per nodule
N, BETA = 64, 3.23
MODELS, LEVELS, SCALES = ("v2", "a42", "x1", "x4"), (50, 100, 250), (1, 4)
GROUPS = {"one-axis": ("daa", "ada", "aad"), "two-axis": ("dda", "dad", "add"), "HHH": ("ddd",)}
load = lambda *p: np.load(os.path.join(ROOT, *p)).squeeze().astype(float)

# ---------- undecimated Haar transform ----------
def band(x, code):
    """Coefficient at p uses the voxels p and p+1 along each axis."""
    for ax, c in enumerate(code):
        y = np.roll(x, -1, axis=ax)
        x = (x + y) / np.sqrt(2) if c == "a" else (x - y) / np.sqrt(2)
    return x

def complete_positions(mask):
    """Positions whose 2x2x2 support lies inside the mask eroded by three voxels."""
    inside = ndimage.binary_erosion(mask > 0.5, iterations=3)
    c = inside.copy()
    for ax in range(3):
        c &= np.roll(c, -1, axis=ax)
    return inside, c

# ---------- prediction: perfect denoiser with the standard sampler ----------
ab = np.concatenate([[1.0], np.cumprod(1 - np.linspace(1e-4, 2e-2, 1000))])

def retention(S, s):
    v = ab[s] * S + 1 - ab[s]
    for t in range(s, 0, -1):
        bt = 1 - ab[t] / ab[t - 1]
        g = np.sqrt(ab[t]) * S / (ab[t] * S + 1 - ab[t])
        c1 = np.sqrt(ab[t - 1]) * bt / (1 - ab[t])
        c2 = np.sqrt(1 - bt) * (1 - ab[t - 1]) / (1 - ab[t])
        v = (c1 * g + c2) ** 2 * v + bt * (1 - ab[t - 1]) / (1 - ab[t])   # last term is 0 at t = 1
    return v / S

LOGP = np.linspace(np.log(1e-9), 0, 120)          # grid of local texture powers

def prediction_tables():
    """R_b for every group, data scale and level, as a function of the local power."""
    w = 2 * np.pi * np.fft.fftfreq(N)
    W = np.meshgrid(w, w, w, indexing="ij")
    k = np.sqrt(sum(x ** 2 for x in W)).ravel()
    radius, idx = np.unique(np.round(k, 10), return_inverse=True)
    resp = {"a": lambda x: 2 * np.cos(x / 2) ** 2, "d": lambda x: 2 * np.sin(x / 2) ** 2}
    tab = {}
    for name, codes in GROUPS.items():
        H = sum(np.prod([resp[c](x) for c, x in zip(code, W)], axis=0) for code in codes)
        h = np.bincount(idx, weights=H.ravel())[1:]             # drop the zero frequency
        S0 = radius[1:] ** -BETA
        unit = (h * S0).sum() / N ** 3 / len(codes)             # mean band power of S0
        S = np.exp(LOGP)[:, None] / unit * S0
        for q in SCALES:
            for s in LEVELS:
                tab[name, q, s] = (h * S * retention(q * q * S, s)).sum(1) / (h * S).sum(1)
    return tab

# ---------- one nodule ----------
def measure(name):
    inside, C = complete_positions(load("mask", name))
    if inside.sum() < 50 or C.sum() < 32:
        return None
    real, out = load("raw", name), {"patient": name.split("-VOI")[0]}
    gen = {(m, s): load("samples", m, f"s{s}", name) for m in MODELS for s in LEVELS}
    for g, codes in GROUPS.items():
        w2 = sum(band(real, c) ** 2 for c in codes)
        out[g, "real"] = w2[C].sum()
        for (m, s), x in gen.items():
            out[g, m, s] = sum((band(x, c) ** 2)[C].sum() for c in codes)
        # local power: mean over the group and a 5x5x5 neighborhood of complete positions
        num = ndimage.uniform_filter(w2 / len(codes) * C, 5, mode="wrap")
        den = ndimage.uniform_filter(C.astype(float), 5, mode="wrap")
        logp = np.log(np.clip(num[C] / den[C], 1.1e-9, 0.99))
        for q in SCALES:
            for s in LEVELS:
                out[g, "theory", q, s] = (w2[C] * np.interp(logp, LOGP, TAB[g, q, s])).sum()
    return out

if __name__ == "__main__":
    TAB = prediction_tables()
    names = sorted(os.listdir(os.path.join(ROOT, "samples", "v2", "s100")))
    with Pool(8) as p:
        rows = [r for r in p.map(measure, names) if r]
    patients = sorted({r["patient"] for r in rows})
    print(f"{len(names)} test nodules, {len(rows)} large enough, {len(patients)} patients")
    A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "patient"}

    # patient bootstrap; the same resamples serve all models, so differences are paired
    member = {q: [i for i, r in enumerate(rows) if r["patient"] == q] for q in patients}
    rng = np.random.default_rng(0)
    boots = [np.array([i for j in rng.choice(len(patients), len(patients)) for i in member[patients[j]]])
             for _ in range(2000)]
    everyone = np.arange(len(rows))

    def show(f, keep=everyone, fmt="%.2f [%.2f, %.2f]"):
        b = [f(i[np.isin(i, keep)]) for i in boots]
        return fmt % (f(keep), *np.percentile(b, [2.5, 97.5]))

    signed = lambda f: show(f, fmt="%+.2f [%+.2f, %+.2f]")
    ret = lambda g, *key: lambda i: A[(g, *key)][i].sum() / A[g, "real"][i].sum()
    gain = lambda g, a, b, s: lambda i: ret(g, b, s)(i) - ret(g, a, s)(i)
    for s in LEVELS:
        print(f"\n== splice level s = {s}: retention ==")
        for g in GROUPS:
            print(f"{g:9s} theory x1 {ret(g, 'theory', 1, s)(everyone):.2f}  x4 {ret(g, 'theory', 4, s)(everyone):.2f}")
            for m in MODELS:
                print(f"{'':9s} {m:4s} {show(ret(g, m, s))}")
        print("-- power regained, and sampler share of the loss of v2")
        for a, b in (("v2", "a42"), ("v2", "x1"), ("x1", "x4")):
            for g in GROUPS:
                print(f"{a:>3s} -> {b:3s} {g:15s} {signed(gain(g, a, b, s))}")
            print(f"{a:>3s} -> {b:3s} HHH - one-axis  "
                  + signed(lambda i: gain("HHH", a, b, s)(i) - gain("one-axis", a, b, s)(i)))
        for g in GROUPS:
            print(f"share      {g:15s} " + show(lambda i: (1 - ret(g, "theory", 1, s)(i)) / (1 - ret(g, "v2", s)(i))))

    print("\n== nodules grouped by real HHH power, s = 100 ==")
    order = np.argsort(-A["HHH", "real"])
    for g in GROUPS:
        print(f"{g:9s} power held by the strongest 8: {np.sort(A[g, 'real'])[-8:].sum() / A[g, 'real'].sum():.2f}")
    for label, keep in (("strong", order[:28]), ("middle", order[28:56]), ("weak", order[56:])):
        for g in GROUPS:
            print(f"{label:6s} {g:9s} theory x1 {ret(g, 'theory', 1, 100)(keep):.2f}  "
                  + "  ".join(f"{m} {show(ret(g, m, 100), keep)}" for m in ("v2", "x1", "x4")))
