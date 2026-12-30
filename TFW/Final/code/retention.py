import numpy as np

N, BETA = 64, 3.23                       # grid size, spectral exponent of real nodules
b = np.linspace(1e-4, 2e-2, 1000)        # DDPM noise schedule
ab = np.concatenate([[1.0], np.cumprod(1 - b)])      # ab[t], t = 0..T

def retention(S, s):
    """Power left per mode, v_0 / S: perfect denoiser + standard sampler from level s."""
    v = ab[s] * S + 1 - ab[s]
    for t in range(s, 0, -1):
        bt = 1 - ab[t] / ab[t - 1]
        g = np.sqrt(ab[t]) * S / (ab[t] * S + 1 - ab[t])
        c1 = np.sqrt(ab[t - 1]) * bt / (1 - ab[t])
        c2 = np.sqrt(1 - bt) * (1 - ab[t - 1]) / (1 - ab[t])
        var = 0.0 if t == 1 else bt * (1 - ab[t - 1]) / (1 - ab[t])
        v = (c1 * g + c2) ** 2 * v + var
    return v / S

w = 2 * np.pi * np.fft.fftfreq(N)
W = np.meshgrid(w, w, w, indexing="ij")
k = np.sqrt(sum(x ** 2 for x in W)); k[0, 0, 0] = np.inf
S = k ** -BETA                           # power-law spectrum, zero mean mode
resp = {"a": lambda x: 2 * np.cos(x / 2) ** 2, "d": lambda x: 2 * np.sin(x / 2) ** 2}
H = {c: np.prod([resp[l](x) for l, x in zip(c, W)], axis=0)
     for c in ("daa", "ada", "aad", "dda", "dad", "add", "ddd")}
groups = {"one-axis": ("daa", "ada", "aad"), "two-axis": ("dda", "dad", "add"), "HHH": ("ddd",)}

S *= (57.3 / 2048) ** 2 / np.mean([(h * S).mean() for h in H.values()])   # 57.3 HU rms detail
keep = S > 0
for scale in (1, 4):                     # data as is, data multiplied by 4
    r = retention(scale ** 2 * S[keep], 100)
    for name, codes in groups.items():
        h = sum(H[c] for c in codes)[keep]
        print(f"x{scale} {name:9s} {(h * S[keep] * r).sum() / (h * S[keep]).sum():.3f}")
