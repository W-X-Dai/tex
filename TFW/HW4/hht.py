import time

import matplotlib
import numpy as np
from scipy.interpolate import make_interp_spline

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_extremes(y):
    d = np.diff(y)
    d_nz = np.sign(d)
    for i in range(1, len(d_nz)):
        if d_nz[i] == 0:
            d_nz[i] = d_nz[i - 1]
    change = np.diff(d_nz)
    peaks = np.where(change < 0)[0] + 1
    dips = np.where(change > 0)[0] + 1
    return peaks, dips


def envelope(t, y, idx):
    tk = np.concatenate(([t[0]], t[idx], [t[-1]]))
    yk = np.concatenate(([y[idx[0]]], y[idx], [y[idx[-1]]]))
    if idx[0] == 0:
        tk, yk = tk[1:], yk[1:]
    if idx[-1] == len(t) - 1:
        tk, yk = tk[:-1], yk[:-1]
    k = min(3, len(tk) - 1)
    return make_interp_spline(tk, yk, k=k)(t)


def hht(x, t, thr, K=100, return_trend=False):
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    imfs = []
    # Step 1: initial
    y = x.copy()
    n, k = 1, 1
    while True:
        peaks, dips = find_extremes(y)
        if len(peaks) < 1 or len(dips) < 1:
            break
        # Steps 2~3: local peaks -> upper envelope e_max(t)
        e_max = envelope(t, y, peaks)
        # Steps 4~5: local dips  -> lower envelope e_min(t)
        e_min = envelope(t, y, dips)
        # Step 6-1: mean,  Step 6-2: residue
        z = (e_max + e_min) / 2
        h = y - z
        # Step 7: check whether h_k(t) is an IMF
        hp, hd = find_extremes(h)
        is_imf = False
        if len(hp) >= 1 and len(hd) >= 1:
            cond1 = np.all(h[hp] > 0) and np.all(h[hd] < 0)
            u1 = envelope(t, h, hp)
            u0 = envelope(t, h, hd)
            cond2 = np.all(np.abs(u1 + u0) / 2 <= thr)
            is_imf = cond1 and cond2
        if is_imf or k >= K:
            imfs.append(h)
            # Step 8: x0(t) = x(t) - sum_{s=1}^{n} c_s(t)
            x0 = x - np.sum(imfs, axis=0)
            p0, d0 = find_extremes(x0)
            if len(p0) + len(d0) <= 3:
                break
            y = x0
            n, k = n + 1, 1
        else:
            y = h
            k = k + 1
    y_out = np.array(imfs)
    if return_trend:
        return y_out, x - np.sum(imfs, axis=0)
    return y_out


if __name__ == "__main__":
    t = np.arange(0, 10.0 + 1e-9, 0.01)
    x = 0.2 * t + np.cos(2 * np.pi * t) + 0.4 * np.cos(10 * np.pi * t)
    thr = 0.2

    t0 = time.time()
    y = hht(x, t, thr)
    print("running time: %.4f s" % (time.time() - t0))
    x0 = x - y.sum(axis=0)
    print("number of IMFs:", y.shape[0])

    m = (t >= 1) & (t <= 9)
    ref = [0.4 * np.cos(10 * np.pi * t), np.cos(2 * np.pi * t)]
    for i in range(min(2, y.shape[0])):
        err = np.sqrt(np.mean((y[i, m] - ref[i][m]) ** 2))
        print("IMF%d RMS error (1<=t<=9): %.4f" % (i + 1, err))
    print("x0 RMS error vs 0.2t (1<=t<=9): %.4f" % np.sqrt(np.mean((x0[m] - 0.2 * t[m]) ** 2)))

    rows = y.shape[0] + 2
    fig, ax = plt.subplots(rows, 1, figsize=(9, 1.8 * rows), sharex=True)
    ax[0].plot(t, x, "k"); ax[0].set_ylabel("x(t)")
    for i in range(y.shape[0]):
        ax[i + 1].plot(t, y[i], "b"); ax[i + 1].set_ylabel("IMF%d" % (i + 1))
    ax[-1].plot(t, x0, "r", label="x0(t)")
    ax[-1].plot(t, 0.2 * t, "k--", lw=0.8, label="0.2t")
    ax[-1].set_ylabel("x0(t)"); ax[-1].legend(loc="upper left")
    ax[-1].set_xlabel("t")
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("HHT_result.png", dpi=150)
