import sys
import time
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

matplotlib.use("Agg")

_a = np.sqrt(10.0)
_b = np.sqrt(5.0 + 2.0 * _a)
G = np.array([
    1 + _a - _b,
    5 + _a - 3 * _b,
    10 - 2 * _a - 2 * _b,
    10 - 2 * _a + 2 * _b,
    5 + _a + 3 * _b,
    1 + _a + _b,
]) / (16 * np.sqrt(2.0))
K = len(G)
H = np.array([(-1) ** n * G[K - 1 - n] for n in range(K)])


def _analysis(x, f, axis):
    x = np.moveaxis(x, axis, 0)
    N = x.shape[0]
    y = np.zeros(((N + K - 2) // 2 + 1,) + x.shape[1:])
    for k in range(K):
        n0, n1 = (k + 1) // 2, (N - 1 + k) // 2
        y[n0:n1 + 1] += f[k] * x[2 * n0 - k:2 * n1 - k + 1:2]
    return np.moveaxis(y, 0, axis)


def _synthesis(yL, yH, N, axis):
    yL = np.moveaxis(yL, axis, 0)
    yH = np.moveaxis(yH, axis, 0)
    L = yL.shape[0]
    buf = np.zeros((2 * L + K - 2,) + yL.shape[1:])
    for k in range(K):
        s = K - 1 - k
        buf[s:s + 2 * L:2] += G[k] * yL + H[k] * yH
    return np.moveaxis(buf[K - 1:K - 1 + N], 0, axis)


def wavedbc6(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2-D (gray-level) array")
    v1L, v1H = _analysis(x, G, 1), _analysis(x, H, 1)
    return (
        _analysis(v1L, G, 0),
        _analysis(v1L, H, 0),
        _analysis(v1H, G, 0),
        _analysis(v1H, H, 0),
    )


def iwavedbc6(x1L, x1H1, x1H2, x1H3, shape=None):
    x1L, x1H1, x1H2, x1H3 = (np.asarray(s, dtype=np.float64) for s in (x1L, x1H1, x1H2, x1H3))
    M, N = shape or (2 * x1L.shape[0] - K, 2 * x1L.shape[1] - K)
    v1L = _synthesis(x1L, x1H1, M, 0)
    v1H = _synthesis(x1H2, x1H3, M, 0)
    return _synthesis(v1L, v1H, N, 1)


def imread_double(filename):
    return np.asarray(Image.open(filename).convert("L"), dtype=np.float64)


if __name__ == "__main__":
    x = imread_double(sys.argv[1] if len(sys.argv) > 1 else "camera.png")

    t0 = time.perf_counter()
    bands = wavedbc6(x)
    t1 = time.perf_counter()
    xr = iwavedbc6(*bands, x.shape)
    t2 = time.perf_counter()

    E = np.sum(x ** 2)
    print("input size:", x.shape, " subband size:", bands[0].shape)
    print("max |x - xr| = %.3e" % np.max(np.abs(x - xr)))
    print("energy ratio of x1L, x1H1, x1H2, x1H3 (%):", [f"{100 * np.sum(s ** 2) / E:.4f}" for s in bands])
    print(f"time: forward {t1 - t0:.4f} s, inverse {t2 - t1:.4f} s")

    fig, ax = plt.subplots(2, 3, figsize=(11, 7.6))
    x1L, x1H1, x1H2, x1H3 = bands
    items = [
        (x, "input x[m, n]", 255),
        (x1L, "x1,L", 510),
        (np.abs(x1H1), "|x1,H1|", 60),
        (xr, "reconstructed x[m, n]", 255),
        (np.abs(x1H2), "|x1,H2|", 60),
        (np.abs(x1H3), "|x1,H3|", 60),
    ]
    for a, (im, title, vmax) in zip(ax.flat, items):
        a.imshow(im, cmap="gray", vmin=0, vmax=vmax)
        a.set_title(title)
        a.axis("off")
    fig.tight_layout()
    fig.savefig("DWT_result.png", dpi=150)