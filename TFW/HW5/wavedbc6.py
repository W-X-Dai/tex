"""
2-D discrete 6-point Daubechies wavelet transform and its inverse.

    x = double(imread('filename'))              -> x = imread_double('filename')
    [x1L, x1H1, x1H2, x1H3] = wavedbc6(x)       (analysis)
    x = iwavedbc6(x1L, x1H1, x1H2, x1H3)        (synthesis)

x[m, n]: m is the row index (axis 0) and n is the column index (axis 1).
Run the demo:  python wavedbc6.py [image filename]
"""
import sys
import time
import numpy as np

# ---------------------------------------------------------------------------
# Filters (orthonormal wavelet, 2p = 6 points, p = 3 vanishing moments)
# ---------------------------------------------------------------------------
_a = np.sqrt(10.0)
_b = np.sqrt(5.0 + 2.0 * _a)
# Lowpass g[n], n = 0..5 = [0.0352 -0.0854 -0.1350 0.4599 0.8069 0.3327]
# (closed form is used, since 4 decimals would limit the reconstruction accuracy)
G = np.array([1 + _a - _b,
              5 + _a - 3 * _b,
              10 - 2 * _a - 2 * _b,
              10 - 2 * _a + 2 * _b,
              5 + _a + 3 * _b,
              1 + _a + _b]) / (16 * np.sqrt(2.0))
K = len(G)                                     # K = 6
H = np.array([(-1) ** n * G[K - 1 - n] for n in range(K)])   # h[n] = (-1)^n g[5-n]
# Synthesis filters: g1[n] = g[-n], h1[n] = h[-n], n = -5..0


def _analysis(x, f, axis):
    """Convolution with f[k] and downsampling by 2 along one axis:
           y[n] = sum_{k=0}^{K-1} x[2n-k] f[k],   x[n] = 0 outside 0 <= n < N.
       All nonzero outputs are kept: 0 <= 2n <= N+K-2."""
    x = np.moveaxis(x, axis, 0)
    N = x.shape[0]
    L = (N + K - 2) // 2 + 1                   # output length
    y = np.zeros((L,) + x.shape[1:])
    for k in range(K):
        # n must satisfy 0 <= 2n-k <= N-1
        n0 = (k + 1) // 2
        n1 = (N - 1 + k) // 2
        y[n0:n1 + 1] += f[k] * x[2 * n0 - k: 2 * n1 - k + 1: 2]
    return np.moveaxis(y, 0, axis)


def _synthesis(yL, yH, N, axis):
    """Upsampling by 2, convolution with g1[n] = g[-n], h1[n] = h[-n], and sum:
           x[n] = sum_i ( yL[i] g[2i-n] + yH[i] h[2i-n] ),   0 <= n < N."""
    yL = np.moveaxis(yL, axis, 0)
    yH = np.moveaxis(yH, axis, 0)
    L = yL.shape[0]
    # buf[j] stores x[j-(K-1)], since the synthesis filters start from n = -(K-1)
    buf = np.zeros((2 * L + K - 2,) + yL.shape[1:])
    for k in range(K):
        s = K - 1 - k                          # n = 2i-k  ->  j = 2i-k+K-1
        buf[s: s + 2 * L: 2] += G[k] * yL + H[k] * yH
    return np.moveaxis(buf[K - 1: K - 1 + N], 0, axis)


def wavedbc6(x):
    """One-stage 2-D DWT.  Returns x1L, x1H1, x1H2, x1H3."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2-D (gray-level) array")
    # along n
    v1L = _analysis(x, G, axis=1)
    v1H = _analysis(x, H, axis=1)
    # along m
    x1L = _analysis(v1L, G, axis=0)
    x1H1 = _analysis(v1L, H, axis=0)
    x1H2 = _analysis(v1H, G, axis=0)
    x1H3 = _analysis(v1H, H, axis=0)
    return x1L, x1H1, x1H2, x1H3


def iwavedbc6(x1L, x1H1, x1H2, x1H3, shape=None):
    """Inverse of wavedbc6.
    shape: size (M, N) of the original image.  An even length N and the odd
    length N+1 both give N/2+3 outputs, so the size cannot be known from the
    subbands alone.  If shape is omitted, M and N are assumed to be even;
    for an odd M or N, please give shape = x.shape."""
    x1L, x1H1, x1H2, x1H3 = (np.asarray(s, dtype=np.float64)
                             for s in (x1L, x1H1, x1H2, x1H3))
    if shape is None:
        shape = (2 * x1L.shape[0] - K, 2 * x1L.shape[1] - K)
    M, N = shape
    # along m
    v1L = _synthesis(x1L, x1H1, M, axis=0)
    v1H = _synthesis(x1H2, x1H3, M, axis=0)
    # along n
    return _synthesis(v1L, v1H, N, axis=1)


def imread_double(filename):
    """x = double(imread(filename)); a color image is converted to gray level."""
    from PIL import Image
    return np.asarray(Image.open(filename).convert("L"), dtype=np.float64)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    filename = sys.argv[1] if len(sys.argv) > 1 else "camera.png"
    x = imread_double(filename)

    t0 = time.perf_counter()
    x1L, x1H1, x1H2, x1H3 = wavedbc6(x)
    t1 = time.perf_counter()
    xr = iwavedbc6(x1L, x1H1, x1H2, x1H3, x.shape)
    t2 = time.perf_counter()

    E = np.sum(x ** 2)
    print("input size:", x.shape, " subband size:", x1L.shape)
    print("max |x - xr| = %.3e" % np.max(np.abs(x - xr)))
    print("energy ratio of x1L, x1H1, x1H2, x1H3 (%):",
          ["%.4f" % (100 * np.sum(s ** 2) / E) for s in (x1L, x1H1, x1H2, x1H3)])
    print("time: forward %.4f s, inverse %.4f s" % (t1 - t0, t2 - t1))

    fig, ax = plt.subplots(2, 3, figsize=(11, 7.6))
    # the lowpass gain is 2 for DC, so x1L is shown in 0~510; |x1H| in 0~60
    items = [(x, "input x[m, n]", 255), (x1L, "x1,L", 510),
             (np.abs(x1H1), "|x1,H1|", 60),
             (xr, "reconstructed x[m, n]", 255),
             (np.abs(x1H2), "|x1,H2|", 60), (np.abs(x1H3), "|x1,H3|", 60)]
    for a, (im, title, vmax) in zip(ax.flat, items):
        a.imshow(im, cmap="gray", vmin=0, vmax=vmax)
        a.set_title(title)
        a.axis("off")
    fig.tight_layout()
    fig.savefig("DWT_result.png", dpi=150)
