"""Training step, standard sampler and added noise.  Steps run from t = 1 to T = 1000, as in the text."""
import numpy as np
import torch
import torch.nn.functional as F

T = 1000
beta = torch.cat([torch.zeros(1), torch.linspace(1e-4, 2e-2, T)])       # beta[t], beta[0] unused
abar = torch.cumprod(1 - beta, dim=0)                                   # abar[0] = 1

def predict_noise(net, x, background, mask, t):
    """The 3D U-Net sees the noisy volume, the CT without the nodule, and the mask."""
    return net(torch.cat([x, background, mask], dim=1), t - 1)          # the network counts from 0

# ---------- training ----------
def random_flips(raw, mask):
    """Augmentation of x1 and x4: flip each axis with probability 1/2."""
    dims = [d for d in (-3, -2, -1) if torch.rand(()) < 0.5]
    return (raw.flip(dims), mask.flip(dims)) if dims else (raw, mask)

def training_loss(net, raw, mask, scale=1.0):
    """scale = 4 for model x4, otherwise 1.  Only voxels inside the mask are noised and scored."""
    raw = raw * scale
    background = raw * (1 - mask)
    t = torch.randint(1, T + 1, (len(raw),), device=raw.device)
    a = abar.to(raw.device)[t].view(-1, 1, 1, 1, 1)
    eps = torch.randn_like(raw)
    x = background + (a.sqrt() * raw + (1 - a).sqrt() * eps) * mask
    error = eps - predict_noise(net, x, background, mask, t)
    return (error ** 2 * mask).sum() / mask.sum()

# ---------- sampling ----------
def reverse_step(net, x, background, mask, t, extra=None):
    """Standard sampler; extra(t, shape) returns the additional noise xi_t of Section 5.5."""
    steps = torch.full((len(x),), t, device=x.device)
    eps = predict_noise(net, x, background, mask, steps)
    mean = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / (1 - beta[t]).sqrt()
    variance = beta[t] * (1 - abar[t - 1]) / (1 - abar[t])              # beta tilde; 0 at t = 1
    if t > 1:
        mean = mean + variance.sqrt() * torch.randn_like(x)
    if extra is not None and t <= 25:
        mean = mean + extra(t, x.shape)
    return background + mean * mask

@torch.no_grad()
def reconstruct(net, raw, mask, s, scale=1.0):
    """Noise a real nodule to level s and denoise it from s to 0."""
    raw = raw * scale
    background = raw * (1 - mask)
    x = background + (abar[s].sqrt() * raw + (1 - abar[s]).sqrt() * torch.randn_like(raw)) * mask
    for t in range(s, 0, -1):
        x = reverse_step(net, x, background, mask, t)
    return x / scale

# ---------- noise with the right spectrum ----------
def noise_filter(rho):
    """7x7x7 filter with unit energy whose output has the autocorrelation rho[lag], |lag| <= 3."""
    grid = np.zeros((32, 32, 32))
    for lag, r in rho.items():
        grid[lag] = r                                                   # negative lags wrap around
    S = np.clip(np.fft.fftn(grid).real, 0, None)                        # Wiener-Khinchin: rho -> spectrum
    k = np.fft.fftshift(np.fft.ifftn(np.sqrt(S)).real)[13:20, 13:20, 13:20]
    return k / np.sqrt((k ** 2).sum())

def make_extra(filters, u, white=False):
    """filters[t], u[t]: filter and error variance of the network at step t, from the calibration fold."""
    def extra(t, shape):
        z = torch.randn(shape)
        if not white:                                                   # white = control sampler
            z = F.conv3d(z, torch.as_tensor(filters[t], dtype=z.dtype)[None, None], padding=3)
        c1 = abar[t - 1].sqrt() * beta[t] / (1 - abar[t])
        return c1 * u[t] ** 0.5 * z
    return extra
