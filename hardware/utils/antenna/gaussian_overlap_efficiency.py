"""
Gaussian-mode overlap efficiency (coupling efficiency) calculation for
quasi-optical antenna/launcher characterization.

Computes eta = |<E, E_Gauss>|^2 / (<E,E> * <E_Gauss,E_Gauss>)
where <a,b> = integral a * conj(b) dx dy

eta = 1   -> field is a pure fundamental Gaussian mode
eta < 1   -> (1-eta) fraction of power resides in higher-order/non-Gaussian content

The best-fit Gaussian (w0, R, center) is found by numerically maximizing eta.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import fresnel


def pyramidal_horn_near_field_E(x, y, z, a1, b1, rho1, rho2, freq,
                                 E1=1.0, Nx=256, Ny=256, pad=8):
    """Angular-spectrum propagation of a cosine-tapered pyramidal-horn
    aperture field (Balanis quadratic phase-error model) to plane z."""
    lam = 3e8 / freq
    k = 2.0 * np.pi / lam
    Lx, Ly = pad * a1, pad * b1
    xp = (np.arange(Nx) - Nx / 2) * (Lx / Nx)
    yp = (np.arange(Ny) - Ny / 2) * (Ly / Ny)
    XP, YP = np.meshgrid(xp, yp, indexing='xy')
    inside = (np.abs(XP) <= a1 / 2.0) & (np.abs(YP) <= b1 / 2.0)
    amp = np.zeros_like(XP)
    amp[inside] = np.cos(np.pi * XP[inside] / a1)
    phase = np.exp(-1j * k * (XP ** 2 / (2.0 * rho2) + YP ** 2 / (2.0 * rho1)))
    Ea = E1 * amp * phase
    Ea[~inside] = 0.0
    dx, dy = Lx / Nx, Ly / Ny
    A = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(Ea))) * dx * dy
    kx = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=dx))
    ky = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=dy))
    KX, KY = np.meshgrid(kx, ky, indexing='xy')
    kz2 = k ** 2 - KX ** 2 - KY ** 2
    kz = np.where(kz2 >= 0, np.sqrt(np.maximum(kz2, 0)),
                  1j * np.sqrt(np.maximum(-kz2, 0)))
    prop = np.exp(1j * kz.real * z) * np.exp(-kz.imag * z)
    A_prop = A * prop
    Ea_z = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(A_prop))) / (dx * dy)
    return Ea_z, xp, yp


def gaussian_beam_field(X, Y, w0, x0, y0, R, freq):
    """
    Ideal fundamental TEM00 Gaussian beam field (field, not intensity).
    w0 : field 1/e radius at THIS plane [m]
    R  : wavefront radius of curvature at THIS plane [m] (np.inf = flat/at waist)
    """
    lam = 3e8 / freq
    k = 2 * np.pi / lam
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    amp = np.exp(-r2 / w0 ** 2)
    curve = 1.0 if not np.isfinite(R) else np.exp(-1j * k * r2 / (2.0 * R))
    return amp * curve


def overlap_efficiency(E, EGauss, dx, dy):
    """Normalized power-coupling overlap integral between two fields
    sampled on the same (x,y) grid with cell area dx*dy."""
    num = np.abs(np.sum(E * np.conj(EGauss)) * dx * dy) ** 2
    den = (np.sum(np.abs(E) ** 2) * dx * dy) * (np.sum(np.abs(EGauss) ** 2) * dx * dy)
    return num / den


def fit_best_gaussian(E, X, Y, dx, dy, freq, w0_guess, R_guess=np.inf,
                       fit_center=False):
    """
    Numerically find the ideal Gaussian (w0, R, [x0, y0]) that MAXIMIZES
    the overlap efficiency with the measured/simulated field E.

    Returns
    -------
    eta_best : float (0-1), maximum achievable overlap (coupling) efficiency
    params   : dict with best-fit w0, R, x0, y0
    """
    if fit_center:
        def neg_eta(p):
            w0, invR, x0, y0 = p
            if w0 <= 1e-9:
                return 1.0
            R = 1.0 / invR if abs(invR) > 1e-9 else np.inf
            EG = gaussian_beam_field(X, Y, w0, x0, y0, R, freq)
            return -overlap_efficiency(E, EG, dx, dy)
        invR0 = 1.0 / R_guess if np.isfinite(R_guess) and R_guess != 0 else 0.0
        x0_init = [w0_guess, invR0, 0.0, 0.0]
    else:
        def neg_eta(p):
            w0, invR = p
            if w0 <= 1e-9:
                return 1.0
            R = 1.0 / invR if abs(invR) > 1e-9 else np.inf
            EG = gaussian_beam_field(X, Y, w0, 0.0, 0.0, R, freq)
            return -overlap_efficiency(E, EG, dx, dy)
        invR0 = 1.0 / R_guess if np.isfinite(R_guess) and R_guess != 0 else 0.0
        x0_init = [w0_guess, invR0]

    res = minimize(neg_eta, x0_init, method='Nelder-Mead',
                    options={'maxiter': 500, 'xatol': 1e-7, 'fatol': 1e-9})
    eta_best = -res.fun
    if fit_center:
        w0_fit, invR_fit, x0_fit, y0_fit = res.x
    else:
        w0_fit, invR_fit = res.x
        x0_fit = y0_fit = 0.0
    R_fit = 1.0 / invR_fit if abs(invR_fit) > 1e-9 else np.inf
    return eta_best, {"w0": w0_fit, "R": R_fit, "x0": x0_fit, "y0": y0_fit}


if __name__ == "__main__":
    import pandas as pd

    a1, b1 = 0.03997, 0.030588
    rho1, rho2 = 0.053994, 0.053188
    freq = 20e9
    lam = 3e8 / freq
    D = max(a1, b1)
    R_far = 2 * D ** 2 / lam
    w0_guess_x = a1 / 2.3

    z_factors = [0.05, 0.15, 0.3, 0.5, 0.74, 1.0, 2.0]
    rows = []
    for zf in z_factors:
        z = zf * R_far if zf > 0 else 1e-6
        pad = max(8, 4 * zf)
        Ea_z, xp, yp = pyramidal_horn_near_field_E(0, 0, z, a1, b1, rho1, rho2, freq,
                                                     E1=1.0, Nx=200, Ny=200, pad=pad)
        X, Y = np.meshgrid(xp, yp, indexing='xy')
        dx, dy = xp[1] - xp[0], yp[1] - yp[0]
        eta, params = fit_best_gaussian(Ea_z, X, Y, dx, dy, freq,
                                          w0_guess_x * (1 + 2 * zf),
                                          R_guess=z if z > 0 else np.inf)
        rows.append({
            "z_mm": z * 1000, "z/R_far": zf, "eta_percent": eta * 100,
            "w0_fit_mm": params["w0"] * 1000,
            "R_fit_mm": params["R"] * 1000 if np.isfinite(params["R"]) else np.inf,
            "non_gaussian_content_percent": (1 - eta) * 100,
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv("gaussian_overlap_vs_distance.csv", index=False)
