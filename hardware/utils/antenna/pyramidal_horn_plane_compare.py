"""
Plane-consistent comparison of the pyramidal-horn far-field, near-field
(angular-spectrum), and CST-exported field, all evaluated on the SAME
fixed observation plane z = z_mon (matching pyramidal_horn_near_field_E's
and CST's calling convention), instead of the original point-by-point
(theta, phi, r) sweep used by pyramidal_horn_E.

New function: pyramidal_horn_E_plane(x, y, z, ...)
    Wraps pyramidal_horn_E by converting each (x, y, z) plane point into
    the equivalent (r, theta, phi), evaluating the closed-form Balanis
    far-field formula there, and reconstructing the y-polarized Cartesian
    field component Ey (Ex is returned as zero, matching the y-polarized
    aperture-model convention used throughout).

CST .dat handling: any CST sample with Fieldvalue == 0 is now treated as
invalid/unmeasured (per the earlier finding that these correspond to
points outside the exported line's valid data range, not physically
zero field) and excluded before normalizing/comparing.
"""
import numpy as np
import pandas as pd
from scipy.special import fresnel
from scipy.interpolate import RegularGridInterpolator


def _C(t):
    S, C = fresnel(t)
    return C


def _S(t):
    S, C = fresnel(t)
    return S


def pyramidal_horn_E(theta, phi, a1, b1, rho1, rho2, freq, E1=1.0, r=1.0):
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    lam = 3e8 / freq
    k = 2.0 * np.pi / lam
    eta = 120.0 * np.pi

    prefactor = (-1j * k / (4.0 * np.pi * r)) * np.exp(-1j * k * r) * E1

    ky = k * np.sin(theta) * np.sin(phi)
    t1 = np.sqrt(1.0 / (np.pi * k * rho1)) * (-k * b1 / 2.0 - ky * rho1)
    t2 = np.sqrt(1.0 / (np.pi * k * rho1)) * (k * b1 / 2.0 - ky * rho1)
    F1 = (_C(t2) - _C(t1)) - 1j * (_S(t2) - _S(t1))
    I1 = np.sqrt(np.pi * rho1 / k) * np.exp(1j * rho1 / (2.0 * k) * ky ** 2) * F1

    kx = k * np.sin(theta) * np.cos(phi)
    kxp = kx + np.pi / a1
    kxpp = kx - np.pi / a1

    t1p = np.sqrt(1.0 / (np.pi * k * rho2)) * (-k * a1 / 2.0 - kxp * rho2)
    t2p = np.sqrt(1.0 / (np.pi * k * rho2)) * (k * a1 / 2.0 - kxp * rho2)
    t1pp = np.sqrt(1.0 / (np.pi * k * rho2)) * (-k * a1 / 2.0 - kxpp * rho2)
    t2pp = np.sqrt(1.0 / (np.pi * k * rho2)) * (k * a1 / 2.0 - kxpp * rho2)

    F2p = (_C(t2p) - _C(t1p)) - 1j * (_S(t2p) - _S(t1p))
    F2pp = (_C(t2pp) - _C(t1pp)) - 1j * (_S(t2pp) - _S(t1pp))
    I2 = 0.5 * np.sqrt(np.pi * rho2 / k) * (
        np.exp(1j * rho2 / (2.0 * k) * kxp ** 2) * F2p +
        np.exp(1j * rho2 / (2.0 * k) * kxpp ** 2) * F2pp)

    obl = 1.0 + np.cos(theta)
    prod = I1 * I2
    E_theta = prefactor * obl * np.sin(phi) * prod
    E_phi = prefactor * obl * np.cos(phi) * prod

    U = r ** 2 / (2.0 * eta) * (np.abs(E_theta) ** 2 + np.abs(E_phi) ** 2)
    return E_theta, E_phi, U


def pyramidal_horn_E_plane(x, y, z, a1, b1, rho1, rho2, freq, E1=1.0):
    """
    Evaluate the Balanis far-field formula at fixed-plane observation
    points (x, y, z), matching pyramidal_horn_near_field_E's calling
    convention.

    Returns
    -------
    Ex, Ey : complex ndarray, shape of x (Ex all zeros; Ey is the
             y-polarized field, matching the aperture model convention)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    x, y, z = np.broadcast_arrays(x, y, z)

    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    r_safe = np.where(r == 0, 1e-12, r)
    theta = np.arccos(np.clip(z / r_safe, -1.0, 1.0))
    phi = np.arctan2(y, x)

    E_theta, E_phi, _ = pyramidal_horn_E(theta, phi, a1, b1, rho1, rho2, freq,
                                          E1=E1, r=r_safe)

    Ey = np.sin(phi) * E_theta + np.cos(phi) * E_phi
    Ex = np.zeros_like(Ey)
    return Ex, Ey


def pyramidal_horn_near_field_E(x, y, z, a1, b1, rho1, rho2, freq,
                                 E1=1.0, Nx=512, Ny=512, pad=4):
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
    interp_re = RegularGridInterpolator((yp, xp), Ea_z.real,
                                         bounds_error=False, fill_value=0.0)
    interp_im = RegularGridInterpolator((yp, xp), Ea_z.imag,
                                         bounds_error=False, fill_value=0.0)
    pts = np.stack([np.asarray(y).ravel(), np.asarray(x).ravel()], axis=-1)
    Ey = (interp_re(pts) + 1j * interp_im(pts)).reshape(np.shape(x))
    Ex = np.zeros_like(Ey)
    return Ex, Ey, xp, yp


def load_cst_dat(filepath, drop_zeros=True):
    """
    Load a CST-exported .dat file with 'X  Fieldvalue' columns
    (comma decimal separator). Zero Fieldvalue entries are treated as
    invalid/unmeasured points (outside the exported line's valid data
    range) and dropped by default.
    """
    with open(filepath, 'r', encoding='latin-1') as f:
        lines = f.readlines()
    data = []
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.replace(',', '.').split()
        if len(parts) == 2:
            data.append((float(parts[0]), float(parts[1])))
    df = pd.DataFrame(data, columns=['x_mm', 'field'])
    if drop_zeros:
        df = df[df['field'] > 0].reset_index(drop=True)
    return df


def compare_plane_cut(x_mm, a1, b1, rho1, rho2, freq, z_mon, E1=1.0,
                       Nx=1024, Ny=1024, pad=40):
    """
    Evaluate far-field (plane), near-field (FFT), on the same H-plane
    cut (y=0, z=z_mon fixed) as a CST export, for direct comparison.
    """
    x_m = np.asarray(x_mm) * 1e-3
    y_m = np.zeros_like(x_m)

    _, Ey_far = pyramidal_horn_E_plane(x_m, y_m, z_mon, a1, b1, rho1, rho2, freq, E1=E1)
    _, Ey_near, _, _ = pyramidal_horn_near_field_E(x_m, y_m, z_mon, a1, b1, rho1, rho2, freq,
                                                    E1=E1, Nx=Nx, Ny=Ny, pad=pad)

    return pd.DataFrame({
        "x_mm": x_mm,
        "farfield_mag": np.abs(Ey_far),
        "nearfield_mag": np.abs(Ey_near),
    })


if __name__ == "__main__":
    a1, b1 = 0.03997, 0.030588
    rho1, rho2 = 0.053994, 0.053188
    freq = 20e9
    z_mon = 106.517e-3

    cst_df = load_cst_dat("hardware/components/2026081113110158_E-field_monitor.dat")
    print(f"Valid (nonzero) CST points: {len(cst_df)}")

    model_df = compare_plane_cut(cst_df['x_mm'].values, a1, b1, rho1, rho2, freq, z_mon)

    merged = cst_df.merge(model_df, on='x_mm')
    merged['CST_norm'] = merged['field'] / merged['field'].max()
    merged['farfield_norm'] = merged['farfield_mag'] / model_df['farfield_mag'].max()
    merged['nearfield_norm'] = merged['nearfield_mag'] / model_df['nearfield_mag'].max()
    merged['diff_far'] = np.abs(merged.CST_norm - merged.farfield_norm)
    merged['diff_near'] = np.abs(merged.CST_norm - merged.nearfield_norm)

    print(merged[['x_mm', 'CST_norm', 'farfield_norm', 'nearfield_norm',
                   'diff_far', 'diff_near']].to_string(index=False))
    print("\nMean |CST-far|:", merged.diff_far.mean())
    print("Mean |CST-near|:", merged.diff_near.mean())

    merged.to_csv("hardware/components/merged_data.csv", index=False)
