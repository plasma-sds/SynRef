"""
Receive-side antenna model: field on an observation plane -> aperture -> V_oc.

Inverse counterpart of ``horn_near_field.pyramidal_horn_near_field_E`` and the
far-field bridge ``pyramidal_farfield_to_fw2d``.

Pipeline
--------
1. Field on an arbitrary plane (given position, distance and orientation
   relative to the horn aperture)            -> incident field on the aperture
   * parallel plane on a regular grid        : angular spectrum (FFT), fast
   * arbitrary position / tilt / any samples : Rayleigh-Sommerfeld (RS-I)
2. Incident aperture field + transmit aperture field of the same horn
   (``Antenna.E_field_on_aperture``)          -> open-circuit voltage via the
   Lorentz reciprocity theorem.

Time convention: e^{+j w t} (Balanis), i.e. a wave travelling along +n is
e^{-j k n}.  Every function here uses this convention consistently.

Two different "inverse" problems -- do not confuse them
-------------------------------------------------------
a) DETECTION (what a receiver needs).  The field at the plane is the wave
   coming BACK from the plasma, travelling TOWARDS the antenna.  Getting it
   onto the aperture is ordinary propagation in the wave's own direction:
       A_ap(k_t) = A_plane(k_t) * exp(-j k_z d)          (stable)
   -> ``propagate_to_aperture(..., wave='incoming')``

b) SOURCE RECONSTRUCTION (literal inverse of the transmit propagator).  The
   field at the plane is the horn's OWN outgoing field; we want the aperture
   distribution that produced it.  This is back-propagation:
       A_ap(k_t) = A_plane(k_t) * exp(+j k_z d)
   Evanescent components would grow as exp(+|k_z| d) -> ill-posed; they are
   dropped or Tikhonov-regularised.
   -> ``propagate_to_aperture(..., wave='outgoing')``

Reciprocity / open-circuit voltage
----------------------------------
For an antenna whose transmit state (terminal current I_t) produces the
aperture field E_t, and an incident field E_inc (travelling towards the
antenna), Lorentz reciprocity over the aperture plane gives (aperture /
paraxial approximation H = n x E / eta):

    V_oc = -(1/I_t) * (2/eta) * \\int\\int E_t . E_inc dS     (NO conjugate)

With P_rad = e_rad * |I_t|^2 R_A / 2 = (1/2eta) \\int |E_t|^2 dS:

    V_oc = -2 sqrt(e_rad R_A / eta) * <E_t, E_inc> / ||E_t||

which is independent of the (arbitrary) excitation E1.  Power into a
conjugate-matched load, P_L = |V_oc|^2 / (8 R_A), then satisfies

    P_L / P_inc = e_rad * |\\int E_t.E_inc|^2 / (\\int|E_t|^2 \\int|E_inc|^2)

i.e. radiation efficiency times the mode-overlap (coupling) efficiency -- the
same overlap integral used for the Gaussian-content analysis.  For a uniform
plane wave it reduces to P_L = A_e * |E0|^2 / (2 eta).

The 2-D fw2d detection in maxwell_2d_omode_antenna.c (I_ant, Q_ant summed
over the XANT line) is exactly this non-conjugate overlap integral between
the emitted (ez_inc) and received (ez) fields, evaluated at the detection
line instead of at the aperture.  Because the reciprocity integral is
independent of the surface, both give the same result (see
``reciprocity_integral_spectral`` and the tests).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import hankel2

C0 = 299_792_458.0
ETA0 = 376.730313668


# --------------------------------------------------------------------------
# Helpers: grids, k_z
# --------------------------------------------------------------------------
def centered_grid(n: int, d: float) -> np.ndarray:
    """Grid with the origin at index n//2 (FFT-friendly, same as the forward code)."""
    return (np.arange(n) - n // 2) * d


def _kt_grid(shape, spacing):
    """Transverse wavenumbers in *unshifted* FFT order, one array per axis."""
    ks = [2 * np.pi * np.fft.fftfreq(n, d) for n, d in zip(shape, spacing)]
    return np.meshgrid(*ks, indexing="ij")


def _kz_parts(k, KT2):
    """Real (propagating) and evanescent-decay parts of k_z."""
    kz_r = np.sqrt(np.maximum(k**2 - KT2, 0.0))
    kz_e = np.sqrt(np.maximum(KT2 - k**2, 0.0))
    return kz_r, kz_e


# --------------------------------------------------------------------------
# 1a) Parallel plane -> aperture plane (angular spectrum)
# --------------------------------------------------------------------------
def propagate_to_aperture(E_plane, spacing, freq, distance, wave="incoming",
                          evanescent="drop", tikhonov_alpha=1e-3):
    """
    Map a field sampled on a plane parallel to the aperture onto the aperture.

    Parameters
    ----------
    E_plane  : complex ndarray, 1-D (line, fw2d) or 2-D (plane), indexed
               [x] or [x, y] with indexing='ij', origin at index n//2 = horn axis.
               For vector fields call once per Cartesian component.
    spacing  : float or tuple, grid spacing(s) [m]
    freq     : float [Hz]
    distance : float [m], aperture -> plane distance along boresight (> 0)
    wave     : 'incoming' -> detection, stable propagation towards antenna
               'outgoing' -> reconstruct the source aperture field
                             (back-propagation, ill-posed)
    evanescent : 'drop' | 'tikhonov' | 'keep' (only used for 'outgoing')

    Returns
    -------
    E_ap : complex ndarray, same shape, field on the aperture plane
    """
    E_plane = np.asarray(E_plane, dtype=complex)
    spacing = np.broadcast_to(np.atleast_1d(spacing), (E_plane.ndim,))
    k = 2 * np.pi * freq / C0

    KT = _kt_grid(E_plane.shape, spacing)
    KT2 = sum(K**2 for K in KT)
    kz_r, kz_e = _kz_parts(k, KT2)
    prop = kz_e == 0

    if wave == "incoming":
        # wave travelling towards the antenna: same kernel as forward propagation
        H = np.exp(-1j * kz_r * distance) * np.exp(-kz_e * distance)
    elif wave == "outgoing":
        # inverse of the transmit propagator exp(-j kz d)
        H = np.where(prop, np.exp(+1j * kz_r * distance), 0.0).astype(complex)
        if evanescent == "keep":
            H[~prop] = np.exp(+kz_e[~prop] * distance)          # unstable!
        elif evanescent == "tikhonov":
            G = np.exp(-kz_e[~prop] * distance)                  # forward gain
            H[~prop] = G / (G**2 + tikhonov_alpha)
        elif evanescent != "drop":
            raise ValueError("evanescent must be 'drop', 'tikhonov' or 'keep'")
    else:
        raise ValueError("wave must be 'incoming' or 'outgoing'")

    A = np.fft.fftn(np.fft.ifftshift(E_plane))
    return np.fft.fftshift(np.fft.ifftn(A * H))


def resample_plane(E_obs, coords_obs, offset, coords_out):
    """
    Put samples from a laterally shifted observation plane onto a grid centred
    on the horn axis (zero outside the observed window).

    E_obs      : complex ndarray, [x] or [x, y]
    coords_obs : tuple of 1-D arrays, local coordinates of the observation grid
    offset     : tuple, position of the observation-grid origin in the
                 aperture frame (transverse components only) [m]
    coords_out : tuple of 1-D arrays, target grid (horn-axis centred)
    """
    E_obs = np.asarray(E_obs, dtype=complex)
    axes = [np.asarray(c) + o for c, o in zip(coords_obs, offset)]
    mesh = np.meshgrid(*coords_out, indexing="ij")
    pts = np.stack([m.ravel() for m in mesh], axis=-1)
    re = RegularGridInterpolator(axes, E_obs.real, bounds_error=False, fill_value=0.0)
    im = RegularGridInterpolator(axes, E_obs.imag, bounds_error=False, fill_value=0.0)
    return (re(pts) + 1j * im(pts)).reshape(mesh[0].shape)


# --------------------------------------------------------------------------
# 1b) Arbitrary plane position / orientation (Rayleigh-Sommerfeld I)
# --------------------------------------------------------------------------
def rayleigh_sommerfeld_to_points(E_src, r_src, dA, n_src, r_obs, freq,
                                  chunk=4096):
    """
    Propagate an INCOMING field from arbitrary source samples (e.g. a tilted,
    shifted observation plane) to arbitrary points (e.g. the aperture).

    RS-I with e^{+jwt}:
      3-D: E(r) = (1/2pi)  \\int E(r') cos(chi) (jk + 1/R) e^{-jkR}/R dS'
      2-D: E(r) = -(jk/2)  \\int E(r') cos(chi) H1^(2)(kR) dl'          (lines)
    cos(chi) = (r - r').n_src / R,  n_src = unit normal of the source plane
    pointing TOWARDS the antenna (the wave's travel direction).

    Valid when the sources of E (the plasma) are on the other side of the
    plane than the antenna.  Exact for each Cartesian field component.

    E_src : complex (M,) or (M, C)  field samples (C Cartesian components)
    r_src : (M, D) sample positions, D = 2 (fw2d line) or 3
    dA    : float or (M,) area (3-D) / length (2-D) element per sample
    n_src : (D,) unit normal of the source plane
    r_obs : (P, D) observation points
    """
    E_src = np.asarray(E_src, dtype=complex)
    vec = E_src.ndim == 2
    if not vec:
        E_src = E_src[:, None]
    r_src = np.asarray(r_src, float)
    r_obs = np.asarray(r_obs, float)
    n_src = np.asarray(n_src, float) / np.linalg.norm(n_src)
    D = r_src.shape[1]
    k = 2 * np.pi * freq / C0
    w = (np.broadcast_to(dA, (len(r_src),)))[:, None] * E_src     # (M, C)

    out = np.zeros((len(r_obs), E_src.shape[1]), complex)
    for s in range(0, len(r_obs), chunk):
        dr = r_obs[s:s + chunk, None, :] - r_src[None, :, :]       # (P, M, D)
        R = np.linalg.norm(dr, axis=-1)
        cos_chi = (dr @ n_src) / R
        if D == 3:
            K = cos_chi * (1j * k + 1.0 / R) * np.exp(-1j * k * R) / R / (2 * np.pi)
        elif D == 2:
            K = -0.5j * k * cos_chi * hankel2(1, k * R)
        else:
            raise ValueError("positions must be 2-D or 3-D")
        out[s:s + chunk] = K @ w
    return out if vec else out[:, 0]


def aperture_points(ant_pos, boresight, e_plane_up, a1, b1, n_a, n_b,
                    two_d_plane="H"):
    """
    Aperture sample points in the lab frame, using the Antenna class geometry
    (ant_pos = aperture centre, boresight, e_plane_up = E-vector direction).

    3-D: returns X_loc, Y_loc (n_a, n_b) local coords [m], points (n_a*n_b, 3)
         x_loc along H-plane (a1, cosine taper), y_loc along E-plane (b1).
    For a 2-D (fw2d) problem pass 2-D vectors; the aperture is then a line of
    n_a points across the in-plane width (a1 for an 'H' cut, b1 for 'E').

    NOTE: in fw2d O-mode the field is Ez (out of the simulation plane), so the
    horn E-vector is out-of-plane and the simulation plane is the horn's
    H-plane -> two_d_plane='H' is the physically consistent default.
    """
    ant_pos = np.asarray(ant_pos, float)
    nb = np.asarray(boresight, float); nb /= np.linalg.norm(nb)
    if ant_pos.size == 2:
        t = np.array([-nb[1], nb[0]])                     # in-plane transverse
        width = a1 if two_d_plane == "H" else b1
        s = np.linspace(-width / 2, width / 2, n_a)
        return s, ant_pos[None, :] + s[:, None] * t[None, :]
    ue = np.asarray(e_plane_up, float)
    ue = ue - (ue @ nb) * nb; ue /= np.linalg.norm(ue)
    uh = np.cross(ue, nb)
    x = np.linspace(-a1 / 2, a1 / 2, n_a)
    y = np.linspace(-b1 / 2, b1 / 2, n_b)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = ant_pos + X[..., None] * uh + Y[..., None] * ue
    return X, Y, pts.reshape(-1, 3)


# --------------------------------------------------------------------------
# 2) Aperture field -> open-circuit voltage (reciprocity)
# --------------------------------------------------------------------------
def open_circuit_voltage(E_inc_ap, E_tx_ap, dA, R_A=50.0, rad_eff=1.0,
                         pol=None, out_of_plane_factor=None, eta=ETA0):
    """
    Open-circuit voltage at the antenna terminals (peak phasor, V).

    E_inc_ap : complex array of aperture samples (any shape, same sample order
               as E_tx_ap), or (N, C) Cartesian vectors together with 'pol'
    E_tx_ap  : complex (N,) transmit aperture field of the SAME antenna on the
               same samples (any excitation E1 -- it cancels)
    dA       : area element(s) [m^2] (or line element [m] in 2-D mode)
    R_A      : antenna (radiation + loss) resistance seen at the terminals [ohm]
    rad_eff  : radiation efficiency e_rad
    pol      : (C,) unit polarisation vector of E_tx if E_inc_ap is vectorial;
               V_oc uses E_tx . E_inc = E_tx * (pol . E_inc)
    out_of_plane_factor : only for 2-D (line) problems. If the simulation is
               invariant along the out-of-plane axis u and the incident field
               has the antenna's own out-of-plane profile g(u), the 3-D
               integrals separate and V_oc picks up
                   \\int g^2 du / sqrt(\\int |g|^2 du)   [sqrt(m)]
               (sqrt(b1) for a uniform E-plane amplitude without phase error).

    Returns
    -------
    V_oc : complex, open-circuit voltage [V]
    info : dict with overlap integral, coupling efficiency, P_L (matched), I_t
    """
    E_tx = np.asarray(E_tx_ap, complex).ravel()
    E_inc = np.asarray(E_inc_ap, complex)
    if pol is not None:                      # vector samples (N, C)
        E_inc = E_inc.reshape(-1, len(pol)) @ np.asarray(pol, float)
    E_inc = E_inc.ravel()
    dA = np.broadcast_to(dA, E_tx.shape)

    overlap = np.sum(E_tx * E_inc * dA)                 # non-conjugate!
    norm_t = np.sqrt(np.sum(np.abs(E_tx)**2 * dA))
    norm_i = np.sqrt(np.sum(np.abs(E_inc)**2 * dA))
    scale = 1.0 if out_of_plane_factor is None else out_of_plane_factor

    V_oc = -2.0 * np.sqrt(rad_eff * R_A / eta) * overlap / norm_t * scale

    P_rad = scale**2 * norm_t**2 / (2 * eta)            # with E_tx as given
    I_t = np.sqrt(2 * P_rad / (rad_eff * R_A))
    coupling = np.abs(overlap)**2 / (norm_t**2 * norm_i**2) if norm_i > 0 else 0.0
    info = dict(overlap=overlap, coupling_eff=coupling,
                P_L_matched=np.abs(V_oc)**2 / (8 * R_A),
                P_inc_through_aperture=scale**2 * norm_i**2 / (2 * eta),
                I_t_for_given_E_tx=I_t)
    return V_oc, info


def reciprocity_integral_spectral(E_tx_plane, E_inc_plane, spacing, freq,
                                  eta=ETA0):
    """
    Exact (non-paraxial) plane reciprocity integral for a scalar component:
        (2/eta) \\int A_tx(k_t) A_inc(-k_t) (k_z/k) d^nk_t/(2pi)^n
    (propagating part only).  Independent of the plane position, so it can be
    evaluated directly at the detection plane (what fw2d does at XANT) or at
    the aperture -- used here as a validation of the inverse propagation.
    Divide by -I_t to obtain V_oc.
    """
    E1 = np.asarray(E_tx_plane, complex)
    E2 = np.asarray(E_inc_plane, complex)
    spacing = np.broadcast_to(np.atleast_1d(spacing), (E1.ndim,))
    k = 2 * np.pi * freq / C0
    cell = np.prod(spacing)
    A1 = np.fft.fftn(np.fft.ifftshift(E1)) * cell
    A2 = np.fft.fftn(np.fft.ifftshift(E2)) * cell
    A2m = A2[tuple(np.mod(-np.arange(n), n) for n in E2.shape)] if E2.ndim == 1 \
        else A2[np.ix_(*[np.mod(-np.arange(n), n) for n in E2.shape])]
    KT = _kt_grid(E1.shape, spacing)
    kz_r, kz_e = _kz_parts(k, sum(K**2 for K in KT))
    dk = np.prod([2 * np.pi / (n * d) for n, d in zip(E1.shape, spacing)])
    integrand = np.where(kz_e == 0, A1 * A2m * kz_r / k, 0.0)
    return (2.0 / eta) * np.sum(integrand) * dk / (2 * np.pi)**E1.ndim


# --------------------------------------------------------------------------
# Convenience: horn transmit aperture field on an FFT grid
# --------------------------------------------------------------------------
def horn_tx_aperture_field(coords, a1, b1, rho1, rho2, freq, E1=1.0,
                           exact_phase=True, two_d_plane="H"):
    """
    TE10 pyramidal-horn aperture field (Balanis 13-46) on a horn-centred grid.
    coords : (x,) for a 2-D line problem or (x, y) for a plane, 'ij' indexing.
    exact_phase=True uses the spherical phase k(sqrt(rho^2+x^2)-rho) as in
    Antenna.E_field_on_aperture; False uses the quadratic x^2/(2 rho).
    """
    k = 2 * np.pi * freq / C0
    ph = (lambda s, r: k * (np.sqrt(r**2 + s**2) - r)) if exact_phase \
        else (lambda s, r: k * s**2 / (2 * r))
    if len(coords) == 1:
        s = np.asarray(coords[0])
        if two_d_plane == "H":
            inside = np.abs(s) <= a1 / 2
            E = np.cos(np.pi * s / a1) * np.exp(-1j * ph(s, rho2))
        else:
            inside = np.abs(s) <= b1 / 2
            E = np.exp(-1j * ph(s, rho1)).astype(complex)
        return np.where(inside, E1 * E, 0.0)
    X, Y = np.meshgrid(*coords, indexing="ij")
    inside = (np.abs(X) <= a1 / 2) & (np.abs(Y) <= b1 / 2)
    E = E1 * np.cos(np.pi * X / a1) * np.exp(-1j * (ph(X, rho2) + ph(Y, rho1)))
    return np.where(inside, E, 0.0)
