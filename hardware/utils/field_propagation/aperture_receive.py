"""
aperture_receive.py  --  #46 Detection: receive side of the horn model.

Inverse of horn_near_field.py: from a field given on an arbitrary plane
(position + orientation) the field on the antenna aperture is reconstructed,
and the open-circuit voltage at the antenna terminals is derived with the
Lorentz reciprocity theorem.

All propagation is delegated to horn_near_field (no duplicated propagators):
    propagate_parallel   FFT angular spectrum, also d < 0 (back-propagation)
    propagate_to_points  plane-wave summation / Stratton-Chu to any points
    aperture_to_fw2d_line  transmit field on the fw2d source line

Conventions (same as horn_near_field)
    * time dependence exp(+j w t), peak phasors
    * fields (3, Ny, Nx), meshgrid 'xy' indexing, pose.R maps antenna -> global
    * the antenna aperture is the plane z' = 0 of `rx_pose`, +z' = boresight
    * an INCIDENT plane is an ApertureField whose +z' points TOWARDS the
      antenna (the direction of travel of the received wave); use
      reverse_direction() for a CST export of the reflected field on z = z0.

Reciprocity (transmit state t with terminal current I_t, receive state i)
    V_oc = -(1/I_t) * Int_S (E_i x H_t - E_t x H_i) . n dS
    S : any surface separating the antenna from the scatterers, n pointing
        away from the antenna.  On the aperture n = +z', on an incident
        plane n = -z'_inc.  Waves travelling in the SAME direction drop out
        of the integral, so a TOTAL-field export (outgoing + reflected) gives
        the correct V_oc if both E and H are used.
    paraxial form (H = +-z x E / eta):  V_oc = -(2/(eta I_t)) Int E_t . E_i dS
    matched-load power  P_L = |V_oc|^2 / (8 R_A)

Main functions
    reverse_direction(ap)                  global z=const export -> incident plane
    incident_on_aperture(inc, inc_pose, rx, rx_pose)  E_i, H_i on the aperture
    terminal_current(tx, P_in, rad_eff, R_A)
    open_circuit_voltage(E_i, tx, H_i)     reciprocity on the aperture
    open_circuit_voltage_on_plane(inc, inc_pose, tx, tx_pose)  on the incident
                                           plane itself (no inverse problem)
    reciprocity_integral_spectral(...)     exact 1-D / 2-D TE plane integral
    fw2d_open_circuit_voltage(...)         V_oc from the fw2d field at XANT
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

try:                                                # inside the SynRef package
    from .horn_near_field import (C0, ETA0, _kz, ApertureField, AntennaPose,
                                  propagate_parallel, propagate_to_points,
                                  ideal_aperture_field, fw2d_pose,
                                  aperture_to_fw2d_line, load_aperture)
except ImportError:
    try:
        from hardware.utils.field_propagation.horn_near_field import (
            C0, ETA0, _kz, ApertureField, AntennaPose, propagate_parallel,
            propagate_to_points, ideal_aperture_field, fw2d_pose,
            aperture_to_fw2d_line, load_aperture)
    except ImportError:                             # flat layout / scripts
        from horn_near_field import (C0, ETA0, _kz, ApertureField, AntennaPose,
                                     propagate_parallel, propagate_to_points,
                                     ideal_aperture_field, fw2d_pose,
                                     aperture_to_fw2d_line, load_aperture)

__all__ = ["reverse_direction", "with_frame", "incident_on_aperture",
           "terminal_current", "open_circuit_voltage",
           "open_circuit_voltage_on_plane", "reciprocity_integral_spectral",
           "fw2d_open_circuit_voltage", "phase_conjugate"]


# =============================================================================
# 1) Incident-plane bookkeeping
# =============================================================================
def reverse_direction(ap: ApertureField):
    """Global z = const export (normal +z) -> incident plane with +z' = -z.

    CST exports the field on z = z0 in the antenna/global frame. The reflected
    wave travels towards the antenna, i.e. along -z.  The returned plane uses
    the rotation R = diag(1, -1, -1) (x' = x, y' = -y, z' = -z), so that
    propagate_to_points / propagate_parallel move it TOWARDS the antenna.

    Returns (ap_rev, pose_rev); pose_rev.t = ap.center.
    """
    R = np.diag([1.0, -1.0, -1.0])
    s = np.array([1.0, -1.0, -1.0])[:, None, None]       # R^T on the vector components
    E = s * ap.E[:, ::-1, :]
    H = None if ap.H is None else s * ap.H[:, ::-1, :]
    ap_rev = ApertureField(x=ap.x.copy(), y=-ap.y[::-1].copy(), E=E, H=H,
                           freq=ap.freq, center=np.asarray(ap.center, float).copy())
    return ap_rev, AntennaPose(R=R, t=np.asarray(ap.center, float).copy())


def with_frame(E_g: np.ndarray, pose: AntennaPose, shape) -> np.ndarray:
    """Global (3, N) vectors -> antenna-frame components, reshaped to (3, *shape)."""
    return (pose.R.T @ E_g).reshape((3,) + tuple(shape))


def phase_conjugate(ap: ApertureField) -> ApertureField:
    """Time-reversed copy of a field on the SAME plane, re-expressed so that it
    travels along +z' of a plane facing the other way (use with reverse_direction
    style poses): E -> E*, H -> -H*.  Used by the tests (perfectly matched return
    beam) and handy as an upper-bound check for measured data."""
    return ApertureField(x=ap.x, y=ap.y, E=np.conj(ap.E),
                         H=None if ap.H is None else -np.conj(ap.H),
                         freq=ap.freq, center=ap.center)


def _as_parallel_grid(pts_inc: np.ndarray, shape, tol=1e-9):
    """If the target grid, seen from the incident plane, is a parallel,
    axis-aligned regular grid, return (x_out, y_out, d); else None."""
    P = pts_inc.reshape(tuple(shape) + (3,))
    z = P[..., 2]
    if np.ptp(z) > tol or z.mean() <= 0:
        return None
    if np.ptp(P[..., 0], axis=0).max() > tol or np.ptp(P[..., 1], axis=1).max() > tol:
        return None
    return P[0, :, 0], P[:, 0, 1], float(z.mean())


def incident_on_aperture(inc: ApertureField, inc_pose: Optional[AntennaPose],
                         rx: ApertureField, rx_pose: Optional[AntennaPose] = None,
                         method: str = "auto", **kw):
    """Field of the incident plane `inc` on the aperture grid of `rx`.

    inc, inc_pose : incident plane, +z' pointing towards the antenna
                    (see reverse_direction). inc_pose None -> untilted at inc.center
    rx, rx_pose   : receiving antenna; only the aperture GRID of rx is used here
    method        : "auto"         FFT (propagate_parallel, d < 0 not needed:
                                   the incident field travels FORWARD in its own
                                   frame) if the aperture is a parallel,
                                   axis-aligned grid of the incident plane,
                                   otherwise "spectrum"
                    "parallel"     force the FFT path
                    "spectrum"     plane-wave summation (any orientation)
                    "stratton_chu" Love equivalence (needs inc.H)
    kw            : passed to the propagator (pad, wave, s_max, src_step, ...).
                    With inc.H available, wave="forward" (default "auto") keeps
                    only the part travelling towards the antenna, i.e. the
                    outgoing transmit beam in a total-field export is rejected.

    Returns E_i, H_i  (3, Ny, Nx) in the rx ANTENNA frame, and an info dict.
    """
    inc_pose = inc_pose or AntennaPose(t=np.asarray(inc.center, float))
    rx_pose = rx_pose or AntennaPose(t=np.asarray(rx.center, float))
    shape = rx.E.shape[1:]
    pts_g = rx_pose.grid_points(rx)
    if method in ("auto", "parallel"):
        grid = _as_parallel_grid(inc_pose.to_antenna(pts_g), shape)
        if grid is None and method == "parallel":
            raise ValueError("aperture is not a parallel, axis-aligned grid of the incident plane")
        if grid is not None:
            x_out, y_out, d = grid
            kw.pop("method", None)
            E, H = propagate_parallel(inc, d, x_out=x_out, y_out=y_out, **kw)
            Rm = rx_pose.R.T @ inc_pose.R                  # inc frame -> rx frame
            E_i = np.einsum("ij,j...->i...", Rm, E)
            H_i = np.einsum("ij,j...->i...", Rm, H)
            return E_i, H_i, {"method": "propagate_parallel", "distance": d}
        method = "spectrum"
    E, H, info = propagate_to_points(inc, pts_g, inc_pose, method=method, **kw)
    if not np.isfinite(E).all():
        raise ValueError("part of the aperture lies behind the incident plane")
    info["method"] = "propagate_to_points/" + method
    return with_frame(E, rx_pose, shape), with_frame(H, rx_pose, shape), info


# =============================================================================
# 2) Reciprocity
# =============================================================================
def _cross_z(A, B):
    return A[0] * B[1] - A[1] * B[0]


def _transmit_power(tx: ApertureField) -> float:
    if tx.H is not None:
        return tx.power_z()
    return float(np.sum(np.abs(tx.E[0]) ** 2 + np.abs(tx.E[1]) ** 2)
                 * abs(tx.dx * tx.dy) / (2 * ETA0))


def terminal_current(tx: ApertureField, P_in: Optional[float] = None,
                     rad_eff: float = 1.0, R_A: float = 50.0) -> float:
    """Peak terminal current I_t belonging to the transmit field `tx`.

    P_in given (CST accepted port power of the export, e.g. 0.5 W):
        I_t = sqrt(2 P_in / R_A)
    otherwise the radiated power is taken from the aperture flux P_ap
    (power_z with H, else Int |E_t|^2 / (2 eta)) and P_in = P_ap / rad_eff.
    rad_eff absorbs wall losses / the part of the power not crossing the plane.
    """
    if P_in is None:
        P_in = _transmit_power(tx) / rad_eff
    return float(np.sqrt(2.0 * P_in / R_A))


def open_circuit_voltage(E_inc: np.ndarray, tx: ApertureField,
                         H_inc: Optional[np.ndarray] = None, R_A: float = 50.0,
                         rad_eff: float = 1.0, P_in: Optional[float] = None,
                         method: str = "auto"):
    """V_oc from the incident field on the aperture plane z' = 0.

    E_inc, H_inc : (3, Ny, Nx) on the grid of tx, in the antenna frame
                   (output of incident_on_aperture)
    tx           : transmit aperture field of the SAME antenna (CST export or
                   ideal_aperture_field); its normalisation is fixed by P_in
    method       : "lorentz"  full reciprocity integral (needs tx.H and H_inc)
                   "paraxial" -(2/(eta I_t)) Int E_t . E_i
                   "auto"     lorentz if both H available

    Returns V_oc (complex peak phasor [V]) and info:
        I_t, P_L = |V|^2/(8 R_A), P_inc (power crossing the aperture towards
        the antenna), coupling (normalised overlap |<E_t*, E_i>|^2), method
    """
    if E_inc.shape != tx.E.shape:
        raise ValueError("E_inc must be sampled on the tx aperture grid")
    if method == "auto":
        method = "lorentz" if (tx.H is not None and H_inc is not None) else "paraxial"
    dS = abs(tx.dx * tx.dy)
    I_t = terminal_current(tx, P_in, rad_eff, R_A)
    Et, Ei = tx.E[:2], E_inc[:2]
    overlap = np.sum(Et[0] * Ei[0] + Et[1] * Ei[1]) * dS
    if method == "lorentz":
        if tx.H is None or H_inc is None:
            raise ValueError("method='lorentz' needs tx.H and H_inc")
        Rint = np.sum(_cross_z(E_inc, tx.H) - _cross_z(tx.E, H_inc)) * dS
    elif method == "paraxial":
        Rint = 2.0 / ETA0 * overlap
    else:
        raise ValueError("method must be 'auto', 'lorentz' or 'paraxial'")
    V = -Rint / I_t
    nt = np.sum(np.abs(Et) ** 2) * dS
    ni = np.sum(np.abs(Ei) ** 2) * dS
    if H_inc is not None:
        P_inc = -0.5 * float(np.real(np.sum(_cross_z(E_inc, np.conj(H_inc)))) * dS)
    else:
        P_inc = float(ni / (2 * ETA0))
    P_L = abs(V) ** 2 / (8 * R_A)
    return V, {"I_t": I_t, "P_L": P_L, "P_inc": P_inc,
               "efficiency": P_L / P_inc if P_inc > 0 else np.nan,
               "coupling": float(abs(overlap) ** 2 / (nt * ni)) if nt * ni > 0 else 0.0,
               "method": method}


def open_circuit_voltage_on_plane(inc: ApertureField, inc_pose: Optional[AntennaPose],
                                  tx: ApertureField, tx_pose: Optional[AntennaPose] = None,
                                  R_A: float = 50.0, rad_eff: float = 1.0,
                                  P_in: Optional[float] = None, method: str = "auto",
                                  **kw):
    """V_oc evaluated ON the incident plane (3-D analogue of the fw2d C code).

    The transmit field is propagated forward to the incident plane (the stable
    direction), no inverse problem is solved. Normal n = -z'_inc (away from
    the antenna). With inc.H available the Lorentz form is used, which is
    insensitive to the outgoing beam contained in a total-field export.
    kw -> propagate_to_points (method="spectrum"|"stratton_chu", pad, ...).
    """
    inc_pose = inc_pose or AntennaPose(t=np.asarray(inc.center, float))
    tx_pose = tx_pose or AntennaPose(t=np.asarray(tx.center, float))
    shape = inc.E.shape[1:]
    E, H, _ = propagate_to_points(tx, inc_pose.grid_points(inc), tx_pose, **kw)
    if not np.isfinite(E).all():
        raise ValueError("part of the incident plane lies behind the antenna aperture")
    Et, Ht = with_frame(E, inc_pose, shape), with_frame(H, inc_pose, shape)
    if method == "auto":
        method = "lorentz" if inc.H is not None else "paraxial"
    dS = abs(inc.dx * inc.dy)
    if method == "lorentz":
        Rint = -np.sum(_cross_z(inc.E, Ht) - _cross_z(Et, inc.H)) * dS
    elif method == "paraxial":
        Rint = 2.0 / ETA0 * np.sum(Et[0] * inc.E[0] + Et[1] * inc.E[1]) * dS
    else:
        raise ValueError("method must be 'auto', 'lorentz' or 'paraxial'")
    I_t = terminal_current(tx, P_in, rad_eff, R_A)
    V = -Rint / I_t
    return V, {"I_t": I_t, "P_L": abs(V) ** 2 / (8 * R_A), "method": method}


def reciprocity_integral_spectral(E_tx, E_inc, spacing, freq, eta=ETA0):
    """Plane reciprocity integral of a scalar field component (1-D or 2-D):

        R = (2/eta) Int A_t(k_t) A_i(-k_t) (k_n/k) d^n k_t / (2 pi)^n

    A = FT of the field on the plane, k_n = normal wavenumber (horn_near_field._kz),
    propagating part only. Exact for TE fields (E perpendicular to the plane
    normal AND to k_t), i.e. exact for the fw2d O-mode field Ez on X = XANT;
    the paraxial limit k_n/k -> 1 gives (2/eta) Int E_t E_i.  Both fields must be
    sampled on the same grid; the grid origin cancels. V_oc = -R / I_t.
    """
    E1 = np.asarray(E_tx, complex)
    E2 = np.asarray(E_inc, complex)
    if E1.shape != E2.shape:
        raise ValueError("both fields must be on the same grid")
    spacing = np.broadcast_to(np.abs(np.atleast_1d(spacing)).astype(float), (E1.ndim,))
    k = 2 * np.pi * freq / C0
    cell = float(np.prod(spacing))
    A1 = np.fft.fftn(E1) * cell
    A2 = np.fft.fftn(E2) * cell
    A2m = A2[np.ix_(*[np.mod(-np.arange(n), n) for n in E2.shape])]   # A_i(-k_t)
    ks = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n, d) for n, d in zip(E1.shape, spacing)],
                     indexing="ij")
    if E1.ndim == 1:
        KN = _kz(k, ks[0], 0.0)
    elif E1.ndim == 2:
        KN = _kz(k, ks[0], ks[1])
    else:
        raise ValueError("1-D or 2-D fields only")
    prop = np.imag(KN) == 0
    dk = float(np.prod([2 * np.pi / (n * d) for n, d in zip(E1.shape, spacing)]))
    return (2.0 / eta) * np.sum(np.where(prop, A1 * A2m * np.real(KN) / k, 0)) \
        * dk / (2 * np.pi) ** E1.ndim


# =============================================================================
# 3) fw2d bridge
# =============================================================================
LAMBDA_FRAC = 0.25          # Y sampling of the 3-D plane used for L_eff ("matched")


# =============================================================================
# =============================================================================
def _out_of_plane_profile(tx, pose, s, Z, **kw):
    """Global-Z profile Ez(Z) of the transmit beam at boresight distance s."""
    pts_a = np.column_stack([-Z, np.zeros_like(Z), np.full_like(Z, s)])   # x' = -Z (fw2d_pose)
    E, _, _ = propagate_to_points(tx, pose.to_global(pts_a), pose, **kw)
    return E[2]


def fw2d_open_circuit_voltage(Ez_rec, y_line, x_line: float, tx: ApertureField,
                              ant_x: float, ant_y: float, angle_deg: float = 0.0,
                              aperture_offset: float = 0.0, R_A: float = 50.0,
                              P_in: Optional[float] = None, rad_eff: float = 1.0,
                              out_of_plane="matched", mirror_distance: Optional[float] = None,
                              Ez_src=None, nz: int = 257, **kw):
    """V_oc of the 3-D horn from the received fw2d field on the line X = x_line.

    No propagation of the received field is needed: the reciprocity integral is
    evaluated on the fw2d line itself (as in maxwell_2d_omode_antenna.c).

    Ez_rec    : received (scattered) Ez on the line, complex peak phasors with
                exp(+j w t), e.g. ampl_ant * exp(1j * fase_ant)
    y_line    : uniform Y grid of the line [m]
    tx        : transmit aperture (CST export with H, or ideal_aperture_field
                with polarization='x', taper_axis='y' to match fw2d_pose)
    Ez_src    : the source Ez actually injected in fw2d. If given, Ez_rec is
                rescaled to the CST normalisation of tx (P_in) by the complex
                least-squares ratio between the CST line field and Ez_src.
                If None, the fw2d source is assumed to be the CST field itself
                (aperture_to_fw2d_line(field_scale="cst")).
    out_of_plane : a 2-D field is Z-invariant, the 3-D beam is not. The 3-D
                integral is approximated as  R_3D = R_line * L_eff  with
                  "matched" : return beam = time-reversed transmit beam (upper
                              bound). L_eff = 4 P_plane / R_line(E_t, E_t*),
                              P_plane = transmit power through X = x_line;
                              exact for the matched beam by construction
                              (includes the non-separability in Y, Z)
                  "matched_cut": same, separable estimate from the Z cut
                              through the boresight hit, Int|g|^2 dZ / |g(0)|^2
                  "mirror"  : flat-in-Z reflector at `mirror_distance` [m] behind
                              the line along the boresight (image principle)
                              L_eff = Int g(Z) g_img(Z) dZ / (g(0) g_img(0))
                  float     : L_eff [m] given directly
    kw        : passed to aperture_to_fw2d_line / propagate_to_points

    Returns V_oc [V] and info (R_line, L_eff, I_t, P_L, Ez_tx line field).
    """
    y_line = np.asarray(y_line, float)
    dy = np.diff(y_line)
    if not np.allclose(dy, dy[0], rtol=1e-6):
        raise ValueError("y_line must be uniformly spaced")
    _, _, Ez_t, info = aperture_to_fw2d_line(tx, x_line, y_line, ant_x, ant_y, angle_deg,
                                             aperture_offset, field_scale="cst", **kw)
    Ez_i = np.asarray(Ez_rec, complex)
    if Ez_src is not None:
        Ez_src = np.asarray(Ez_src, complex)
        scale = np.vdot(Ez_src, Ez_t) / np.vdot(Ez_src, Ez_src)
        Ez_i = Ez_i * scale
        info["source_scale"] = complex(scale)
    R_line = reciprocity_integral_spectral(Ez_t, Ez_i, dy[0], tx.freq)

    pose = fw2d_pose(ant_x, ant_y, angle_deg, aperture_offset)
    b = pose.boresight
    s_line = (x_line - pose.t[0]) / b[0]
    if isinstance(out_of_plane, (int, float)) and not isinstance(out_of_plane, bool):
        L_eff = complex(out_of_plane)
    else:
        pkw = {k: v for k, v in kw.items() if k != "method"}
        lam = C0 / tx.freq
        Zmax = np.abs(tx.x).max() + 0.6 * s_line + 4 * lam
        Z = np.linspace(-Zmax, Zmax, nz)
        g = _out_of_plane_profile(tx, pose, s_line, Z, **pkw)
        g0 = g[nz // 2]
        if out_of_plane == "matched":
            # L_eff = R_3D / R_line for the time-reversed transmit beam, where
            # R_3D = 4 P_plane (P_plane = transmit power through X = x_line)
            st = max(1, int(np.floor(LAMBDA_FRAC * lam / dy[0])))
            Yg, Zg = np.meshgrid(y_line[::st], Z[::2])
            pts = np.column_stack([np.full(Yg.size, x_line), Yg.ravel(), Zg.ravel()])
            E3, H3, _ = propagate_to_points(tx, pts, pose, **pkw)
            Sx = 0.5 * np.real(E3[1] * np.conj(H3[2]) - E3[2] * np.conj(H3[1]))
            P_plane = float(np.nansum(Sx) * dy[0] * st * (Z[2] - Z[0]))
            R_m = reciprocity_integral_spectral(Ez_t, np.conj(Ez_t), dy[0], tx.freq)
            L_eff = complex(4 * P_plane / R_m.real)
            info["P_plane"] = P_plane
        elif out_of_plane == "matched_cut":
            L_eff = complex(np.trapezoid(np.abs(g) ** 2, Z) / abs(g0) ** 2)
        elif out_of_plane == "mirror":
            if mirror_distance is None:
                raise ValueError("out_of_plane='mirror' needs mirror_distance")
            gi = _out_of_plane_profile(tx, pose, s_line + 2 * mirror_distance, Z, **pkw)
            L_eff = complex(np.trapezoid(g * gi, Z) / (g0 * gi[nz // 2]))
        else:
            raise ValueError("out_of_plane must be 'matched', 'matched_cut', 'mirror' or a float")
        info["Z"], info["g_Z"] = Z, g
    I_t = terminal_current(tx, P_in, rad_eff, R_A)
    V = -L_eff * R_line / I_t
    info.update({"R_line": complex(R_line), "L_eff": L_eff, "I_t": I_t,
                 "P_L": abs(V) ** 2 / (8 * R_A), "Ez_tx": Ez_t, "s_line": float(s_line)})
    return V, info
