"""
Validation of aperture_receive.py (run from the repo root:
    python -m hardware.utils.antenna.test_aperture_receive )

W7X horn preset, 20 GHz, detection plane 106.5 mm in front of the aperture.
"""
import numpy as np
from aperture_receive import (
    C0, ETA0, centered_grid, propagate_to_aperture, rayleigh_sommerfeld_to_points,
    open_circuit_voltage, reciprocity_integral_spectral, horn_tx_aperture_field,
    aperture_points, resample_plane)
from pyramidal_horn_farfield_E_U import compute_directivity

a1, b1, rho1, rho2 = 39.97e-3, 30.588e-3, 53.994e-3, 53.188e-3
f = 20e9
lam = C0 / f
k = 2 * np.pi / lam
d = 106.5e-3
R_A, e_rad = 50.0, 0.99


def forward_outgoing(E, spacing, z):
    """Transmit propagator with the e^{+jwt}-consistent kernel exp(-j kz z)."""
    return propagate_to_aperture(E, spacing, f, z, wave="incoming")  # same kernel


def plane_wave_beam_2d(points, theta_inc, w0, center):
    """Exact 2-D Helmholtz solution: Gaussian beam travelling towards -x
    rotated by theta_inc, waist w0 at 'center'. Evaluated by plane-wave sum."""
    kt = np.linspace(-k, k, 4001)[1:-1]
    A = np.exp(-(kt * w0 / 2) ** 2)
    kz = np.sqrt(k**2 - kt**2)
    # beam axis direction (travel) = (-cos, -sin) of theta_inc
    c, s = np.cos(theta_inc), np.sin(theta_inc)
    p = points - center
    along = -(p[:, 0] * c + p[:, 1] * s)          # coordinate along travel dir
    trans = -p[:, 0] * s + p[:, 1] * c
    ph = np.exp(-1j * (np.outer(along, kz) + np.outer(trans, kt)))
    return (ph @ A) * (kt[1] - kt[0])


def main():
    np.set_printoptions(precision=4)
    print(f"lambda = {lam*1e3:.3f} mm, d = {d*1e3:.1f} mm\n")

    # ------------------------------------------------------------------
    # 3-D FFT grid centred on the horn axis
    # ------------------------------------------------------------------
    N, dx = 1024, lam / 6
    x = centered_grid(N, dx); y = centered_grid(N, dx)
    E_tx = horn_tx_aperture_field((x, y), a1, b1, rho1, rho2, f)
    dA = dx * dx

    # T1: plane-wave limit -> effective area / directivity -------------------
    E0 = 1.0
    E_pw = np.where(np.abs(E_tx) > 0, E0, 0.0)            # uniform, normal incidence
    V, info = open_circuit_voltage(E_pw, E_tx, dA, R_A, e_rad)
    A_e = info["P_L_matched"] / (abs(E0)**2 / (2 * ETA0))
    D_rec = 4 * np.pi * A_e / (e_rad * lam**2)
    D_bal = float(compute_directivity(0.0, np.pi / 2, a1, b1, rho1, rho2, f, E1=1.0)[0])
    print("T1 plane wave, E0 = 1 V/m")
    print(f"   |V_oc| = {abs(V)*1e3:.4f} mV,  A_e = {A_e*1e4:.3f} cm^2")
    print(f"   D from reciprocity = {10*np.log10(D_rec):.3f} dBi, "
          f"Balanis compute_directivity = {10*np.log10(D_bal):.3f} dBi")
    V_old = E0 * np.sqrt(4 * A_e * R_A / (2 * ETA0))       # utils.field_to_open_circuit_voltage
    print(f"   utils.field_to_open_circuit_voltage would give {V_old*1e3:.4f} mV "
          f"(ratio {abs(V)/V_old:.4f} = sqrt(2) ?)\n")

    # T2: source reconstruction (literal inverse) ----------------------------
    E_d = forward_outgoing(E_tx, (dx, dx), d)
    E_rec = propagate_to_aperture(E_d, (dx, dx), f, d, wave="outgoing", evanescent="drop")
    m = np.abs(E_tx) > 0
    err = np.linalg.norm(E_rec[m] - E_tx[m]) / np.linalg.norm(E_tx[m])
    print(f"T2 forward -> inverse round trip, rel. L2 error on aperture: {err:.3e}")
    E_rec_t = propagate_to_aperture(E_d, (dx, dx), f, d, wave="outgoing",
                                    evanescent="tikhonov", tikhonov_alpha=1e-6)
    err_t = np.linalg.norm(E_rec_t[m] - E_tx[m]) / np.linalg.norm(E_tx[m])
    # the loss is the evanescent spectrum (|k_t| > k) of the sharp-edged aperture,
    # which has decayed by exp(-|kz| d) at the plane; compare with its propagating part
    E_lp = propagate_to_aperture(E_tx, (dx, dx), f, 0.0, wave="outgoing", evanescent="drop")
    err_lp = np.linalg.norm(E_rec - E_lp) / np.linalg.norm(E_lp)
    frac_ev = 1 - np.linalg.norm(E_lp)**2 / np.linalg.norm(E_tx)**2
    print(f"   vs. propagating part of the true aperture field: {err_lp:.3e}"
          f"  (evanescent energy fraction of E_tx: {frac_ev:.3e})")
    print(f"   with Tikhonov (alpha=1e-6) instead of dropping: {err_t:.3e}\n")

    # T3: time reversal -> perfect coupling ----------------------------------
    E_inc_d = np.conj(E_d)              # phase-conjugate of the horn's own beam
    E_inc_ap = propagate_to_aperture(E_inc_d, (dx, dx), f, d, wave="incoming")
    V3, info3 = open_circuit_voltage(E_inc_ap[m], E_tx[m], dA, R_A, e_rad)
    print(f"T3 phase-conjugated own beam: coupling efficiency = {info3['coupling_eff']:.5f}"
          f"  (ideal 1; P_L/P_inc = {info3['P_L_matched']/info3['P_inc_through_aperture']:.4f}"
          f" = e_rad x coupling)\n")

    # T4: surface independence of reciprocity --------------------------------
    # incident: Gaussian-like beam from the plasma, tilted 5 deg, offset 8 mm
    X, Y = np.meshgrid(x, y, indexing="ij")
    th = np.deg2rad(5.0); w = 25e-3
    E_inc_d = np.exp(-((X - 8e-3)**2 + Y**2) / w**2) * np.exp(+1j * k * np.sin(th) * X)
    E_inc_ap = propagate_to_aperture(E_inc_d, (dx, dx), f, d, wave="incoming")
    I_plane = reciprocity_integral_spectral(E_d, E_inc_d, (dx, dx), f)
    I_ap = reciprocity_integral_spectral(E_tx, E_inc_ap, (dx, dx), f)
    I_par = (2 / ETA0) * np.sum(E_tx * E_inc_ap) * dA
    print("T4 reciprocity integral (tilted, offset incident beam)")
    print(f"   at detection plane (exact)   : {I_plane:.6e}")
    print(f"   at aperture (exact spectral) : {I_ap:.6e}")
    print(f"   at aperture (paraxial E.E)   : {I_par:.6e}  "
          f"rel diff {abs(I_par-I_plane)/abs(I_plane):.2e}")
    V4, info4 = open_circuit_voltage(E_inc_ap[m], E_tx[m], dA, R_A, e_rad)
    print(f"   V_oc = {abs(V4)*1e3:.4f} mV  angle {np.degrees(np.angle(V4)):.2f} deg, "
          f"coupling = {info4['coupling_eff']:.4f}\n")

    # T5: offset plane via resample_plane --------------------------------------
    # same incident beam, but known only on a 120 mm x 120 mm window centred at (8,0) mm
    xl = centered_grid(361, lam / 6); yl = centered_grid(361, lam / 6)
    XL, YL = np.meshgrid(xl, yl, indexing="ij")
    E_win = np.exp(-(XL**2 + YL**2) / w**2) * np.exp(1j * k * np.sin(th) * (XL + 8e-3))
    E_full = resample_plane(E_win, (xl, yl), (8e-3, 0.0), (x, y))
    V5, _ = open_circuit_voltage(propagate_to_aperture(E_full, (dx, dx), f, d)[m],
                                 E_tx[m], dA, R_A, e_rad)
    print(f"T5 offset window + resampling: V_oc = {abs(V5)*1e3:.4f} mV "
          f"(T4: {abs(V4)*1e3:.4f} mV)\n")

    # T6: arbitrary (tilted) plane, 2-D fw2d-like geometry, RS-I --------------
    # horn at origin looking along +x, H-plane cut; detection line tilted 20 deg
    s_ap, r_ap = aperture_points([0.0, 0.0], [1.0, 0.0], None, a1, b1, 81, None)
    ds_ap = s_ap[1] - s_ap[0]
    E_tx2 = horn_tx_aperture_field((s_ap,), a1, b1, rho1, rho2, f)
    tilt = np.deg2rad(20.0)
    n_line = np.array([-np.cos(tilt), -np.sin(tilt)])          # towards antenna
    t_line = np.array([-np.sin(tilt), np.cos(tilt)])
    u = np.arange(-0.25, 0.25, lam / 8)
    r_line = np.array([d, 0.01]) + u[:, None] * t_line[None, :]
    beam_c = np.array([0.30, 0.03]); th_inc = np.deg2rad(4.0)
    E_line = plane_wave_beam_2d(r_line, th_inc, 30e-3, beam_c)
    E_ap_rs = rayleigh_sommerfeld_to_points(E_line, r_line, lam / 8, n_line, r_ap, f)
    E_ap_ex = plane_wave_beam_2d(r_ap, th_inc, 30e-3, beam_c)
    err6 = np.linalg.norm(E_ap_rs - E_ap_ex) / np.linalg.norm(E_ap_ex)
    print(f"T6 2-D tilted line (20 deg) -> aperture via RS-I: rel. error {err6:.2e}")
    V6, info6 = open_circuit_voltage(E_ap_rs, E_tx2, ds_ap, R_A, e_rad,
                                     out_of_plane_factor=np.sqrt(b1))
    V6x, _ = open_circuit_voltage(E_ap_ex, E_tx2, ds_ap, R_A, e_rad,
                                  out_of_plane_factor=np.sqrt(b1))
    print(f"   V_oc (RS) = {abs(V6)*1e3:.4f} mV, {np.degrees(np.angle(V6)):.2f} deg;"
          f"  V_oc (exact field) = {abs(V6x)*1e3:.4f} mV, {np.degrees(np.angle(V6x)):.2f} deg\n")

    # T7: 3-D RS vs FFT for a parallel, offset plane --------------------------
    n7, d7 = 121, lam / 4
    x7 = centered_grid(n7, d7)
    X7, Y7 = np.meshgrid(x7, x7, indexing="ij")
    E7 = np.exp(-((X7 - 5e-3)**2 + Y7**2) / w**2) * np.exp(1j * k * np.sin(th) * X7)
    src = np.stack([X7.ravel(), Y7.ravel(), np.full(X7.size, d)], -1)
    Xa, Ya, pts = aperture_points([0, 0, 0], [0, 0, 1], [0, 1, 0], a1, b1, 21, 17)
    E_rs = rayleigh_sommerfeld_to_points(E7.ravel(), src, d7**2, [0, 0, -1], pts, f)
    Nf, df_ = 1024, lam / 6
    xf = centered_grid(Nf, df_)
    E7f = resample_plane(E7, (x7, x7), (0, 0), (xf, xf))
    E_fft_ap = propagate_to_aperture(E7f, (df_, df_), f, d)
    E_fft = resample_plane(E_fft_ap, (xf, xf), (0, 0), (Xa[:, 0], Ya[0, :])).ravel()
    err7 = np.linalg.norm(E_rs - E_fft) / np.linalg.norm(E_fft)
    print(f"T7 3-D: RS-I vs angular spectrum on the aperture: rel. difference {err7:.2e}")


if __name__ == "__main__":
    main()
