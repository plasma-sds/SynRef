"""
Tests for aperture_receive.py (built on horn_near_field.py).

Uses the ideal Balanis aperture (ideal_aperture_field), so no CST export is
needed. W7-X horn: a1=39.97 mm, b1=30.588 mm, rho1=53.994 mm, rho2=53.188 mm.

    T1  plane-wave limit:   P_L = D lambda^2/(4 pi) S_inc  vs Balanis directivity
    T2  back-propagation:   propagate_parallel(-d) inverts propagate_parallel(+d)
    T3  conjugate own beam on a parallel plane -> P_L / P_t ~ captured fraction
    T4  surface independence: V on the aperture == V on the incident plane
    T5  tilted detection plane: spectrum vs Stratton-Chu, and the SAME beam
        sampled on a parallel and on a tilted plane gives the same V
    T6  fw2d line reciprocity (2-D + L_eff) vs 3-D plane reciprocity

Run:  python test_aperture_receive.py      (or pytest)
      repo: python -m hardware.utils.field_propagation.test_aperture_receive
"""
import time
import numpy as np

try:                                    # repo: hardware/utils/field_propagation/
    from hardware.utils.field_propagation.horn_near_field import (
        C0, ETA0, ApertureField, AntennaPose, propagate_parallel, propagate_to_points,
        ideal_aperture_field, fw2d_pose, aperture_to_fw2d_line, nrmse)
    from hardware.utils.field_propagation.aperture_receive import (
        reverse_direction, phase_conjugate, with_frame, incident_on_aperture,
        open_circuit_voltage, open_circuit_voltage_on_plane, fw2d_open_circuit_voltage)
except ImportError:                     # flat layout (scripts next to each other)
    from horn_near_field import (C0, ETA0, ApertureField, AntennaPose, propagate_parallel,
                                 propagate_to_points, ideal_aperture_field, fw2d_pose,
                                 aperture_to_fw2d_line, nrmse)
    from aperture_receive import (reverse_direction, phase_conjugate, with_frame,
                                  incident_on_aperture, open_circuit_voltage,
                                  open_circuit_voltage_on_plane, fw2d_open_circuit_voltage)
try:
    from hardware.utils.antenna.pyramidal_horn_farfield_E_U import compute_directivity
except ImportError:
    try:
        from pyramidal_horn_farfield_E_U import compute_directivity
    except ImportError:
        compute_directivity = None      # T1 then only checks lorentz == paraxial

A1, B1, RHO1, RHO2 = 39.97e-3, 30.588e-3, 53.994e-3, 53.188e-3
F = 20e9
LAM = C0 / F
D = 106.5e-3
R_A = 50.0


def horn(**kw):
    kw.setdefault("polarization", "y")
    kw.setdefault("taper_axis", "x")
    return ideal_aperture_field(A1, B1, RHO1, RHO2, F, E1=1.0, **kw)


def grid(L, d):
    n = int(np.ceil(L / d))
    return (np.arange(n) - n // 2) * d


def received_fraction(V, tx):
    """P_L / P_t (P_t = power radiated by tx)."""
    return abs(V) ** 2 / (8 * R_A) / tx.power_z()


def conjugate_on_plane(tx, tx_pose, x, y, pose):
    """Phase-conjugated (time-reversed) transmit beam sampled on the plane
    (x, y, pose); +z' of `pose` must point back to the antenna."""
    g = ApertureField(x=x, y=y, E=np.zeros((3, len(y), len(x)), complex), freq=tx.freq,
                      center=pose.t)
    E, H, _ = propagate_to_points(tx, pose.grid_points(g), tx_pose)
    sh = (len(y), len(x))
    g.E = with_frame(np.conj(E), pose, sh)
    g.H = with_frame(-np.conj(H), pose, sh)
    return g


# -----------------------------------------------------------------------------
def test_T1_plane_wave_directivity():
    tx = horn()
    E0 = 1.0
    E_i = np.zeros_like(tx.E); E_i[1] = E0                 # y-polarised, travelling -z
    H_i = np.zeros_like(tx.E); H_i[0] = E0 / ETA0          # (-z) x y = +x
    S = E0 ** 2 / (2 * ETA0)
    D_bal = np.nan
    if compute_directivity is not None:
        _, D_bal, _ = compute_directivity(0.0, np.pi / 2, A1, B1, RHO1, RHO2, F, E1=1.0)
    out = {}
    for m in ("lorentz", "paraxial"):
        V, info = open_circuit_voltage(E_i, tx, H_i, R_A=R_A, method=m)
        out[m] = 10 * np.log10(4 * np.pi * info["P_L"] / (LAM ** 2 * S))
    print(f"T1 directivity: lorentz {out['lorentz']:.3f} dBi, paraxial {out['paraxial']:.3f} dBi,"
          f" Balanis {float(D_bal):.3f} dBi")
    if compute_directivity is not None:
        assert abs(out["lorentz"] - float(D_bal)) < 0.1
    assert abs(out["paraxial"] - out["lorentz"]) < 1e-9     # identical for H = z x E / eta


def test_T2_back_propagation():
    # (a) operator inversion on a smooth beam (no window truncation, no evanescent content)
    x = grid(0.30, LAM / 6); X, Y = np.meshgrid(x, x)
    Eg = np.zeros((3,) + X.shape, complex); Eg[1] = np.exp(-(X ** 2 + Y ** 2) / 0.03 ** 2)    # w0 = 2 lambda: no evanescent content
    g = ApertureField(x, x, Eg, F)
    E1, _ = propagate_parallel(g, D, pad=4)
    E0, _ = propagate_parallel(ApertureField(x, x, E1, F), -D, pad=4)
    e_g = nrmse(E0[:2], Eg[:2], fit_complex=False)[0]
    # (b) horn aperture: what is recoverable from a finite plane at D
    tx = horn(extent=8, dx=LAM / 6, dy=LAM / 6, with_H=False)
    E1, _ = propagate_parallel(tx, D, pad=4, s_max=None)
    E0b, _ = propagate_parallel(ApertureField(tx.x, tx.y, E1, F), -D, pad=4, s_max=None)
    E0t, _ = propagate_parallel(ApertureField(tx.x, tx.y, E1, F), -D, pad=4, s_max=None,
                                evanescent="tikhonov", tikhonov_alpha=1e-4)
    e_ap = nrmse(E0b[:2], tx.E[:2], fit_complex=False)[0]
    e_t = nrmse(E0t[:2], tx.E[:2], fit_complex=False)[0]
    edge = max(np.abs(E1[1][:2]).max(), np.abs(E1[1][-2:]).max()) / np.abs(E1[1]).max()
    print(f"T2 Gaussian beam: forward(+D) -> back(-D) nrmse {e_g:.2e}")
    print(f"   horn aperture reconstructed from the plane at D: nrmse {e_ap:.3f} (drop), "
          f"{e_t:.3f} (tikhonov 1e-4); the plane window cuts sidelobes at {edge:.0%} of peak")
    assert e_g < 1e-6
    assert e_ap < 0.3


def test_T3_T4_conjugate_parallel_plane():
    tx = horn()
    x = grid(0.30, LAM / 4); y = grid(0.30, LAM / 4)
    # time-reversed own beam on z = D, expressed in the GLOBAL frame (normal +z) ...
    Et, Ht = propagate_parallel(tx, D, x_out=x, y_out=y)
    glob = phase_conjugate(ApertureField(x, y, Et, F, H=Ht, center=np.array([0, 0, D])))
    # ... and turned into an incident plane facing the antenna (as for a CST export)
    inc, pose = reverse_direction(glob)
    t0 = time.time()
    E_i, H_i, info = incident_on_aperture(inc, pose, tx)
    V_ap, vi = open_circuit_voltage(E_i, tx, H_i, R_A=R_A)
    V_px, _ = open_circuit_voltage(E_i, tx, H_i, R_A=R_A, method="paraxial")
    t1 = time.time()
    V_pl, _ = open_circuit_voltage_on_plane(inc, pose, tx, R_A=R_A)
    t2 = time.time()
    eta = received_fraction(V_ap, tx)
    # truncated time-reversed beam: V ~ Int_plane (E_t x H_t*) -> P_L/P_t = (P_plane/P_t)^2
    cap = ApertureField(x, y, Et, F, H=Ht).power_z() / tx.power_z()
    print(f"T3 conjugate beam (parallel plane, {info['method']}, {t1 - t0:.2f}s): "
          f"P_L/P_t = {eta:.4f}, expected (P_plane/P_t)^2 = {cap ** 2:.4f}, coupling = "
          f"{vi['coupling']:.4f}, paraxial/lorentz = {abs(V_px / V_ap):.4f}")
    print(f"T4 aperture vs incident plane: |V_ap| = {abs(V_ap):.5f} V, |V_plane| = {abs(V_pl):.5f} V, "
          f"rel. diff {abs(V_pl - V_ap) / abs(V_ap):.2e} ({t2 - t1:.2f}s)")
    assert abs(eta / cap ** 2 - 1) < 2e-2
    assert abs(V_pl - V_ap) / abs(V_ap) < 2e-2
    # wave separation: adding the OUTGOING beam (total-field export) must not change V
    glob_tot = ApertureField(x, y, glob.E + Et, F, H=glob.H + Ht, center=glob.center)
    inc_tot, pose_tot = reverse_direction(glob_tot)
    E_i2, H_i2, _ = incident_on_aperture(inc_tot, pose_tot, tx)
    V_tot, _ = open_circuit_voltage(E_i2, tx, H_i2, R_A=R_A)
    V_tot_pl, _ = open_circuit_voltage_on_plane(inc_tot, pose_tot, tx, R_A=R_A)
    print(f"   total-field export (incident + outgoing): V/V_inc = {abs(V_tot / V_ap):.4f} "
          f"(aperture), {abs(V_tot_pl / V_ap):.4f} (on plane)")
    assert abs(V_tot - V_ap) / abs(V_ap) < 2e-2
    assert abs(V_tot_pl - V_ap) / abs(V_ap) < 2e-2
    return V_ap, inc, pose


def test_T5_tilted_plane():
    tx = horn()
    V_par, inc_par, pose_par = test_T3_T4_conjugate_parallel_plane()
    tilt = np.deg2rad(10)
    x = grid(0.26, LAM / 4); y = grid(0.26, LAM / 4)
    n_back = -np.array([np.sin(tilt), 0, np.cos(tilt)])                # towards the antenna
    pose_t = AntennaPose.from_axes([0.0, 0.0, D - 0.05], n_back, [1.0, 0.0, 0.0])
    # (a) the SAME physical beam: propagate the parallel-plane incident field to the tilted plane
    g = ApertureField(x, y, np.zeros((3, len(y), len(x)), complex), F, center=pose_t.t)
    E, H, _ = propagate_to_points(inc_par, pose_t.grid_points(g), pose_par)
    inc_t = ApertureField(x, y, with_frame(E, pose_t, g.E.shape[1:]),
                          F, H=with_frame(H, pose_t, g.E.shape[1:]), center=pose_t.t)
    res = {}
    for m in ("spectrum", "stratton_chu"):
        t0 = time.time()
        E_i, H_i, _ = incident_on_aperture(inc_t, pose_t, tx, method=m)
        res[m] = open_circuit_voltage(E_i, tx, H_i, R_A=R_A)[0]
        print(f"T5 tilted 10 deg, {m:12s}: |V| = {abs(res[m]):.5f} V, V/V_parallel = "
              f"{abs(res[m] / V_par):.4f}, dphase = {np.degrees(np.angle(res[m] / V_par)):+.2f} deg"
              f" ({time.time() - t0:.1f}s)")
    V_pl, _ = open_circuit_voltage_on_plane(inc_t, pose_t, tx, R_A=R_A)
    print(f"   on the tilted plane itself:  V/V_parallel = {abs(V_pl / V_par):.4f}")
    # (b) conjugate beam generated directly on the tilted plane
    inc_c = conjugate_on_plane(tx, AntennaPose(), x, y, pose_t)
    E_i, H_i, _ = incident_on_aperture(inc_c, pose_t, tx)
    print(f"   conjugate beam on tilted plane: P_L/P_t = "
          f"{received_fraction(open_circuit_voltage(E_i, tx, H_i, R_A=R_A)[0], tx):.4f}")
    for m in res:
        assert abs(res[m] - V_par) / abs(V_par) < 3e-2
    assert abs(V_pl - V_par) / abs(V_par) < 3e-2


def test_T6_fw2d_line():
    tx = horn(polarization="x", taper_axis="y")              # consistent with fw2d_pose
    y_line = grid(0.5, LAM / 10)
    for ang in (0.0, 10.0):
        pose = fw2d_pose(0.0, 0.0, ang)
        x_line = D
        _, _, Ez_t, _ = aperture_to_fw2d_line(tx, x_line, y_line, 0.0, 0.0, ang)
        V2, i2 = fw2d_open_circuit_voltage(np.conj(Ez_t), y_line, x_line, tx, 0.0, 0.0, ang,
                                           R_A=R_A)
        # 3-D reference: conjugate beam on the full plane X = x_line (Y, Z)
        ip = AntennaPose.from_axes([x_line, 0, 0], [-1, 0, 0], [0, 0, 1])   # x' = Z, y' = Y
        inc = conjugate_on_plane(tx, pose, grid(0.36, LAM / 4), y_line[::2], ip)
        V3, _ = open_circuit_voltage_on_plane(inc, ip, tx, pose, R_A=R_A)
        print(f"T6 fw2d angle {ang:4.1f} deg: V_2D = {abs(V2):.5f} V (L_eff = "
              f"{i2['L_eff'].real * 1e3:.2f} mm), V_3D = {abs(V3):.5f} V, ratio "
              f"{abs(V2 / V3):.4f}, P_L/P_t 2D {received_fraction(V2, tx):.4f}")
        Vc, ic = fw2d_open_circuit_voltage(np.conj(Ez_t), y_line, x_line, tx, 0.0, 0.0, ang,
                                           R_A=R_A, out_of_plane="matched_cut")
        print(f"   separable Z-cut estimate ('matched_cut'): L_eff = {ic['L_eff'].real * 1e3:.2f} mm,"
              f" V_2D/V_3D = {abs(Vc / V3):.4f}")
        assert abs(abs(V2 / V3) - 1) < 0.02
    # mirror model for a flat-in-Z reflector 0.1 m behind the line
    V_m, i_m = fw2d_open_circuit_voltage(np.conj(Ez_t), y_line, x_line, tx, 0, 0, 10.0,
                                         R_A=R_A, out_of_plane="mirror", mirror_distance=0.1)
    print(f"   out_of_plane='mirror' (0.1 m): |L_eff| = {abs(i_m['L_eff']) * 1e3:.2f} mm")


if __name__ == "__main__":
    t = time.time()
    test_T1_plane_wave_directivity()
    test_T2_back_propagation()
    test_T5_tilted_plane()          # runs T3/T4 first
    test_T6_fw2d_line()
    print(f"all tests passed ({time.time() - t:.1f}s)")
