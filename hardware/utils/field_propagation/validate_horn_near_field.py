"""
Validation of horn_near_field.py against CST exports of the W7-X PCR horn
at 25, 29, 33 and 40 GHz.

CST exports (one folder, names as written by CST):
    e-field (f=25;z=51.448) [1].txt    aperture plane z = 51.448 mm   (E)
    h-field (f=25;z=52) [1].txt        aperture plane z = 52 mm       (H)
    e-field (f=25) [1].txt             reference VOLUME z = 135..158 mm
    ...                                same for f = 29, 33, 40 GHz
    output_E_52.txt / output_H_52.txt  legacy 29 GHz aperture plane (z = 52 mm)
    output_E_158.txt / ...H_158.txt    legacy 29 GHz reference plane (z = 158 mm)
All exports are sampled with 20 points per wavelength (dx = lambda/20).

For every frequency and every aperture plane found:
  1) aperture power P_ap (expected ~ accepted power, 0.5 W input in CST)
  2) parallel propagation (iter_propagate_parallel: the aperture spectrum is
     computed once and reused for all slices) to EVERY z slice of the volume,
     compared with CST:  NRMSE of E and H (after one complex scale fit and raw),
     the fitted scale a (ideally |a| = 1, angle = 0) and the Poynting flux
     through each slice (model vs CST)
     configurations:  pad = auto (band limited)  and  pad = 1 (no padding,
     plain periodic FFT, no band limit), wave = forward | total
  3) optional (--tilt): spectrum vs Stratton-Chu for tilted horns at z = 158 mm

Usage
    python validate_horn_near_field.py [folder] [--freqs 25 29 33 40]
           [--z-stride 1] [--pads auto 1] [--waves forward total]
           [--boxes 40 50] [--tilt] [--sc-step 1] [--plot] [--out validation_out]
Volume exports are cached as '<file>.npz' after the first (slow) read.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from horn_near_field import (C0, ApertureField, AntennaPose, load_aperture,
                             load_field_txt, load_field_volume, FieldVolume,
                             iter_propagate_parallel, propagate_to_z_plane, nrmse)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPORT_DIR = REPO_ROOT / "hardware/utils/antenna/field_exports/W7X_PCR"
FREQS_GHZ = (25.0, 29.0, 33.0, 40.0)
P_IN = 0.5                                   # [W] CST port power

_CST = re.compile(r"^([eh])-field \(f=([\d.]+)(?:;z=([\d.]+))?\)(?: \[\d+\])?\.txt$", re.I)
_OLD = re.compile(r"^output_([EH])_(\d+(?:\.\d+)?)\.txt$")      # legacy 29 GHz names


# =============================================================================
# file discovery
# =============================================================================
def discover(folder: Path) -> dict:
    """{f_GHz: {"planes": {z_mm: {"E": path, "H": path}}, "volume": {"E":.., "H":..}}}"""
    db = {}
    for p in sorted(folder.iterdir()):
        m, o = _CST.match(p.name), _OLD.match(p.name)
        if m:
            q, f, z = m.group(1).upper(), float(m.group(2)), m.group(3)
        elif o:
            q, f, z = o.group(1).upper(), 29.0, o.group(2)
        else:
            continue
        e = db.setdefault(f, {"planes": {}, "volume": {}})
        if z is None:
            e["volume"][q] = p
        else:
            e["planes"].setdefault(float(z), {})[q] = p
    return db


def load_reference(entry) -> tuple:
    """Reference E, H volumes; falls back to a single plane (legacy 158 mm export)."""
    v = entry["volume"]
    if "E" in v and "H" in v:
        t = time.time()
        rE, rH = load_field_volume(str(v["E"]), "E"), load_field_volume(str(v["H"]), "H")
        print(f"  reference volume {rE.F.shape[1:]} (z, y, x), z = {rE.z[0]*1e3:.3f}.."
              f"{rE.z[-1]*1e3:.3f} mm, dz = {np.diff(rE.z).mean()*1e3:.3f} mm "
              f"({time.time()-t:.1f}s)")
        return rE, rH
    far = [z for z, d in entry["planes"].items() if z > 100 and "E" in d and "H" in d]
    if not far:
        return None, None
    z = max(far)
    pe = load_field_txt(str(entry["planes"][z]["E"]), "E")
    ph = load_field_txt(str(entry["planes"][z]["H"]), "H")
    as_vol = lambda p: FieldVolume(p.x, p.y, np.array([p.z]), p.F[:, None], p.quantity, p.unit)
    print(f"  reference plane z = {z} mm (no volume export found)")
    return as_vol(pe), as_vol(ph)


# =============================================================================
# metrics
# =============================================================================
def flux_z(E, H, dA):
    return float(0.5 * np.real(np.sum(E[0] * np.conj(H[1]) - E[1] * np.conj(H[0]))) * dA)


def _overlap(ap_axis, ref_axis, step):
    """Reference samples inside the aperture window, and (if the reference axis
    is a sub-grid of the aperture axis) their aperture indices, else None."""
    tol = 1e-3 * abs(step)
    keep = (ref_axis >= ap_axis.min() - tol) & (ref_axis <= ap_axis.max() + tol)
    r = ref_axis[keep]
    idx = np.rint((r - ap_axis[0]) / step).astype(int)
    ok = (idx.min() >= 0 and idx.max() < len(ap_axis)
          and np.allclose(ap_axis[np.clip(idx, 0, len(ap_axis) - 1)], r, atol=tol))
    return keep, (idx if ok else None)


def match_grids(ap, rE):
    """How the reference (x, y) grid relates to the aperture grid.

    Exported windows may differ by a sample or have a different spacing. Only
    the OVERLAP is compared (the field outside the exported aperture window is
    unknown anyway). Returns kx, ky (reference masks), ix, iy (aperture
    indices, or None if the reference has to be interpolated) and a text.
    """
    xr, yr = rE.x - ap.center[0], rE.y - ap.center[1]
    kx, ix = _overlap(ap.x, xr, ap.dx)
    ky, iy = _overlap(ap.y, yr, ap.dy)
    sub = ix is not None and iy is not None
    txt = (f"reference {len(yr)}x{len(xr)} (dx {np.diff(rE.x).mean()*1e3:.4f} mm), aperture "
           f"{len(ap.y)}x{len(ap.x)} (dx {ap.dx*1e3:.4f} mm) -> compared on the overlap "
           f"{ky.sum()}x{kx.sum()}, " + ("same grid points (no interpolation)" if sub
                                         else "model interpolated onto the reference grid"))
    return kx, ky, (ix if sub else None), (iy if sub else None), txt


def compare_volume(ap, rE, rH, pad, wave, z_stride, boxes_mm, verbose=False):
    """Propagate `ap` to every (z_stride-th) slice of the reference volume."""
    iz = np.arange(0, len(rE.z), z_stride)
    ds = rE.z[iz] - ap.center[2]
    kx, ky, ix, iy, txt = match_grids(ap, rE)
    if verbose:
        print("      grid: " + txt)
    kw = dict(wave=wave)
    if pad == "auto":
        kw.update(pad=None, band_limit=True)
    else:
        kw.update(pad=int(pad), band_limit=False)
    xr, yr = (rE.x - ap.center[0])[kx], (rE.y - ap.center[1])[ky]
    if ix is None:                      # different sampling -> windowed (interpolated) output
        kw.update(x_out=xr, y_out=yr)
    X, Y = np.meshgrid(xr, yr)
    masks = {f"box{b:g}": (np.abs(X) <= b * 1e-3) & (np.abs(Y) <= b * 1e-3) for b in boxes_mm}
    dA = abs(np.diff(rE.x).mean() * np.diff(rE.y).mean())
    res = {"z_mm": (rE.z[iz] * 1e3).tolist(), "P_model": [], "P_cst": [], "grid": txt}
    for k in list(masks) + ["beam20dB"]:
        res[k] = {"E_fit": [], "E_raw": [], "H_fit": [], "a_abs": [], "a_deg": []}
    t = time.time()
    gen = iter_propagate_parallel(ap, ds, **kw)
    sel = np.ix_(np.flatnonzero(ky), np.flatnonzero(kx))
    for n, (i, (d, E, H)) in enumerate(zip(iz, gen)):
        if ix is not None:              # pick the reference sample positions
            E, H = E[:, iy][:, :, ix], H[:, iy][:, :, ix]
        RE = rE.F[:, i][(slice(None),) + sel].astype(complex)
        RH = rH.F[:, i][(slice(None),) + sel].astype(complex)
        I = np.sum(np.abs(RE) ** 2, axis=0)
        mk = dict(masks, beam20dB=I >= 1e-2 * I.max())          # -20 dB beam footprint
        for k, m in mk.items():
            eE, a = nrmse(E[:, m], RE[:, m])
            res[k]["E_fit"].append(eE)
            res[k]["E_raw"].append(nrmse(E[:, m], RE[:, m], fit_complex=False)[0])
            res[k]["H_fit"].append(nrmse(H[:, m], RH[:, m])[0])
            res[k]["a_abs"].append(float(abs(a)))
            res[k]["a_deg"].append(float(np.angle(a, deg=True)))
        res["P_model"].append(flux_z(E, H, dA))
        res["P_cst"].append(flux_z(RE, RH, dA))
        if n == len(iz) - 1:
            res["last"] = {"E_model": E, "E_cst": RE}
    res["time_s"] = time.time() - t
    return res


def print_run(tag, r, mask):
    m = r[mask]
    sel = sorted({0, len(r["z_mm"]) // 2, len(r["z_mm"]) - 1})
    cols = "  ".join(f"z={r['z_mm'][i]:6.2f}: E {m['E_fit'][i]:.4f}/{m['E_raw'][i]:.4f} "
                     f"H {m['H_fit'][i]:.4f} a={m['a_abs'][i]:.3f}<{m['a_deg'][i]:+.1f}"
                     for i in sel)
    print(f"    {tag:22s} [{mask}] max E_fit {max(m['E_fit']):.4f}  {cols}  ({r['time_s']:.1f}s)")


# =============================================================================
# tilted antenna checks (spectrum vs Stratton-Chu), as in the 29 GHz version
# =============================================================================
def tilt_checks(ap, ref_plane, half=0.05, n=41, src_step=1):
    """src_step: Stratton-Chu source decimation. With lambda/20 exports step 1 is
    affordable (sources below 1e-3 of the peak are skipped anyway); decimation
    costs accuracy at the sharp aperture rim (step 2: ~2 %, step 3: ~4 %)."""
    st = int(src_step)
    z = ref_plane.z
    xq = np.linspace(-half, half, n)
    # untilted direct sum vs CST (coarse grid: interpolate CST onto xq)
    from horn_near_field import interp_plane
    E, _, info = propagate_to_z_plane(ap, z, xq, xq)
    Rq = interp_plane(ref_plane.x, ref_plane.y, ref_plane.F, xq, xq)
    print(f"    direct untilted ({info['modes']} modes) vs CST: NRMSE E {nrmse(E, Rq)[0]:.4f}")
    E_sc, _, _ = propagate_to_z_plane(ap, z, xq, xq, method="sc", src_step=st, chunk=32)
    print(f"    direct vs SC (untilted, src_step={st}): {nrmse(E, E_sc, False)[0]:.4f}")
    poses = {"ry=+10": dict(ry_deg=10), "ry=-10": dict(ry_deg=-10), "ry=20": dict(ry_deg=20),
             "rx=15,rz=30": dict(rx_deg=15, rz_deg=30),
             "ry=10 about throat": dict(ry_deg=10, pivot=(0, 0, 0.0))}
    res = {}
    for name, kw in poses.items():
        pose = AntennaPose.from_tilt(ap.center, **kw)
        t = time.time(); Es, Hs, i1 = propagate_to_z_plane(ap, z, xq, xq, pose); t1 = time.time() - t
        t = time.time()
        Ec, Hc, _ = propagate_to_z_plane(ap, z, xq, xq, pose, method="sc", src_step=st, chunk=32)
        t2 = time.time() - t
        res[name] = Es
        print(f"    {name:20s} spectrum(pad {i1['pad']}, {i1['modes']} modes, {t1:.1f}s) vs "
              f"SC({t2:.1f}s): E {nrmse(Es, Ec, False)[0]:.4f}  H {nrmse(Hs, Hc, False)[0]:.4f}"
              f"  boresight hit {np.round(pose.boresight_hit_z(z) * 1e3, 1)} mm")
    Ep, Em = res["ry=+10"], res["ry=-10"]
    print("    mirror |E| ry=+10 vs ry=-10 (x->-x): %.2e"
          % (np.linalg.norm(np.abs(Ep) - np.abs(Em[:, :, ::-1])) / np.linalg.norm(np.abs(Ep))))


# =============================================================================
# plots
# =============================================================================
def make_plots(all_res, out: Path, mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    freqs = sorted(all_res)
    fig, axs = plt.subplots(1, len(freqs), figsize=(4.2 * len(freqs), 3.6), squeeze=False,
                            sharey=True)
    for ax, f in zip(axs[0], freqs):
        for tag, r in all_res[f].items():
            ax.semilogy(r["z_mm"], r[mask]["E_fit"], label=tag)
        ax.set_title(f"{f:g} GHz"); ax.set_xlabel("z [mm]"); ax.grid(True, which="both", alpha=.3)
    axs[0][0].set_ylabel(f"NRMSE E (complex fit, {mask})")
    axs[0][-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "nrmse_vs_z.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(2, len(freqs), figsize=(3.6 * len(freqs), 6.6), squeeze=False)
    for j, f in zip(range(len(freqs)), freqs):
        r = next(iter(all_res[f].values()))
        Ec, Em = r["last"]["E_cst"], r["last"]["E_model"]
        c = int(np.argmax(np.sum(np.abs(Ec) ** 2, axis=(1, 2))))         # dominant component
        vmax = np.abs(Ec[c]).max()
        for i, (F, ttl) in enumerate(((Ec, "CST"), (Em, "model"))):
            axs[i][j].imshow(np.abs(F[c]), origin="lower", vmin=0, vmax=vmax, cmap="viridis")
            axs[i][j].set_title(f"{f:g} GHz |E{'xyz'[c]}| {ttl}, z={r['z_mm'][-1]:.1f} mm",
                                fontsize=8)
            axs[i][j].set_xticks([]); axs[i][j].set_yticks([])
    fig.tight_layout(); fig.savefig(out / "field_maps_last_slice.png", dpi=130); plt.close(fig)


# =============================================================================
def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("folder", nargs="?", default=str(EXPORT_DIR))
    ap_.add_argument("--freqs", type=float, nargs="+", default=list(FREQS_GHZ))
    ap_.add_argument("--planes", type=float, nargs="*", default=None,
                     help="aperture planes z [mm] to use (default: all found, z < 100 mm)")
    ap_.add_argument("--z-stride", type=int, default=1, help="use every n-th volume slice")
    ap_.add_argument("--pads", nargs="+", default=["auto", "1"])
    ap_.add_argument("--waves", nargs="+", default=["forward", "total"])
    ap_.add_argument("--boxes", type=float, nargs="+", default=[40.0, 50.0],
                     help="half widths [mm] of the square comparison windows")
    ap_.add_argument("--tilt", action="store_true", help="tilted-horn spectrum vs SC checks")
    ap_.add_argument("--sc-step", type=int, default=1, help="Stratton-Chu source decimation")
    ap_.add_argument("--plot", action="store_true")
    ap_.add_argument("--out", default="validation_out")
    a = ap_.parse_args()

    folder, out = Path(a.folder), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    db = discover(folder)
    print(f"exports in {folder}: " + ", ".join(
        f"{f:g} GHz (planes {sorted(e['planes'])}, volume {'yes' if e['volume'] else 'no'})"
        for f, e in sorted(db.items())))
    mask_main = f"box{a.boxes[0]:g}"
    summary, all_res = {}, {}
    for f in a.freqs:
        if f not in db:
            print(f"\n=== {f:g} GHz: no exports found, skipped"); continue
        e = db[f]
        print(f"\n=== {f:g} GHz  (lambda = {C0/(f*1e9)*1e3:.3f} mm)")
        rE, rH = load_reference(e)
        if rE is None:
            print("  no reference volume/plane, skipped"); continue
        planes = [z for z, d in sorted(e["planes"].items())
                  if z < 100 and "E" in d and "H" in d and (a.planes is None or z in a.planes)]
        summary[f], all_res[f] = {}, {}
        for zp in planes:
            t = time.time()
            ap = load_aperture(str(e["planes"][zp]["E"]), f * 1e9, h_file=str(e["planes"][zp]["H"]))
            P_ap = ap.power_z()
            print(f"  aperture z = {zp} mm (file z = {ap.center[2]*1e3:.4f} mm): grid {ap.E.shape[1:]}, dx = {ap.dx*1e3:.4f} mm "
                  f"(lambda/{C0/(f*1e9)/ap.dx:.1f}), P_ap = {P_ap:.4f} W "
                  f"(P_in = {P_IN} W)  ({time.time()-t:.1f}s)")
            first = True
            for pad in a.pads:
                for w in a.waves:
                    tag = f"z{zp:g} pad={pad} {w}"
                    try:
                        r = compare_volume(ap, rE, rH, pad, w, a.z_stride, a.boxes, verbose=first)
                    except ValueError as err:
                        print(f"    pad={pad} {w}: skipped ({err})")
                        continue
                    first = False
                    print_run(f"pad={pad} {w}", r, mask_main)
                    print_run("", r, "beam20dB")
                    Pm, Pc = np.array(r["P_model"]), np.array(r["P_cst"])
                    print(f"      flux through slices: CST {Pc.min():.4f}..{Pc.max():.4f} W, "
                          f"model/CST {np.min(Pm/Pc):.4f}..{np.max(Pm/Pc):.4f}")
                    all_res[f][tag] = r
                    summary[f][tag] = {"P_ap": P_ap, "time_s": r["time_s"],
                                       **{k: {q: [float(np.min(v)), float(np.max(v))]
                                              for q, v in r[k].items()}
                                          for k in r if k.startswith(("box", "beam"))}}
            if a.tilt:
                print(f"  tilted horn checks (aperture z = {zp} mm, reference z = {rE.z[-1]*1e3:.1f} mm)")
                last = rE.plane(len(rE.z) - 1)
                last.F = last.F.astype(complex)
                tilt_checks(ap, last, src_step=a.sc_step)
    if a.plot and all_res:
        make_plots(all_res, out, mask_main)
        print(f"\nplots written to {out}/")
    (out / "validate_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"summary written to {out / 'validate_summary.json'}")


if __name__ == "__main__":
    main()
