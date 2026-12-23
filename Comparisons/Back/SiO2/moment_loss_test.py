"""Test, not a paper figure: wall loss in the first energy moment of the 1.5D model.

The model subtracts the wall loss from the inlet flux only. Multiplying the 1D energy equation by z and
integrating over the heated length gives
    d/dt int(z e dz) = K Ts^(4+alpha) - int(z s dz),     s = wall loss per unit foam volume,
and with the profile factors of the lossless solution kept, the second term amounts to replacing
    I(t) = int(H dt)   by   I(t) - (1/K) int int(z s dz) dt
in the implicit solve for H and in x_F. No free parameter is added.

Five versions are compared:
    present      the model as it is; x_F is taken as the front on the axis
    moment       with the loss moment; x_F still taken as the front on the axis
    moment+mean  with the loss moment; x_F, which comes from an energy balance over the whole cross-section, is
                 taken as the radial mean, and the axis value is x_F / <J0(kappa_0 r)>. The front at the wall,
                 which sets the heated wall length, follows from the axis value.
    moment+meanp as moment+mean, with the front shape J0^p, p = (4+alpha-beta)/8, instead of J0
                 (Front_curvature_Ta2O5.pdf in Project_1_docs/Wall_loss_and_front_shape)
    moment+meanp+Tw  as moment+meanp, with the wall loss driven by the foam temperature at the wall,
                 Tw = Ts (J0(kappa_0 R)/<J0>)^(1/4), instead of Ts

model_main.py is not modified: its source is patched in memory (every patched line must occur exactly once).
Settings: marshak_wall_loss, no ablation, no lambda_eff, Henyey profile. Reference: the 2D diffusion simulation.

Run: .venv\\Scripts\\python.exe Comparisons\\Back\\SiO2\\moment_loss_test.py [SiO2 or Ta2O5, default SiO2] [time step in ns, default 0.01]
Writes moment_loss_test.csv and moment_loss_test.png in Comparisons/Back/<material> (only for the default time step).
"""

import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MATERIAL = next((a for a in sys.argv[1:] if a in ("SiO2", "Ta2O5")), "SiO2")
OUT = ROOT / "Comparisons" / "Back" / MATERIAL
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["PHYSICS_MATERIAL"] = MATERIAL

import parameters

parameters.Flattop_condition = False  # Henyey; must be set before the model is loaded

import numpy as np
import pandas as pd

SIM = ROOT / "Data_new" / "Back" / MATERIAL / "2D_simulation"
WALLS = [("Gold", "Au", "red"), ("Copper", "Cu", "orange"), ("Be", "Be", "cyan"), ("Vacuum", "vacuum", "gray")]
if MATERIAL == "Ta2O5":
    WALLS = [WALLS[0], WALLS[2]]  # the simulations that use the current parameters

PATCHES = [
    ("    E_wall_array_erg[0] = 0.0\n",
     "    E_wall_array_erg[0] = 0.0\n"
     "    _tw = 1.0  # Tw/Ts in the wall loss\n"
     "    J_loss = 0.0  # (1/K) int int(z s dz) dt\n"
     "    K_diff = 16.0 * sigma_SB_hev * g * rho ** (-lambda_param - 1.0) / (3.0 * (4.0 + alpha))\n"),
    ("        H_new = WavefrontHelpers.solve_for_H_new_brentq(Z1, eps, E2, I_prev, H_prev, dt_i)\n",
     "        dq = WallLossModel.E_wall_array_dt(t_sec[i], dt_i, t_heat, Ts[i-1] * _tw, z_F_rcm[i-1], flat_top_profile=Flattop_condition, wall=wall_material)\n"
     "        dz_loc = z[1] - z[0]\n"
     "        S0 = np.sum(dq) * dz_loc * 2.0 * np.pi * R_cm\n"
     "        assert abs(S0 - dE_wall_hJ * 1e9) <= 1e-6 * max(S0, 1.0), 'zeroth moment differs from the wall loss'\n"
     "        J_loss += np.sum(z * dq) * dz_loc * (2.0 / R_cm) / K_diff\n"
     "        assert I_prev >= J_loss, 'the loss moment exceeds int(H dt)'\n"
     "        H_new = WavefrontHelpers.solve_for_H_new_brentq(Z1, eps, E2, I_prev - J_loss, H_prev, dt_i)\n"),
    ("        xF2 = pref * C_use * (H[i] ** (-eps)) * I[i]\n",
     "        xF2 = pref * C_use * (H[i] ** (-eps)) * (I[i] - J_loss)\n"),
    ("t_heat, R_cm, Ts[i-1], z_F_rcm[i-1], flat_top_profile=Flattop_condition, wall=wall_material,)",
     "t_heat, R_cm, Ts[i-1] * _tw, z_F_rcm[i-1], flat_top_profile=Flattop_condition, wall=wall_material,)"),
]


MEAN_PATCH = (
    "                z_F_rcm[i] = bessel_data[t_key]['z_F_at_rcm']\n",
    "                _m = r_grid <= R_cm * (1 + 1e-9)\n"
    "                _J = np.clip(bessel_data[t_key]['J0_profiles'][_m], 0.0, None) ** SHAPE_P\n"
    "                z_F_rcm[i] = xF[i] * _J[-1] * np.trapezoid(r_grid[_m], r_grid[_m]) / np.trapezoid(_J * r_grid[_m], r_grid[_m])\n"
    "                if WALL_T:\n"
    "                    _j = np.clip(bessel_data[t_key]['J0_profiles'][_m], 0.0, None)\n"
    "                    _tw = (_j[-1] * np.trapezoid(r_grid[_m], r_grid[_m]) / np.trapezoid(_j * r_grid[_m], r_grid[_m])) ** 0.25\n")
SHAPE_P = dict.fromkeys(("moment+meanp", "moment+meanp+Tw"), (4.0 + parameters.alpha - parameters.beta) / 8.0)  # 1 for the other versions
VERSIONS = ("present", "moment", "moment+mean", "moment+meanp", "moment+meanp+Tw")


def patched_model(version):
    src = (ROOT / "model_main.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    for old, new in PATCHES + ([MEAN_PATCH] if version.startswith("moment+mean") else []):
        if src.count(old) != 1:
            raise RuntimeError(f"model_main.py has changed, cannot patch: {old.strip()}")
        src = src.replace(old, new)
    mod = types.ModuleType("model_main_moment")
    mod.__file__ = str(ROOT / "model_main.py")
    mod.SHAPE_P = SHAPE_P.get(version, 1.0)
    mod.WALL_T = version.endswith("+Tw")
    exec(compile(src, "model_main_moment", "exec"), mod.__dict__)
    return mod


def run(job):
    wall, version, dt = job
    import model_main
    mod = model_main if version == "present" else patched_model(version)
    t = np.round(np.arange(dt, 3.0 + 1e-9, dt), 5)
    out = mod._marshak_appendixA_march(t, use_seconds=True, wall_loss=True, wall_material=wall, lam_eff=False)
    x, Ts, E, Ew = [np.asarray(a, float) for a in out[:4]]
    # radial mean of the model front, relative to the axis
    keys = np.array([k for k in out[5] if isinstance(k, float)])
    mean = np.full_like(x, np.nan)
    for i, ti in enumerate(t[2:], start=2):
        b = out[5][keys[np.argmin(abs(keys - ti))]]
        r = b["r_grid"]
        m = r <= parameters.R_cm * (1 + 1e-9)
        mean[i] = np.trapezoid(np.clip(b["J0_profiles"][m], 0, None) ** SHAPE_P.get(version, 1.0) * r[m], r[m]) / np.trapezoid(r[m], r[m])
    axis = 10 * x / np.where(np.isfinite(mean), mean, 1.0)
    return pd.DataFrame({"t": t, "xF": axis if version.startswith("moment+mean") else 10 * x, "xF_if_mean": axis, "Ts": Ts, "Ef": E, "Ew": Ew, "mean_over_axis": mean})


def simulation(wall):
    fr = pd.read_csv(SIM / "front_vs_time" / f"front_position_vs_time_{wall}_r0.csv")
    en = pd.read_csv(SIM / "energy_comparison" / f"simulated_energy_vs_time_{wall.lower()}.csv")
    mm = [c for c in fr.columns if "mm" in c.lower()][0]
    tc = [c for c in fr.columns if "time" in c.lower()][0]
    return fr[tc].to_numpy(), fr[mm].to_numpy(), en


def main():
    dt = next((float(a) for a in sys.argv[1:] if a != MATERIAL), 0.01)
    jobs = [(w, c, dt) for w, _, _ in WALLS for c in VERSIONS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        res = dict(zip(jobs, pool.map(run, jobs)))
    rows = []
    for w, name, _ in WALLS:
        ts, xs, en = simulation(w)
        sel = (ts >= 0.3) & (ts <= 3.0 + 1e-6)
        for c in VERSIONS:
            d = res[(w, c, dt)]
            dev = 100 * (np.interp(ts[sel], d.t, d.xF) / xs[sel] - 1)
            row = {"wall": name, "model": c, "rms_xF": np.sqrt(np.mean(dev**2)),
                   "max_xF": dev[np.argmax(abs(dev))]}
            for tt in (1.0, 2.0, 2.5, 3.0):
                row[f"dxF_{tt}"] = 100 * (np.interp(tt, d.t, d.xF) / np.interp(tt, ts, xs) - 1)
            row["dxF_3_if_mean"] = 100 * (d.xF_if_mean.iloc[-1] / np.interp(3, ts, xs) - 1)
            row["xF_3"] = d.xF.iloc[-1]
            row["dEfoam_3"] = 100 * (d.Ef.iloc[-1] / np.interp(3, en.time_ns, en.foam_energy_hJ) - 1)
            ew = np.interp(3, en.time_ns, en.gold_energy_hJ)
            row["dEw_3"] = 100 * (d.Ew.iloc[-1] / ew - 1) if ew > 0 else np.nan
            row["Ts_3"] = d.Ts.iloc[-1]
            row["mean_over_axis_2.5"] = np.interp(2.5, d.t, d.mean_over_axis)
            rows.append(row)
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    if dt != 0.01:
        return
    out = {"time_ns": res[jobs[0]].t}
    for w, name, _ in WALLS:
        for c in VERSIONS:
            for q in ("xF", "Ef", "Ew"):
                out[f"{q}_{name}_{c}"] = res[(w, c, dt)][q]
    pd.DataFrame(out).to_csv(OUT / "moment_loss_test.csv", index=False)

    import matplotlib.pyplot as plt
    from csv_helpers import save_figure_to_path
    with plt.rc_context({"font.family": "serif", "text.usetex": True, "font.size": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.labelsize": 10, "axes.linewidth": 0.8}):
        fig, axes = plt.subplots(2, len(WALLS), figsize=(2.5 * len(WALLS), 4.6), sharex=True, sharey="row", constrained_layout=True)
        for k, (w, name, col) in enumerate(WALLS):
            ts, xs, en = simulation(w)
            ax, bx = axes[0, k], axes[1, k]
            for v, ls, c, lab in (("present", ":", "r", "present model"), ("moment", "-.", "tab:green", "loss term"),
                                  ("moment+meanp", "-", "0.6", "+ average, $J_0^p$"),
                                  ("moment+meanp+Tw", "-", "b", "+ wall temperature")):
                d = res[(w, v, dt)]
                ax.plot(d.t, d.xF, ls, color=c, lw=1.2, label=lab)
                bx.plot(d.t, d.Ef, ls, color=c, lw=1.2)
            ax.plot(ts, xs, "k--", lw=1.4, label="2D simulation")
            bx.plot(en.time_ns, en.foam_energy_hJ, "k--", lw=1.4)
            ax.set_title(name); bx.set_xlabel(r"$t$ [ns]"); (ax.legend(fontsize=7, frameon=False) if k == 0 else None)
            ax.set_xlim(0, 3); ax.set_ylim(bottom=0); bx.set_ylim(bottom=0); ax.grid(alpha=.3); bx.grid(alpha=.3)
        axes[0, 0].set_ylabel(r"$x_F$ [mm]"); axes[1, 0].set_ylabel(r"foam energy [hJ]")
        save_figure_to_path(OUT / "moment_loss_test.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
