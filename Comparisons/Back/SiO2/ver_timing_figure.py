"""Paper figure fig:ver_timing (PRR, "On-axis timing for four lateral boundaries").

Back SiO2 target with Au, Cu, Be and vacuum boundaries, model (solid) against the 2D diffusion
simulation (dashed):
    (a) on-axis front position x_F(t)
    (b) energy absorbed by the wall E_w(t). Vacuum absorbs nothing, so it is only in (a).
The lower strips show the relative difference (model - simulation) / simulation.

The model is run here with the physics of the simulation: marshak_wall_loss (no ablation) and
lam_eff=False, with the Henyey wall-temperature profile. It does not use the CSVs written by
comparison.Back_SiO2, which have lam_eff=True.

Run: .venv\\Scripts\\python.exe Comparisons\\Back\\SiO2\\ver_timing_figure.py
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["PHYSICS_MATERIAL"] = "SiO2"  # must be set before parameters is imported

import parameters

# Henyey wall-temperature profile, as in the paper. model_main copies this switch when it is imported,
# so set it here; the figure then does not depend on the value left in parameters.py.
parameters.Flattop_condition =False

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from csv_helpers import save_figure_to_path, save_series_csv
from model_main import analytic_wave_front_dispatch

SIM_DIR = PROJECT_ROOT / "Data_new" / "Back" / "SiO2" / "2D_simulation"
OUT_DIR = Path(__file__).resolve().parent
T_END_NS = 3.0            # end of the simulation data
MODEL_TIMES_NS = np.round(np.arange(0.01, T_END_NS + 1e-9, 0.01), 4)
STRIP_START_NS = 0.3      # relative differences are shown from here; earlier x_F and E_w are close to 0

# name used by the model, label, colour (same colours as the front-surface figure)
WALLS = [("Gold", "Au", "red"), ("Copper", "Cu", "orange"), ("Be", "Be", "cyan"), ("Vacuum", "vacuum", "gray")]

STYLE = {
    "font.family": "serif", "text.usetex": True, "font.size": 10, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9, "axes.linewidth": 1.0,
    "axes.grid": False, "lines.linewidth": 1.6,
}


def load_simulation(wall):
    front = pd.read_csv(SIM_DIR / "front_vs_time" / f"front_position_vs_time_{wall}_r0.csv")
    energy = pd.read_csv(SIM_DIR / "energy_comparison" / f"simulated_energy_vs_time_{wall.lower()}.csv")
    return {
        "t_front": front["time_ns"].to_numpy(float), "xF_mm": front["front_position_mm"].to_numpy(float),
        "t_energy": energy["time_ns"].to_numpy(float), "Ew_hJ": energy["gold_energy_hJ"].to_numpy(float),
    }


def run_model(wall):
    xF_cm, _, _, Ew_hJ, _, _ = analytic_wave_front_dispatch(
        MODEL_TIMES_NS, use_seconds=True, mode="marshak_wall_loss", vary_rho=False,
        wall_material=wall, lam_eff=False,
    )
    return {"xF_mm": 10.0 * np.asarray(xF_cm, float), "Ew_hJ": np.asarray(Ew_hJ, float)}


def relative_difference(t_sim, y_sim, y_model):
    """(model - simulation) / simulation in percent, at the simulation times inside the strip."""
    keep = (t_sim >= STRIP_START_NS) & (t_sim <= T_END_NS + 1e-6)
    y_ref = y_sim[keep]
    return t_sim[keep], 100.0 * (np.interp(t_sim[keep], MODEL_TIMES_NS, y_model) - y_ref) / y_ref


def main():
    simulation = {wall: load_simulation(wall) for wall, _, _ in WALLS}
    model = {wall: run_model(wall) for wall, _, _ in WALLS}

    columns = {"time_ns": MODEL_TIMES_NS}
    for wall, _, _ in WALLS:
        columns[f"xF_mm_{wall}"] = model[wall]["xF_mm"]
        columns[f"Ew_hJ_{wall}"] = model[wall]["Ew_hJ"]
    save_series_csv(OUT_DIR / "ver_timing_model.csv", columns)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08, "wspace": 0.27})
        panels = [
            (axes[:, 0], "t_front", "xF_mm", r"$x_F$ [mm]", "(a)", WALLS),
            (axes[:, 1], "t_energy", "Ew_hJ", r"$E_w$ [hJ]", "(b)", WALLS[:3]),
        ]
        for (ax, strip), t_key, y_key, ylabel, tag, walls in panels:
            for wall, label, color in walls:
                t_sim, y_sim = simulation[wall][t_key], simulation[wall][y_key]
                ax.plot(MODEL_TIMES_NS, model[wall][y_key], color=color, ls="-")
                ax.plot(t_sim, y_sim, color=color, ls="--")
                t_rel, rel = relative_difference(t_sim, y_sim, model[wall][y_key])
                strip.plot(t_rel, rel, color=color, ls="-", lw=1.2)
                worst = int(np.argmax(np.abs(rel)))
                print(f"{tag} {label}: largest {rel[worst]:+.1f}% at {t_rel[worst]:.2f} ns, "
                      f"rms {np.sqrt(np.mean(rel ** 2)):.1f}%, at "
                      + ", ".join(f"{t:g} ns {np.interp(t, t_rel, rel):+.1f}%" for t in (1, 2, 2.5, 3)))
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            ax.text(0.03, 0.95, tag, transform=ax.transAxes, ha="left", va="top")
            strip.axhline(0, color="black", lw=0.8)
            strip.set_ylabel(r"diff. [\%]")
            strip.set_xlabel(r"$t$ [ns]")
            strip.set_xlim(0, T_END_NS)
            for a in (ax, strip):
                a.grid(alpha=0.3)
        axes[0, 0].legend(handles=[Line2D([], [], color=c, label=lab) for _, lab, c in WALLS],
                          loc="lower right", frameon=False)
        axes[0, 1].legend(handles=[Line2D([], [], color="black", ls="--", label="simulation"),
                                   Line2D([], [], color="black", ls="-", label="model")],
                          loc="upper left", bbox_to_anchor=(0.09, 1.0), frameon=False)
        fig.align_ylabels(axes[:, 0])
        fig.align_ylabels(axes[:, 1])
        save_figure_to_path(OUT_DIR / "ver_timing.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved {OUT_DIR / 'ver_timing.png'}")


if __name__ == "__main__":
    main()
