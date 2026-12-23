"""
Wall albedo measured inside the 2D diffusion simulation.

At the foam-wall interface the P1 (diffusion) radiation field splits into two one-way fluxes:

    J+ = c E / 4 + F_r / 2      (toward the wall)
    J- = c E / 4 - F_r / 2      (back from the wall)

with E = a T_R^4 and F_r = -D dE/dr the net radial flux into the wall. The local albedo is
a(z, t) = J- / J+, and the counterpart of the model's A(t) (albedo_model.compute_albedo_step,
same formula integrated over S = 2 pi R xF) is

    A_sim(t) = int_0^xF J- dz / int_0^xF J+ dz.

F_r is taken at the first r-face behind the foam node at r = R_foam, with the same face-averaged
D (kind_of_D_face) the solver uses, so it is the flux the solver actually moved into the wall.
Check: 2 pi r_face int F_r dz should match d/dt of the wall energy (compute_energy_gold).

Vacuum is not included: the outer boundary there is a Marshak condition with a 300 K bath, so
J- = c E_bath / 4 and A = 0 by construction.

No simulation is run here. Two sources of saved output are used:

  a(z) at the case snapshot times (SiO2: 1, 2, 2.5 ns; SiO2_low_energy: 5, 8, 11 ns), all sleeves:
      the temperature maps the pipeline already saved, Data_new/Back/<case>/2D_simulation/temperature_maps_gouraud/Tmap_<t>ns_<sleeve>.csv
      (material temperature Tm on the full grid). With only Tm saved, the flux is taken at the last
      foam face (r = R - dr_foam/2) instead of the 2 um face into the wall: there the Tm/T_R difference
      is negligible (checked on the Be run: |a_Tm - a_TR| <= 0.003), while across the 2 um wall face
      it is not. Same flux to within the half foam cell in between.
  A(t): full saved runs with T_R (see CASES[...]["full_runs"]), at the interface face. SiO2 has
      Gold and Be; no Copper run survives, so Copper's A(t) is only the three Tmap values (markers).
      SiO2_low_energy has all three.

Usage (from the repo root):
    .venv\\Scripts\\python.exe 2D_simulation\\simulation_2d_albedo.py                   (SiO2)
    .venv\\Scripts\\python.exe 2D_simulation\\simulation_2d_albedo.py SiO2_low_energy
    .venv\\Scripts\\python.exe 2D_simulation\\simulation_2d_albedo.py Ta2O5                (Gold and Be only)
"""

from pathlib import Path
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIF_RC = {"font.family": "serif", "mathtext.fontset": "dejavuserif"}
# LaTeX serif (Computer Modern), as in the paper's other figures; used for albedo_vs_time.png
LATEX_RC = {"font.family": "serif", "text.usetex": True, "font.size": 14, "axes.labelsize": 16}

# Case: first command-line argument (SiO2, SiO2_low_energy or Ta2O5), default SiO2. The model
# (model_main -> parameters) reads the case from PHYSICS_MATERIAL at import time, so set it first.
MATERIAL = os.environ.get("ALBEDO_MATERIAL") or (
    sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else "SiO2")
os.environ["PHYSICS_MATERIAL"] = MATERIAL

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
for p in (str(PROJECT_ROOT), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from csv_helpers import ensure_dir, save_figure_to_path, save_series_csv
from simulation_2d_core import K_per_Hev
import simulation_2d_pipeline as pipeline

RUN_NPZ = Path("2D") / "run_outputs.npz"  # relative to DATA_DIR

# Per case:
#   snapshot_times: Tmap times for a(z) (heatmap_times in simulation_2d_pipeline)
#   tmap_grid:      (Nz, Nr_foam) of the saved Tmap CSVs
#   full_runs:      saved full-field runs used for A(t). Every run_default_pipeline call overwrites
#                   <case>/2D/run_outputs.npz, so older sleeves are only in git history. Each one was
#                   identified by its final foam/wall energies against
#                   2D_simulation/energy_comparison/simulated_energy_vs_time_<wall>.csv.
#   model_power, model_lam_eff: as in the comparison.py function for the case (marshak_wall_loss).
CASES = {
    "SiO2": {
        "experiment": "Back",
        "snapshot_times": (1.0, 2.0, 2.5),
        "tmap_grid": (550, 550),
        # Be:   file on disk (Dec 2026, 550x550): 17.17 / 27.61 hJ at 3 ns, exact match
        # Gold: git e815a83 (2026-10-16, 450x450): 27.43 / 6.07 hJ vs 27.46 / 6.08 in the CSV
        # No Copper field run survives (e815a83 is the Gold run, not Copper): Copper gets only the
        # three Tmap snapshot values on A(t).
        "full_runs": {
            "Be": {"Nz": 550, "Nr_foam": 550},
            "Gold": {"git": "e815a83", "Nz": 450, "Nr_foam": 450},
        },
        # "model_power": {"Gold": 2.0, "Copper": 1.6, "Be": 1.1},
        "model_power": {"Gold": 10, "Copper": 10, "Be": 10},
        "model_lam_eff": True,
        "model_times": np.round(np.arange(0.05, 3.0001, 0.01), 4),
    },
    "SiO2_low_energy": {
        "experiment": "Back",
        "snapshot_times": (5.0, 8.0, 11.0),
        "tmap_grid": (320, 320),
        # all 320x320, final foam / wall energy (hJ) exact match with the CSVs:
        #   Copper: file on disk (git 0e162af), 8.529 / 2.795 at 14.994 ns
        #   Be:     git 16a126e, 8.389 / 4.511 at 14.999 ns
        #   Gold:   git 938aa92, 8.607 / 1.459 at 15.000 ns
        "full_runs": {
            "Copper": {"Nz": 320, "Nr_foam": 320},
            "Be": {"git": "16a126e", "Nz": 320, "Nr_foam": 320},
            "Gold": {"git": "938aa92", "Nz": 320, "Nr_foam": 320},
        },
        "model_power": {"Gold": 4.0, "Copper": 4.0, "Be": 4.0},
        "model_lam_eff": False,
        "model_times": np.round(np.arange(0.05, 15.0001, 0.02), 4),
    },
    "Ta2O5": {
        "experiment": "Back",
        "sleeves": ("Gold", "Be"),
        "snapshot_times": (1.0, 2.0, 2.5),
        "tmap_grid": (550, 550),
        # Be: file on disk (= git 43eef4d, 550x550), 6.866 / 14.106 hJ at 3 ns, exact match.
        # Gold: no full run matches the Gold CSV (9.559 / 3.990 hJ); the closest, git d3ada70
        # (150x150, May 2026), is 1-3% off and from older code. Gold gets the Tmap snapshots only.
        "full_runs": {
            "Be": {"Nz": 550, "Nr_foam": 550},
        },
        # comparison.compare_with_article_2_exp3_13a: Be marshak_wall_loss, lam_eff=True, power=1
        "model_power": {"Gold": 1.0, "Be": 10},
        "model_lam_eff": True,
        "model_times": np.round(np.arange(0.05, 3.0001, 0.01), 4),
    },
}
if MATERIAL not in CASES:
    raise SystemExit(f"Unknown case {MATERIAL!r}; choose one of {sorted(CASES)}")
CASE = CASES[MATERIAL]

EXPERIMENT = CASE["experiment"]
SLEEVES = CASE.get("sleeves", ("Gold", "Copper", "Be"))
SNAPSHOT_TIMES_NS = CASE["snapshot_times"]
TMAP_GRID = CASE["tmap_grid"]

DATA_DIR = PROJECT_ROOT / "Data_new" / EXPERIMENT / MATERIAL
ALBEDO_DATA_DIR = DATA_DIR / "2D_simulation" / "albedo"
TMAP_DIR = DATA_DIR / "2D_simulation" / "temperature_maps_gouraud"
ALBEDO_FIG_DIR = PROJECT_ROOT / "Figures_new" / EXPERIMENT / MATERIAL / "2D_simulation" / "albedo"

FULL_FIELD_RUNS = {sl: {**spec, "path": DATA_DIR / RUN_NPZ} for sl, spec in CASE["full_runs"].items()}
MODEL_POWER = CASE["model_power"]
MODEL_LAM_EFF = CASE["model_lam_eff"]
MODEL_TIMES_NS = CASE["model_times"]

SLEEVE_COLORS = {"Gold": "#c9a227", "Copper": "#b04a1f", "Be": "#3b6fb6"}
TIME_STYLES = ("-", "--", ":")

# Interface points where the incident radiation is below this fraction of its maximum along z
# (at the same time) are treated as cold: J+ and J- are both ~ c a (300 K)^4 / 4 there and their
# ratio says nothing about the wall.
COLD_FRACTION = 0.05


def compact_path(sleeve: str) -> Path:
    return ALBEDO_DATA_DIR / f"interface_fields_{sleeve}.npz"


# ---------------------------------------------------------------------------
# Simulation set-up
# ---------------------------------------------------------------------------
def make_sim(sleeve: str, Nz: int = TMAP_GRID[0], Nr_foam: int = TMAP_GRID[1]):
    """create_simulation for the case material with the given sleeve and grid.

    create_simulation reads the drive file from the module-level Material/Experiment of
    simulation_2d_pipeline (not from its `material` argument), so point those at the case first.
    """
    old = (pipeline.Material, pipeline.Experiment)
    pipeline.Material, pipeline.Experiment = MATERIAL, EXPERIMENT
    try:
        return pipeline.create_simulation(material=MATERIAL, coating_material=sleeve, Nz=Nz, Nr_foam=Nr_foam)
    finally:
        pipeline.Material, pipeline.Experiment = old


def interface_indices(sim):
    """(j_f, j_w): foam node at r = R_foam and the first wall node outside it."""
    if not sim.r_info.get("has_gold", True):
        raise ValueError("No wall block in this simulation (vacuum): the albedo is 0 by construction.")
    j_f = int(np.argmin(np.abs(sim.r - sim.R_foam)))
    if not np.isclose(sim.r[j_f], sim.R_foam):
        raise ValueError("Radial grid has no node at R_foam.")
    return j_f, j_f + 1


def save_compact(sim, sleeve, stored_t, stored_Um, stored_Tm, stored_TR, *, source=""):
    """Keep only the columns the albedo needs (axis, interface pair, outer node) plus the energy
    integrals. About 3 MB instead of ~90 MB for the full fields."""
    j_f, j_w = interface_indices(sim)
    cols = np.array([0, j_f, j_w, sim.Nr - 1])
    E_rad = sim.a * np.asarray(stored_TR, dtype=float) ** 4
    outer = sim.r >= sim.R_foam
    path = compact_path(sleeve)
    ensure_dir(path.parent)
    np.savez_compressed(
        path,
        stored_t=np.asarray(stored_t, dtype=float),
        cols=cols,
        r_cols=sim.r[cols],
        z=sim.z,
        Nz=sim.Nz,
        Nr_foam=sim.Nr_foam,
        Tm=np.asarray(stored_Tm, dtype=float)[:, :, cols],
        TR=np.asarray(stored_TR, dtype=float)[:, :, cols],
        E_wall_material=sim.compute_energy_gold(stored_Um),
        E_wall_radiation=sim._compute_energy_region(E_rad, mask_r=outer),
        E_foam_material=sim.compute_energy_foam(stored_Um),
        source=str(source),
    )
    return path


def compact_from_full_field(sleeve: str):
    """Build the compact file from an existing full-field run_outputs.npz (on disk or in git)."""
    spec = FULL_FIELD_RUNS[sleeve]
    sim = make_sim(sleeve, Nz=spec["Nz"], Nr_foam=spec["Nr_foam"])
    src = Path(spec["path"])
    if "git" in spec:
        rel = src.relative_to(PROJECT_ROOT).as_posix()
        blob = subprocess.run(["git", "show", f"{spec['git']}:{rel}"], cwd=PROJECT_ROOT,
                              capture_output=True, check=True).stdout
        d = np.load(io.BytesIO(blob))
        source = f"git {spec['git']}:{rel}"
    else:
        d = np.load(src)
        source = str(src.relative_to(PROJECT_ROOT).as_posix())
    if d["stored_Um"].shape[1:] != (sim.Nz, sim.Nr):
        raise ValueError(f"{source}: field shape {d['stored_Um'].shape[1:]} does not match grid {(sim.Nz, sim.Nr)}")
    return save_compact(sim, sleeve, d["stored_t"], d["stored_Um"], d["stored_Tm"], d["stored_TR"], source=source)


def load_compact(sleeve: str):
    path = compact_path(sleeve)
    if not path.exists():
        if sleeve in FULL_FIELD_RUNS:
            compact_from_full_field(sleeve)
        else:
            return None
    return dict(np.load(path))


def sim_for(sleeve: str, data):
    """The simulation object matching the grid the compact data was saved on."""
    return make_sim(sleeve, Nz=int(data.get("Nz", TMAP_GRID[0])), Nr_foam=int(data.get("Nr_foam", TMAP_GRID[1])))


# ---------------------------------------------------------------------------
# Albedo
# ---------------------------------------------------------------------------
def _D_at_cols(sim, T_K, cols):
    """D = c / (3 sigma) with sigma from the material maps at the given radial nodes (cgs, T in K)."""
    T_hev = np.asarray(T_K, dtype=float) / K_per_Hev
    g = sim.g_map[cols]
    alpha = sim.alpha_map[cols]
    lam = sim.lam_map[cols]
    rho = sim.rho_map[cols]
    inv_sigma = g * T_hev ** alpha * rho ** (-lam - 1.0)
    return sim.c * inv_sigma / 3.0


def _face_average(D1, D2, kind):
    if kind == "harmonic":
        return 2.0 * D1 * D2 / (D1 + D2 + 1e-30)
    if kind == "geometric":
        return np.sqrt(D1 * D2)
    return 0.5 * (D1 + D2)


def compute_wall_albedo(sim, data, *, cold_fraction=COLD_FRACTION):
    """Local and heated-length albedo from the compact interface data.

    Returns a dict with (Nt, Nz) arrays Jp, Jm, F_r, a_local (NaN where cold), and (Nt,) arrays
    xF (on-axis front), A_avg (= sum J- / sum J+ over z <= xF), P_wall (2 pi r_face int F_r dz, erg/s).
    """
    t = data["stored_t"]
    z = data["z"]
    cols = data["cols"]
    j_f, j_w = int(cols[1]), int(cols[2])
    Tm, TR = data["Tm"], data["TR"]  # (Nt, Nz, 4): axis, foam node at R, first wall node, outer node

    E_f = sim.a * TR[:, :, 1] ** 4
    E_w = sim.a * TR[:, :, 2] ** 4
    D_f = _D_at_cols(sim, Tm[:, :, 1], j_f)
    D_w = _D_at_cols(sim, Tm[:, :, 2], j_w)
    D_face = _face_average(D_f, D_w, sim.kind_of_D_face)
    dr = sim.r[j_w] - sim.r[j_f]
    r_face = 0.5 * (sim.r[j_f] + sim.r[j_w])

    F_r = -D_face * (E_w - E_f) / dr          # net flux into the wall, erg/cm^2/s
    E_int = 0.5 * (E_f + E_w)                 # E at the same face
    Jp = sim.c * E_int / 4.0 + F_r / 2.0
    Jm = sim.c * E_int / 4.0 - F_r / 2.0

    # z = 0 and z = Lz are boundary rows (Marshak drive / bath), not diffusion rows: at z = 0 the wall
    # node faces vacuum, so the r-flux there is not a wall-loss flux. Drop them.
    Jp[:, [0, -1]] = np.nan
    Jm[:, [0, -1]] = np.nan
    F_r[:, [0, -1]] = np.nan

    # Negative albedo is set to zero: J- < 0 means the diffusion flux into the wall is above c E / 2
    # (no flux limiter), i.e. the wall takes everything that reaches it. The model clips the same way
    # (AlbedoModel.compute_albedo_step / compute_albedo_profile).
    Jm = np.maximum(Jm, 0.0)
    a_local = Jm / Jp
    cold = Jp < cold_fraction * np.nanmax(Jp, axis=1, keepdims=True)
    a_local = np.where(cold, np.nan, a_local)

    # on-axis front, same rule as sim.compute_front_at_r(..., r_index=0, front_method="maxgrad")
    xF = z[np.argmax(np.abs(np.diff(Tm[:, :, 0], axis=1)), axis=1)]
    heated = (z[None, :] <= xF[:, None]) & np.isfinite(Jp)
    A_avg = np.array([
        np.trapezoid(np.where(h, m, 0.0), z) / np.trapezoid(np.where(h, p, 0.0), z) if h.sum() > 1 else np.nan
        for h, m, p in zip(heated, Jm, Jp)
    ])
    # unweighted mean of the local albedo over the heated, non-cold part (for reference)
    a_mean = np.array([np.nanmean(np.where(h, a, np.nan)) if np.any(h & ~np.isnan(a)) else np.nan
                       for h, a in zip(heated, a_local)])

    P_wall = 2.0 * np.pi * r_face * np.trapezoid(np.nan_to_num(F_r), z, axis=1)

    # Leak through the outer r boundary (marshak_wall, 300 K bath): F_out = c/2 (E_N - E_bath)
    E_out = sim.a * TR[:, :, 3] ** 4
    F_out = 0.5 * sim.c * (E_out - sim.E_right_bath())
    P_out = 2.0 * np.pi * sim.r[-1] * np.trapezoid(F_out[:, 1:-1], z[1:-1], axis=1)
    return {
        "t": t, "z": z, "Jp": Jp, "Jm": Jm, "F_r": F_r, "E_int": E_int, "a_local": a_local,
        "xF": xF, "A_avg": A_avg, "a_mean": a_mean, "P_wall": P_wall, "P_out": P_out,
    }


def albedo_vs_z_from_tmap(sleeve: str, t_ns: float, *, cold_fraction=COLD_FRACTION):
    """Local albedo a(z) at r = R from a saved temperature map (Tmap_<t>ns_<sleeve>.csv, Tm in HeV).

    The flux is taken at the last foam face, between the foam nodes j_f - 1 and j_f (r = R), with the
    solver's face-averaged D. Both nodes are foam, so no material jump across that face.
    """
    path = TMAP_DIR / f"Tmap_{t_ns:.1f}ns_{sleeve.lower()}.csv"
    sim = make_sim(sleeve)
    T_hev = pd.read_csv(path)["T_cell_HeV"].to_numpy().reshape(sim.Nz, sim.Nr)
    T_K = T_hev * K_per_Hev
    j_f, _ = interface_indices(sim)
    j0, j1 = j_f - 1, j_f

    E0 = sim.a * T_K[:, j0] ** 4
    E1 = sim.a * T_K[:, j1] ** 4
    D_face = _face_average(_D_at_cols(sim, T_K[:, j0], j0), _D_at_cols(sim, T_K[:, j1], j1), sim.kind_of_D_face)
    F_r = -D_face * (E1 - E0) / (sim.r[j1] - sim.r[j0])
    E_face = 0.5 * (E0 + E1)
    Jp = sim.c * E_face / 4.0 + F_r / 2.0
    Jm = sim.c * E_face / 4.0 - F_r / 2.0
    for arr in (Jp, Jm, F_r):
        arr[[0, -1]] = np.nan  # z boundary rows, see compute_wall_albedo

    a_raw = Jm / Jp
    Jm = np.maximum(Jm, 0.0)  # negative albedo -> 0, see compute_wall_albedo
    a_local = Jm / Jp
    a_local = np.where(Jp < cold_fraction * np.nanmax(Jp), np.nan, a_local)
    xF = sim.z[np.argmax(np.abs(np.diff(T_hev[:, 0])))]
    a_raw = np.where(np.isnan(a_local), np.nan, a_raw)
    # heated-length average, same definition as A_sim in compute_wall_albedo: int J- dz / int J+ dz, z <= xF
    heated = (sim.z <= xF) & np.isfinite(Jp)
    A_avg = np.trapezoid(np.where(heated, Jm, 0.0), sim.z) / np.trapezoid(np.where(heated, Jp, 0.0), sim.z)
    return {"z": sim.z, "a_local": a_local, "a_raw": a_raw, "A_avg": float(A_avg), "Jp": Jp, "Jm": Jm, "F_r": F_r,
            "T_face_eV": (E_face / sim.a) ** 0.25 / K_per_Hev * 100.0, "xF": xF, "source": path}


def energy_check(data, res):
    """Interface power vs (d/dt of the wall energy + leak through the outer boundary).
    Ratio ~1 means the face flux is the energy the wall actually took. Not counted: the wall's
    own z = 0 face, which radiates to vacuum."""
    t = data["stored_t"]
    E_wall = data["E_wall_material"] + data["E_wall_radiation"]
    dEdt = np.gradient(E_wall, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = res["P_wall"] / (dEdt + res["P_out"])
    return dEdt, ratio


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _nearest_index(t, t_ns):
    return int(np.argmin(np.abs(t * 1e9 - t_ns)))


def model_albedo_profiles(sleeve: str, times_ns=SNAPSHOT_TIMES_NS):
    """The model's local albedo a(z) (bessel_data[t]['albedo_array']) at the given times.

    Settings as in comparison.Back_SiO2. albedo_array is defined up to the front at the wall,
    z_F_at_rcm (beyond it the model has no wall loss and returns 1), so it is cut there.
    """
    import csv_helpers

    # parameters.py restyles matplotlib globally at import (LaTeX, font sizes); keep our style
    with matplotlib.rc_context():
        import model_main
        import parameters

    if parameters.Material != MATERIAL:
        raise RuntimeError(f"parameters was imported for {parameters.Material}, not {MATERIAL}")
    # model_main saves lambda_eff_vs_time.png into Figures_new when lam_eff=True; don't overwrite it here
    saved = csv_helpers.save_figure
    csv_helpers.save_figure = lambda *a, **k: None
    try:
        out = model_main.analytic_wave_front_dispatch(
            MODEL_TIMES_NS, use_seconds=True, mode="marshak_wall_loss", vary_rho=False,
            wall_material=sleeve, lam_eff=MODEL_LAM_EFF, power=MODEL_POWER[sleeve],
        )
    finally:
        csv_helpers.save_figure = saved
        plt.close("all")

    bessel_data = out[5]
    keys = [k for k in bessel_data if not isinstance(k, str)]
    profiles = {}
    for t_ns in times_ns:
        snap = bessel_data[min(keys, key=lambda q: abs(q - t_ns))]
        zg = np.asarray(snap["z_grid"], dtype=float)
        a = np.clip(np.asarray(snap["albedo_array"], dtype=float), 0.0, 1.0)
        a[zg > snap["z_F_at_rcm"]] = np.nan
        # a = 1 exactly where the model's wall has not been exposed yet (t < t_heat(z): no wall loss,
        # F_out = F_in). Not an albedo measurement; hidden like the simulation's cold cells.
        a[a >= 1.0 - 1e-9] = np.nan
        profiles[t_ns] = {"z": zg, "a_local": a, "zF_wall": float(snap["z_F_at_rcm"]),
                          "avg_albedo": float(snap["avg_albedo"]), "albedo_used": float(snap["albedo"])}

    # A(t): avg_albedo is the model's heated-length albedo at each step (albedo_model.compute_albedo_profile,
    # Henyey-weighted mean of albedo_array up to the front at the wall); 'albedo' is the value the
    # eigenvalue step used (the previous step's avg_albedo).
    t_keys = np.array(sorted(keys), dtype=float)
    series = {
        "t_ns": t_keys,
        "avg_albedo": np.array([bessel_data[k]["avg_albedo"] for k in sorted(keys)], dtype=float),
        "albedo_used": np.array([bessel_data[k]["albedo"] for k in sorted(keys)], dtype=float),
    }
    return profiles, series


def _albedo_ylim(ax, arrays=None):
    ax.set_ylim(0.0, 1.02)


MODEL_SMOOTH_SPAN = 5  # points in the LOESS window, same as comparison.plot_albedo_z0_vs_time


def _loess_smooth(x_vals, y_vals, span=MODEL_SMOOTH_SPAN):
    """Local linear smoother with tricube weights (copied from comparison.plot_albedo_z0_vs_time)."""
    x_vals = np.asarray(x_vals, dtype=float)
    y_vals = np.asarray(y_vals, dtype=float)
    n = x_vals.size
    if n == 0:
        return y_vals
    span = int(max(3, min(span, n)))
    y_smooth = np.full(n, np.nan, dtype=float)
    for i in range(n):
        left = max(0, i - span // 2)
        right = min(n, left + span)
        left = max(0, right - span)
        xw, yw = x_vals[left:right], y_vals[left:right]
        valid = np.isfinite(yw)
        if np.count_nonzero(valid) < 2:
            y_smooth[i] = y_vals[i] if np.isfinite(y_vals[i]) else 0.0
            continue
        xw, yw = xw[valid], yw[valid]
        d = np.abs(xw - x_vals[i])
        dmax = np.max(d)
        if dmax <= 0:
            y_smooth[i] = np.mean(yw)
            continue
        w = (1.0 - (d / dmax) ** 3) ** 3
        X = np.column_stack((np.ones_like(xw), xw))
        beta, *_ = np.linalg.lstsq(X * w[:, None], yw * w, rcond=None)
        y_smooth[i] = beta[0] + beta[1] * x_vals[i]
    return y_smooth


def make_outputs(sleeves=SLEEVES):
    plt.rcParams.update(SERIF_RC)
    ensure_dir(ALBEDO_FIG_DIR)
    ensure_dir(ALBEDO_DATA_DIR)
    results = {}
    for sleeve in sleeves:
        data = load_compact(sleeve)
        if data is None:
            print(f"{sleeve}: no saved full run, so no A(t)")
            continue
        sim = sim_for(sleeve, data)
        res = compute_wall_albedo(sim, data)
        dEdt, ratio = energy_check(data, res)
        results[sleeve] = res

        t_ns = res["t"] * 1e9
        save_series_csv(ALBEDO_DATA_DIR / f"albedo_vs_time_{sleeve}.csv", {
            "time_ns": t_ns,
            "A_sim": res["A_avg"],
            "a_mean_heated": res["a_mean"],
            "xF_axis_cm": res["xF"],
            "P_interface_erg_s": res["P_wall"],
            "dE_wall_dt_erg_s": dEdt,
            "P_outer_leak_erg_s": res["P_out"],
            "P_interface_over_dEdt_plus_leak": ratio,
        })
        late = t_ns > 0.5
        report_t = (*SNAPSHOT_TIMES_NS, round(float(t_ns[-1]), 1))
        print(f"{sleeve}: A_sim({', '.join(f'{x:g}' for x in report_t)} ns) = "
              + ", ".join(f"{res['A_avg'][_nearest_index(res['t'], s)]:.3f}" for s in report_t)
              + f"; leak/P_interface at {SNAPSHOT_TIMES_NS[-1]:g} ns: {res['P_out'][_nearest_index(res['t'], SNAPSHOT_TIMES_NS[-1])] / res['P_wall'][_nearest_index(res['t'], SNAPSHOT_TIMES_NS[-1])]:.2f}"
              + f"; P_interface / (dE_wall/dt + leak) for t>0.5 ns: median {np.nanmedian(ratio[late]):.3f},"
              f" range {np.nanmin(ratio[late]):.3f}-{np.nanmax(ratio[late]):.3f}")

    # Model, once per sleeve: a(z) profiles for figure 2 and A(t) for figure 1
    model, model_series = {}, {}
    for sleeve in sleeves:
        model[sleeve], model_series[sleeve] = model_albedo_profiles(sleeve)
        ms = model_series[sleeve]
        ms["avg_albedo_smooth"] = _loess_smooth(ms["t_ns"], ms["avg_albedo"])
        save_series_csv(ALBEDO_DATA_DIR / f"model_albedo_vs_time_{sleeve}.csv", {
            "time_ns": ms["t_ns"], "avg_albedo": ms["avg_albedo"], "avg_albedo_smooth": ms["avg_albedo_smooth"],
            "albedo_used_in_eps": ms["albedo_used"],
        })
        for t_snap, mp in model[sleeve].items():
            save_series_csv(ALBEDO_DATA_DIR / f"model_albedo_vs_z_{sleeve}_t{t_snap:.1f}ns.csv", {
                "z_cm": mp["z"], "a_local_model": mp["a_local"],
            })

    # Local albedo vs z from the saved temperature maps (all sleeves, 3 snapshot times)
    profiles = {}
    for sleeve in sleeves:
        profiles[sleeve] = {}
        for t_snap in SNAPSHOT_TIMES_NS:
            prof = albedo_vs_z_from_tmap(sleeve, t_snap)
            profiles[sleeve][t_snap] = prof
            save_series_csv(ALBEDO_DATA_DIR / f"albedo_vs_z_{sleeve}_t{t_snap:.1f}ns.csv", {
                "z_cm": prof["z"],
                "a_local": prof["a_local"],
                "a_local_unclipped": prof["a_raw"],
                "J_plus": prof["Jp"],
                "J_minus": prof["Jm"],
                "F_r": prof["F_r"],
                "T_face_eV": prof["T_face_eV"],
            })
            # cross-check against the interface-face value from the full run, where one exists for the
            # run on the same grid (e.g. SiO2 Be: the saved full run and the Tmaps are the same 550x550 run)
            if sleeve in results and results[sleeve]["a_local"].shape[1] == prof["a_local"].size:
                k = _nearest_index(results[sleeve]["t"], t_snap)
                d = np.abs(prof["a_local"] - results[sleeve]["a_local"][k])
                print(f"  {sleeve} {t_snap} ns: Tmap (foam face) vs full run (wall face): "
                      f"median |da| {np.nanmedian(d):.3f}, max {np.nanmax(d):.3f}")

    for sleeve in sleeves:
        print(f"{sleeve} model avg_albedo at " + ", ".join(
            f"{t:g} ns: {mp['avg_albedo']:.3f}" for t, mp in model[sleeve].items()))

    # Figure 1: heated-length albedo vs time, simulation (solid) and model (dashed). Sleeves without a
    # saved full run (Copper) get only the three Tmap snapshot values as markers.
    with plt.rc_context(LATEX_RC):
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for sleeve in sleeves:
            color = SLEEVE_COLORS.get(sleeve)
            if sleeve in results:
                res = results[sleeve]
                ax.plot(res["t"] * 1e9, res["A_avg"], color=color, lw=2, label=f"{sleeve}, simulation")
            else:
                ts = list(profiles[sleeve])
                ax.plot(ts, [profiles[sleeve][t]["A_avg"] for t in ts], ls="none", marker="o", ms=7,
                        color=color, label=f"{sleeve}, simulation (snapshots)")
            ms = model_series[sleeve]
            # model: raw avg_albedo faint and thin, LOESS-smoothed curve on top (as in plot_albedo_z0_vs_time)
            ax.plot(ms["t_ns"], ms["avg_albedo"], color=color, lw=1.0, ls="-", alpha=0.35)
            ax.plot(ms["t_ns"], ms["avg_albedo_smooth"], color=color, lw=2, ls="--",
                    label=f"{sleeve}, model")
        ax.set_xlabel(r"$t$ [ns]")
        ax.set_ylabel("Average albedo [a.u]")
        _albedo_ylim(ax)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=1.2)
        ax.set_xlim(0.5, 3.0)
        fig.tight_layout()
        save_figure_to_path(ALBEDO_FIG_DIR / "albedo_vs_time.png", dpi=200)
        plt.close(fig)

    # Figure 2: a(z), all sleeves side by side; then one figure per sleeve
    n = len(profiles)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.2), sharey=True, squeeze=False)
    for ax, (sleeve, by_t) in zip(axes[0], profiles.items()):
        _draw_az_panel(ax, sleeve, by_t, model[sleeve], box_fontsize=7.2)
    save_series_csv(ALBEDO_DATA_DIR / "albedo_averages_at_snapshots.csv", {
        "sleeve": [sl for sl in profiles for _ in profiles[sl]],
        "time_ns": [t for sl in profiles for t in profiles[sl]],
        "A_sim_heated_length": [profiles[sl][t]["A_avg"] for sl in profiles for t in profiles[sl]],
        "A_model_avg_albedo": [model[sl][t]["avg_albedo"] for sl in profiles for t in profiles[sl]],
        "a_sim_plain_mean": [_plain_mean(profiles[sl][t]) for sl in profiles for t in profiles[sl]],
        "a_model_plain_mean": [_plain_mean(model[sl][t]) for sl in profiles for t in profiles[sl]],
    })
    axes[0][0].set_ylabel(r"local albedo $a(z)=J_-/J_+$ at $r=R$")
    fig.legend(handles=_az_legend_handles(SLEEVES[0]), loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_figure_to_path(ALBEDO_FIG_DIR / "albedo_vs_z.png", dpi=200)
    plt.close(fig)

    for sleeve, by_t in profiles.items():
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        _draw_az_panel(ax, sleeve, by_t, model[sleeve])
        ax.set_title(f"{MATERIAL}, {sleeve} sleeve: local wall albedo (model n = {MODEL_POWER[sleeve]:g})",
                     fontsize=11)
        ax.set_ylabel(r"local albedo $a(z)=J_-/J_+$ at $r=R$")
        fig.legend(handles=_az_legend_handles(sleeve), loc="lower center", ncol=5, fontsize=8.5, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save_figure_to_path(ALBEDO_FIG_DIR / f"albedo_vs_z_{sleeve}.png", dpi=200)
        plt.close(fig)
    print(f"Figures in {ALBEDO_FIG_DIR}")
    return results


def _plain_mean(prof):
    """Unweighted z-average of a plotted a(z) curve: trapezoid integral over the drawn (finite) points
    divided by the length they span. Clipped zeros inside that span count."""
    z, a = np.asarray(prof["z"], dtype=float), np.asarray(prof["a_local"], dtype=float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return float("nan")
    i0, i1 = np.flatnonzero(ok)[[0, -1]]
    zs, as_ = z[i0:i1 + 1], np.nan_to_num(a[i0:i1 + 1], nan=0.0)
    return float(np.trapezoid(as_, zs) / (zs[-1] - zs[0]))


def _draw_az_panel(ax, sleeve, by_t, model_by_t, box_fontsize=8.5):
    """a(z) at the snapshot times: simulation in the sleeve colour, model in black, plus the averages box."""
    for (t_snap, prof), ls in zip(by_t.items(), TIME_STYLES):
        ax.plot(prof["z"] * 10, prof["a_local"], ls=ls, lw=2, color=SLEEVE_COLORS.get(sleeve))
        mp = model_by_t[t_snap]
        ax.plot(mp["z"] * 10, mp["a_local"], ls=ls, lw=1.5, color="k")
    ax.set_title(f"{sleeve} (model n = {MODEL_POWER[sleeve]:g})")
    ax.set_xlabel("z [mm]")
    ax.grid(alpha=0.3)
    _albedo_ylim(ax)
    # weighted: simulation int J- / int J+ up to x_F, model avg_albedo (Henyey-weighted)
    # plain: z-average of the plotted curve over the z range where it is drawn
    lines = [r"sim/model: weighted $\bar{A}$ | plain $\langle a \rangle$"]
    lines += [f"{t_snap:g} ns: {prof['A_avg']:.2f}/{model_by_t[t_snap]['avg_albedo']:.2f}"
              f" | {_plain_mean(prof):.2f}/{_plain_mean(model_by_t[t_snap]):.2f}"
              for t_snap, prof in by_t.items()]
    upper = sleeve == "Be"  # Be curves fill the lower part of the panel
    ax.text(0.97 if upper else 0.41, 0.97 if upper else 0.12, "\n".join(lines), transform=ax.transAxes,
            ha="right" if upper else "left", va="top" if upper else "bottom", family="serif",
            fontsize=box_fontsize, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))


def _az_legend_handles(sim_color_sleeve):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="0.4", lw=2, ls=ls, label=f"{t:g} ns")
               for t, ls in zip(SNAPSHOT_TIMES_NS, TIME_STYLES)]
    handles += [Line2D([], [], color=SLEEVE_COLORS[sim_color_sleeve], lw=2, label="simulation"),
                Line2D([], [], color="k", lw=1.5, label="model (albedo_array)")]
    return handles


if __name__ == "__main__":
    make_outputs()
