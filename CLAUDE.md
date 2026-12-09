# CLAUDE.md

Research code for **radiation heat waves (Marshak waves) in low-density foams inside cylindrical tubes**: a semi-analytic "1.5D" self-similar wavefront model (Marshak boundary, wall energy loss, wall ablation, 2D front curvature), checked against 1D/2D radiation-diffusion simulations and published experiments. The accompanying paper lives in the sibling repo `Project_1_article_overleaf`; extra notes are in `Project_1_docs`.

Plain Python scripts, not an installable package. Run everything **from the repo root** with the local venv (Python 3.13, numpy, scipy, pandas, matplotlib, tqdm). There is no requirements file.

```powershell
.venv\Scripts\python.exe comparison.py                     # main analytic-vs-article comparison for the active material
.venv\Scripts\python.exe radiation_flux.py                 # detector flux + flux-curvature analysis
.venv\Scripts\python.exe 1D_simulation\run_1D_simulation.py
.venv\Scripts\python.exe 2D_simulation\run_2D_simulation.py
.venv\Scripts\python.exe -m unittest discover -s tests     # 21 tests, under 30 s
```

At the time of writing, 1 test fails: `test_sio2_plot_uses_recomputed_overlay_with_requested_options` in `tests/test_post_breakout_profiles.py`. There is no pytest, so use unittest.

## Selecting the case: `parameters.py`

`parameters.py` is the global configuration. Almost every module runs `from parameters import *`.
- **Material** comes from the env var `PHYSICS_MATERIAL` (default `"C8H7Cl"`). Each `if Material == ...` block sets `Experiment`, the opacity and EOS fit parameters (`f, g, alpha, beta, lambda_param, mu`), `rho`, `R_cm`, `L`, and the drive `t_array_TD`/`T_array_TD`. The valid names are listed in the comment beside `Material`, plus the `SiO2_gold*`/`SiO2_copper` variants.
- Wall-material fits (`*_gold`, `*_be`, `*_copper`), the grids (`z`, `r_grid`), time stepping, and `get_TD(...)` (drive temperature in HeV) are also defined here.
- Importing it sets `matplotlib.use('Agg')` and **`text.usetex=True`**, so plotting needs a working LaTeX install. `plt.show()` does nothing; figures only reach disk.
- Because this happens at import time, `Material` must be set **before** the first `import parameters`. Comparison scripts do this with `os.environ["PHYSICS_MATERIAL"] = ...` or by assigning `parameters.Material` and `parameters.Experiment` directly before importing other modules.
- Units: CGS internally, with temperatures in HeV (`Hev`, `a_hev`). Times are usually passed in ns and converted to seconds inside (`use_seconds=True`).

## Analytic model (root directory)

Entry point: `model_main.analytic_wave_front_dispatch(times_to_store, mode=..., wall_material=..., vary_rho=..., lam_eff=..., power=..., g_gold_scale=...)`.
- Modes: `no_marshak`, `marshak`, `marshak_wall_loss`, `marshak_ablation`, `marshak_fluence`.
- `no_marshak` returns just `xF`. The Marshak modes return `(xF, Ts, E, Ew, data_of_R, bessel_data)`. Use `csv_helpers.extract_front_positions` to get `xF` from either form.
- `analytical_wavefront_solver.py` is a thin facade. It is wired lazily by `_get_default_solver()` in `model_main.py`.
- The real numerics are in `model_main._marshak_appendixA_march` (the per-step implicit solve for `H`, via Brent's method). It is supported by:
  - `wavefront_helpers.py`
  - `wall_loss_model.py` (Gold, Copper, Be, Vacuum walls)
  - `ablation_model.py` (reads `Data_new/u_tilda/`)
  - `albedo_model.py`
  - `eigen_bessel_solver.py` (radial J0 eigenmodes used for the 2D front shape)
- `shape_2D_analytical_model.py` builds 2D front shapes and temperature heatmaps from `bessel_data`.
- `radiation_flux.py` computes detector flux, flux curvature and T⁴ maps (using Henyey or first-order HR profiles).
- `comparison.py` holds one function per experiment (`Back_SiO2`, `compare_with_article_2_exp*`, `compare_with_french_*`). `compare_for_material()` picks the function for the active material, and `__main__` toggles between functions by commenting lines in and out.
- `plot_helpers.py` holds the standard plotting wrappers. `colormaps.py` holds custom colormaps.
- The detailed call-flow docs are in `docs/` (`CODE_FLOW_OVERVIEW.md`, `MODE_FLOW_STEPS.md`, `COMPARISON_FLOW.md`) and in `2D_simulation/2D_SIMULATION_FLOW.md`. Read these before changing the solver or the comparison flow.

## Simulations and other subprojects

- `1D_simulation/`: a 1D gray diffusion code, split into `simulation.py` (physics) and `simulation_1d_pipeline.py`, with `run_1D_simulation.py` as the entry point.
- `2D_simulation/`: the r–z implicit diffusion code (`SelfSimilarDiffusion2D`) with a foam core and a coating (wall) layer.
  - `simulation_2d_core.py` holds the physics, `simulation_2d_pipeline.py` the orchestration, `simulation_2d_plots.py` the plotting.
  - `run_default_pipeline(material=..., coating_material="Gold"|"Copper"|"Be", gold_g_scale=...)` runs a case.
  - Runs are slow: dt is about 5e-15 s with adaptive steps.
  - The default linear solver factorizes only the heated cells and checks every step; `linear_solver="reference"` is the original full `spsolve`, kept for cross-checking (see `2D_simulation/2D_SIMULATION_FLOW.md`).
- Scripts in `1D_simulation/`, `2D_simulation/` and `Comparisons/` add the project root to `sys.path` themselves, so they can be run from anywhere.
- `Comparisons/<Experiment>/<Material>/`: standalone scripts that overlay simulation CSVs, analytic CSVs and article data for the paper figures.
- `GrayHR/`: a self-contained Gray Hammer–Rosen solver package. It has **its own `parameters.py`** and imports its modules as top-level names, so it only works when run from inside `GrayHR/`. It name-clashes with the root `parameters.py`.
- One-off and legacy scripts: `2D_model_initial_code.py`, `compare_*.py`, `verify_fluence_model.py`, `extarcting points of a graph.py` (digitizing plots), `image_proccesing/`, `inflection_points/`.

## Data and figure layout

- Inputs and outputs live in `Data_new/<Experiment>/<Material>/`. Its subfolders:
  - `article/{Temperatures,fronts,energies,radius}`: digitized experimental data. Use the `csv_helpers.article_*_path` helpers to build these paths.
  - `1.5 model`, `2D_shape`, `1D_simulation`, `2D`, `2D_simulation*`: generated outputs.
- Figures go to `Figures_new/<Experiment>/<Material>/`, saved through `csv_helpers.save_figure(name, model1_5=..., model2_D=...)` or `save_figure_to_path`.
  - These helpers write to a temp file and then `os.replace` it into place, which avoids Windows errors when the PNG is open in a viewer. Keep using them instead of calling `plt.savefig` directly.
- Generated CSVs and PNGs are committed to git, so runs show up as large diffs in `Data_new/` and `Figures_new/`.
- Experiment folders are named after the paper's lead author:
  - Back (SiO2, Ta2O5)
  - Massen
  - Xu
  - Moore
  - Keiter
  - Ji-Yan (C8H8)
  - French / French2022 (gold and copper walls)

## Conventions

- Variable names follow the paper's notation: `xF` is the front position, `Ts` the surface temperature, `TD` the drive temperature, `H = Ts^(4+alpha)`, `lam_eff` the effective-lambda geometry correction, and `g_gold_scale` the wall opacity scaling.
- Comments and spelling are informal. Some names are spelled the way they appear in the code: `cupper` (copper), `heyney` (Henyey), `u_tilda`.
- When adding a new material, add a block in `parameters.py`, a time range in `comparison.compare_for_material()` and in `radiation_flux.__main__`, and its data under `Data_new/<Experiment>/<Material>/article/`.
