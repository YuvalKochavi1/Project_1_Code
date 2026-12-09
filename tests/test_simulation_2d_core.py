import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1] / "2D_simulation"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import simulation_2d_core as core

# Produced by the original full-system spsolve implementation (see build_sim / run_case).
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "simulation_2d_golden.npz"
CASES = ("Gold", "Vacuum")
FIELDS = ("stored_t", "stored_Um", "stored_Tm", "stored_TR")

FOAM = {"f": 8.77e13, "g": 1 / 9175, "alpha": 3.53, "beta_exp": 1.1, "lambda_param": 0.75, "mu": 0.09, "rho": 0.05}
GOLD = {"f": 3.4e13, "g": 1 / 7200, "alpha": 1.5, "beta_exp": 1.6, "lambda_param": 0.2, "mu": 0.14, "rho": 19.32}
BE = {"f": 8.81e13, "g": 1 / 402.8, "alpha": 4.893, "beta_exp": 1.0902, "lambda_param": 0.6726, "mu": 0.0701, "rho": 1.85}


def build_sim(outer_material, **solver_kwargs):
    """Small foam cylinder with a ramped drive; the front crosses part of the domain."""
    with contextlib.redirect_stdout(io.StringIO()):
        return core.SelfSimilarDiffusion2D(
            Lz=0.012,
            gold_width=25e-4 if outer_material == "Gold" else 0.0,
            R_foam=0.006,
            Nz=30,
            Nr_foam=14,
            dt_init=5e-15,
            t_final=1.0e-11,
            foam_params=FOAM,
            gold_params=GOLD,
            be_params=BE,
            outer_material=outer_material,
            t_drive_ns=np.array([0.0, 0.002, 0.005, 1.0]),
            T_drive_eV=np.array([60.0, 110.0, 150.0, 150.0]),
            **solver_kwargs,
        )


def run_case(sim):
    quiet_bar = lambda *args, **kwargs: core.tqdm.std.tqdm(*args, **{**kwargs, "disable": True})
    with patch.object(core.tqdm, "tqdm", quiet_bar):
        out = sim.run(
            sim.t_final * np.array([0.5, 1.0]),
            dtfac=0.05,
            dtmin=5e-15,
            dtmax=2e-12,
            bc_r_outer="marshak_wall",
            marshak_boundary=True,
        )
    return dict(zip(FIELDS, out))


class Simulation2DSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURE_PATH) as data:
            cls.golden = {key: data[key] for key in data.files}

    def assert_fields_close(self, result, expected, rtol):
        for field in FIELDS:
            np.testing.assert_allclose(result[field], expected[field], rtol=rtol, atol=0.0, err_msg=field)

    def test_default_solver_reproduces_original_results(self):
        for case in CASES:
            with self.subTest(outer_material=case):
                sim = build_sim(case)
                result = run_case(sim)
                expected = {field: self.golden[f"{case}_{field}"] for field in FIELDS}
                self.assert_fields_close(result, expected, rtol=1e-9)
                # The front is part-way through the foam, so both hot and cold cells are covered.
                heated = result["stored_Tm"][-1][:, 0] > 100 * sim.T0
                self.assertTrue(heated[:3].all() and not heated[-5:].any())
                stats = sim.solver_stats
                self.assertEqual(stats["fallbacks"], 0)
                self.assertLess(stats["active_rows"], 0.8 * stats["total_rows"])

    def test_reference_solver_matches_fixture_and_fast_path_without_active_set(self):
        expected = {field: self.golden[f"Gold_{field}"] for field in FIELDS}
        for kwargs in ({"linear_solver": "reference"}, {"active_set": False}):
            with self.subTest(**kwargs):
                self.assert_fields_close(run_case(build_sim("Gold", **kwargs)), expected, rtol=1e-9)

    def test_other_boundary_conditions_match_reference_solver(self):
        for bc_r_outer, marshak_boundary in (("dirichlet_bath", False), ("neumann0", True)):
            with self.subTest(bc_r_outer=bc_r_outer, marshak_boundary=marshak_boundary):
                fields = []
                for solver in ("reference", "direct"):
                    sim = build_sim("Gold", linear_solver=solver)
                    t, dt = 0.0, 5e-15
                    for _ in range(60):
                        sim.implicit_step(t=t, dt_local=dt, bc_r_outer=bc_r_outer, marshak_boundary=marshak_boundary)
                        t += dt
                        dt = min(1.1 * dt, 2e-13)
                    fields.append((sim.E, sim.UR))
                np.testing.assert_allclose(fields[1][0], fields[0][0], rtol=1e-9, atol=0.0)
                np.testing.assert_allclose(fields[1][1], fields[0][1], rtol=1e-9, atol=0.0)

    def test_untrusted_fast_solution_falls_back_to_reference_solve(self):
        expected = build_sim("Gold", linear_solver="reference")
        sim = build_sim("Gold")
        with patch.object(core.SelfSimilarDiffusion2D, "_lu_solve", return_value=None):
            for s in (expected, sim):
                s.implicit_step(t=0.0, dt_local=5e-15, bc_r_outer="marshak_wall", marshak_boundary=True)
        self.assertEqual(sim.solver_stats["fallbacks"], 1)
        np.testing.assert_array_equal(sim.E, expected.E)


if __name__ == "__main__":
    unittest.main()
