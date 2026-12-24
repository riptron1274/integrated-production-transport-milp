"""Regression and independent schedule-feasibility checks for the example."""
import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / "production-transport-rack-model1.py"
spec = importlib.util.spec_from_file_location("rack_model", MODEL_PATH)
model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = model
spec.loader.exec_module(model)


class RackModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = model.create_example_instance()
        cls.results = {r: model.solve_model(cls.data, model.ObjectiveWeights(), max_racks=r)
                       for r in (1, 2)}

    def test_rack_bottleneck_regression(self):
        for rack_limit, expected in ((1, 27), (2, 0)):
            result, _, summary = self.results[rack_limit]
            self.assertTrue(result.success, result.message)
            self.assertAlmostEqual(summary["Total lateness"], expected)
            self.assertAlmostEqual(summary["Production makespan"], 15)
            self.assertEqual(summary["Racks used"], rack_limit)

    def test_schedules_obey_industrial_constraints(self):
        for limit, (_, schedule, summary) in self.results.items():
            with self.subTest(racks=limit):
                self.assertEqual(schedule["Panel"].tolist(), self.data.panels)
                self.assertEqual(schedule["Panel"].nunique(), self.data.n)
                for i, row in schedule.iterrows():
                    self.assertGreaterEqual(row["Production start"], 0)
                    self.assertEqual(row["Production finish"] - row["Production start"],
                                     self.data.production_time[i])
                    self.assertGreaterEqual(row["Departure"], row["Production finish"])
                    self.assertEqual(row["Arrival"] - row["Departure"], self.data.travel_out[i])
                    self.assertEqual(row["Rack return"] - row["Departure"], self.data.rack_cycle[i])
                    self.assertLessEqual(row["Rack return"], self.data.horizon)
                    self.assertGreaterEqual(row["Actual install"], row["Arrival"])
                    self.assertGreaterEqual(row["Actual install"], row["Target install"])
                    self.assertAlmostEqual(row["Lateness"], row["Actual install"] - row["Target install"])
                    self.assertAlmostEqual(row["Site waiting"], row["Actual install"] - row["Arrival"])
                self.assertLessEqual(schedule["Rack"].nunique(), limit)
                self.assertTrue((schedule["Actual install"].diff().dropna() >= self.data.install_gap).all())
                for t in range(self.data.horizon + 1):
                    production = schedule[(schedule["Production start"] <= t) & (t < schedule["Production finish"])]
                    trips = schedule[(schedule["Departure"] <= t) & (t < schedule["Rack return"])]
                    self.assertLessEqual(len(production), 1)
                    self.assertLessEqual(len(trips), self.data.num_trucks)
                    self.assertEqual(len(trips), trips["Rack"].nunique())
                self.assertAlmostEqual(schedule["Lateness"].sum(), summary["Total lateness"])
                self.assertAlmostEqual(schedule["Site waiting"].sum(), summary["Total site waiting"])
                self.assertAlmostEqual(schedule["Production finish"].max(), summary["Production makespan"])

    def test_proven_infeasibility_with_short_horizon(self):
        result, schedule, summary = model.solve_model(
            replace(self.data, horizon=3), model.ObjectiveWeights(), max_racks=1)
        self.assertEqual(result.status, 2)
        self.assertIsNone(schedule)
        self.assertIsNone(summary)
        self.assertEqual(model.termination_label(result, False), "Infeasible (proved)")

    def test_limit_with_incumbent_is_not_infeasible(self):
        lb, ub = np.array([0.]), np.array([1.])
        A = np.array([[1.]])
        integrality = np.array([1])
        result = SimpleNamespace(status=1, x=np.array([1.]))
        self.assertTrue(model.validated_incumbent(result, A, lb, ub, integrality, [1.], [1.]))
        self.assertIn("Feasible incumbent", model.termination_label(result, True))
        for candidate in (None, np.array([0.]), np.array([.5]), np.array([np.nan])):
            result.x = candidate
            self.assertFalse(model.validated_incumbent(result, A, lb, ub, integrality, [1.], [1.]))
        self.assertIn("unknown", model.termination_label(result, False))


if __name__ == "__main__":
    unittest.main()
