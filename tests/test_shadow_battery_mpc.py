"""Offline tests for shadow_battery_mpc.py (AppDaemon/numpy/scipy are stubbed)."""
import datetime
import os
import sys
import tempfile
import types
import unittest
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for name in ("appdaemon", "appdaemon.plugins", "appdaemon.plugins.hass",
             "appdaemon.plugins.hass.hassapi", "numpy", "scipy", "scipy.optimize"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["appdaemon.plugins.hass.hassapi"].Hass = object
sys.modules["scipy.optimize"].linprog = None

import shadow_battery_mpc as m  # noqa: E402

TZ = ZoneInfo("Europe/Stockholm")


class HeatingModel(unittest.TestCase):
    def test_daily_curve_monotonic_and_capped(self):
        vals = [m.daily_hp_kwh(t) for t in range(20, -30, -1)]
        self.assertEqual(vals, sorted(vals))
        self.assertLessEqual(max(vals), m.DAILY_CAP_KWH)

    def test_profile_conserves_daily_energy_and_slot_cap(self):
        slots = [{"temp_c": -3.0, "price": 0.5 + (i // 4 >= 17), "day_key": "d"} for i in range(96)]
        kw = m.estimate_heating_profile_kw(slots)
        self.assertAlmostEqual(sum(kw) / 4, m.daily_hp_kwh(-3.0), places=6)
        self.assertLessEqual(max(kw), m.MAX_SLOT_KW + 1e-9)
        self.assertGreater(kw[0], kw[-1])  # cheap hours get more heat

    def test_scale(self):
        slots = [{"temp_c": 5.0, "price": 1.0, "day_key": "d"} for _ in range(96)]
        base = sum(m.estimate_heating_profile_kw(slots)) / 4
        self.assertAlmostEqual(sum(m.estimate_heating_profile_kw(slots, scale=1.2)) / 4, base * 1.2, places=6)


class Learner(unittest.TestCase):
    def test_recovers_planted_values(self):
        path = os.path.join(tempfile.mkdtemp(), "l.json")
        learner = m.LoadLearner(path)
        t0 = datetime.datetime(2026, 11, 28, tzinfo=TZ)
        c = dict(imp=0, exp=0, pv=0, chg=0, dis=0, hp=0, g_annex_hp=0)
        sp = {"annex_hp": 15.0, "floor_badrum_hall": 12.0}
        for i in range(96 * 14):
            t = t0 + datetime.timedelta(minutes=15 * i)
            learner.add_sample(t.timestamp(), dict(c), -2.0, t, sp)
            annex = 0.5 * 17 / 24 * 0.25
            floor = m.ANNEX_GROUPS["floor_badrum_hall"]["k0"] * 14 / 24 * 0.25
            c["hp"] += 0.3
            c["g_annex_hp"] += annex
            c["imp"] += 0.3 + annex + floor + 0.25 * 1.0
        k = learner.annex_k()
        self.assertAlmostEqual(k["annex_hp"], 0.5, delta=0.02)
        self.assertAlmostEqual(learner.base_profile()[0][5], 1.0, delta=0.1)
        self.assertEqual(len(m.LoadLearner(path).records), len(learner.records))  # persisted

    def test_counter_reset_is_skipped(self):
        learner = m.LoadLearner(os.path.join(tempfile.mkdtemp(), "l.json"))
        t = datetime.datetime(2026, 12, 1, tzinfo=TZ)
        c = dict(imp=10, exp=0, pv=0, chg=0, dis=0, hp=1)
        sp = {}
        learner.add_sample(t.timestamp(), dict(c), 0.0, t, sp)
        c2 = dict(c, imp=0)  # reset
        t2 = t + datetime.timedelta(minutes=15)
        self.assertFalse(learner.add_sample(t2.timestamp(), c2, 0.0, t2, sp))

    def test_residual_heating_zero_above_t_ref(self):
        self.assertEqual(m.estimate_residual_heating_kw(16.0, 0.15), 0.0)
        self.assertAlmostEqual(m.estimate_residual_heating_kw(5.0, 0.15), 1.5, places=9)

    def test_terminal_energy_value(self):
        self.assertEqual(m.terminal_energy_value([]), 0.0)
        self.assertEqual(m.terminal_energy_value([-0.5, -0.1, -0.2]), 0.0)
        self.assertAlmostEqual(m.terminal_energy_value([1.0, 3.0, 2.0]), 2.0 * m.ETA_DIS, places=9)
        self.assertAlmostEqual(m.terminal_energy_value([1.0, 2.0, 4.0, 10.0]), 3.0 * m.ETA_DIS, places=9)

    def test_separates_residual_heating_from_base_load(self):
        path = os.path.join(tempfile.mkdtemp(), "l.json")
        learner = m.LoadLearner(path)
        t0 = datetime.datetime(2026, 11, 28, tzinfo=TZ)
        c = dict(imp=0, exp=0, pv=0, chg=0, dis=0, hp=0, g_annex_hp=0)
        sp = {"annex_hp": 15.0, "floor_badrum_hall": 12.0}
        true_beta = 0.12
        for i in range(96 * 14):
            t = t0 + datetime.timedelta(minutes=15 * i)
            day_idx = i // 96
            temp_c = 8.0 if day_idx % 2 == 0 else -6.0
            base_kw = 0.8 if t.hour < 12 else 1.4
            res_heat_kw = true_beta * max(0.0, m.RESIDUAL_T_REF_C - temp_c)
            learner.add_sample(t.timestamp(), dict(c), temp_c, t, sp)
            annex = 0.33 * max(0.0, 15.0 - temp_c) / 24 * 0.25
            floor = m.ANNEX_GROUPS["floor_badrum_hall"]["k0"] * max(0.0, 12.0 - temp_c) / 24 * 0.25
            c["hp"] += 0.3
            c["g_annex_hp"] += annex
            c["imp"] += 0.3 + annex + floor + 0.25 * (base_kw + res_heat_kw)
        profile, beta = learner.residual_model()
        self.assertAlmostEqual(beta, true_beta, delta=0.02)
        self.assertAlmostEqual(profile[0][5], 0.8, delta=0.15)
        self.assertAlmostEqual(profile[0][18], 1.4, delta=0.15)


if __name__ == "__main__":
    unittest.main()
