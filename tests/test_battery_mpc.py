"""Offline tests for battery_mpc.py (AppDaemon/numpy/scipy are stubbed)."""
import datetime
import json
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

import battery_mpc as m  # noqa: E402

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

    def test_annex_profile_price_weighted_and_conserves_energy(self):
        slots = [{"temp_c": -3.0, "price": 0.5 + (i // 4 >= 17), "day_key": "d"} for i in range(96)]
        sp = {"annex_hp": 15.0, "floor_badrum": 12.0, "floor_hall": 12.0}
        ks = {"annex_hp": 0.33, "floor_badrum": 0.24, "floor_hall": 0.16}
        kw = m.estimate_annex_profile_kw(slots, sp, ks)
        expected_kwh = m.estimate_annex_kw(-3.0, sp, ks) * 24.0
        self.assertAlmostEqual(sum(kw) / 4.0, expected_kwh, places=6)
        self.assertGreater(kw[0], kw[-1])


class Learner(unittest.TestCase):
    def test_recovers_planted_values(self):
        path = os.path.join(tempfile.mkdtemp(), "l.json")
        learner = m.LoadLearner(path)
        t0 = datetime.datetime(2026, 11, 28, tzinfo=TZ)
        c = dict(imp=0, exp=0, pv=0, chg=0, dis=0, hp=0, g_annex_hp=0, g_floor_badrum=0, g_floor_hall=0)
        sp = {"annex_hp": 15.0, "floor_badrum": 12.0, "floor_hall": 12.0}
        for i in range(96 * 14):
            t = t0 + datetime.timedelta(minutes=15 * i)
            learner.add_sample(t.timestamp(), dict(c), -2.0, t, sp)
            annex = 0.5 * 17 / 24 * 0.25
            fb = 0.30 * 14 / 24 * 0.25
            fh = 0.20 * 14 / 24 * 0.25
            c["hp"] += 0.3
            c["g_annex_hp"] += annex
            c["g_floor_badrum"] += fb
            c["g_floor_hall"] += fh
            c["imp"] += 0.3 + annex + fb + fh + 0.25 * 1.0
        k = learner.annex_k()
        self.assertAlmostEqual(k["annex_hp"], 0.5, delta=0.02)
        self.assertAlmostEqual(k["floor_badrum"], 0.30, delta=0.02)
        self.assertAlmostEqual(k["floor_hall"], 0.20, delta=0.02)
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
        # Uses only the last TERMINAL_PRICE_SLOTS (96) slots and ignores earlier days
        two_days = [0.5] * m.TERMINAL_PRICE_SLOTS + [2.0] * 48 + [4.0] * 48
        self.assertAlmostEqual(m.terminal_energy_value(two_days), 3.0 * m.ETA_DIS, places=9)

    def test_separates_residual_heating_from_base_load(self):
        path = os.path.join(tempfile.mkdtemp(), "l.json")
        learner = m.LoadLearner(path)
        t0 = datetime.datetime(2026, 11, 28, tzinfo=TZ)
        c = dict(imp=0, exp=0, pv=0, chg=0, dis=0, hp=0, g_annex_hp=0, g_floor_badrum=0, g_floor_hall=0)
        sp = {"annex_hp": 15.0, "floor_badrum": 12.0, "floor_hall": 12.0}
        true_beta = 0.12
        for i in range(96 * 14):
            t = t0 + datetime.timedelta(minutes=15 * i)
            day_idx = i // 96
            temp_c = 8.0 if day_idx % 2 == 0 else -6.0
            base_kw = 0.8 if t.hour < 12 else 1.4
            res_heat_kw = true_beta * max(0.0, m.RESIDUAL_T_REF_C - temp_c)
            learner.add_sample(t.timestamp(), dict(c), temp_c, t, sp)
            annex = 0.33 * max(0.0, 15.0 - temp_c) / 24 * 0.25
            fb = m.ANNEX_GROUPS["floor_badrum"]["k0"] * max(0.0, 12.0 - temp_c) / 24 * 0.25
            fh = m.ANNEX_GROUPS["floor_hall"]["k0"] * max(0.0, 12.0 - temp_c) / 24 * 0.25
            c["hp"] += 0.3
            c["g_annex_hp"] += annex
            c["g_floor_badrum"] += fb
            c["g_floor_hall"] += fh
            c["imp"] += 0.3 + annex + fb + fh + 0.25 * (base_kw + res_heat_kw)
        profile, beta = learner.residual_model()
        self.assertAlmostEqual(beta, true_beta, delta=0.02)
        self.assertAlmostEqual(profile[0][5], 0.8, delta=0.15)
        self.assertAlmostEqual(profile[0][18], 1.4, delta=0.15)

    def test_ignores_corrupt_json_and_bad_temp(self):
        path = os.path.join(tempfile.mkdtemp(), "l.json")
        with open(path, "w") as fh:
            json.dump({
                "records": [
                    "not-a-dict",
                    {"ts": 1000.0},
                    {"ts": 1000.0, "dt_h": 0.25, "house": float("nan"), "hp": 0.1, "temp": 0.0, "h": 1, "we": False, "day": "2026-12-01"},
                    {"ts": 1000.0, "dt_h": 0.25, "house": 0.5, "hp": 0.1, "temp": 99.0, "h": 1, "we": False, "day": "2026-12-01"},
                    {"ts": 1000.0, "dt_h": 0.25, "house": 0.5, "hp": 0.1, "temp": 2.0, "h": 1, "we": False, "day": "2026-12-01"},
                ],
                "last": {"ts": "bad", "c": {}},
            }, fh)
        learner = m.LoadLearner(path)
        self.assertEqual(len(learner.records), 1)
        self.assertIsNone(learner.last)
        t = datetime.datetime(2026, 12, 1, tzinfo=TZ)
        c = dict(imp=10.0, exp=0.0, pv=0.0, chg=0.0, dis=0.0, hp=1.0)
        self.assertFalse(learner.add_sample(t.timestamp(), c, float("nan"), t, {}))
        self.assertFalse(learner.add_sample(t.timestamp(), c, 80.0, t, {}))
        self.assertIsNone(learner.last)


class _DummyMPC(m.BatteryMPC):
    def __init__(self, states=None):
        self._states = states or {}
        self.published = []
        self.logs = []
        self.service_calls = []
        self.learner = m.LoadLearner(os.path.join(tempfile.mkdtemp(), "l.json"))
        self._pmax_cache = {}

    def get_state(self, entity_id, attribute=None):
        val = self._states.get(entity_id)
        if isinstance(val, dict) and attribute is not None:
            return val.get(attribute)
        if attribute is not None:
            return None
        return val

    def set_state(self, entity_id, state=None, attributes=None):
        self.published.append((entity_id, state, attributes or {}))

    def log(self, msg, level="INFO"):
        self.logs.append((level, msg))

    def call_service(self, service, **kwargs):
        self.service_calls.append((service, kwargs))
        return {}


class Safeguards(unittest.TestCase):
    def test_read_float_and_read_kwh_reject_bad_values(self):
        mpc = _DummyMPC({
            "s.unavail": "unavailable",
            "s.nan": "nan",
            "s.inf": "inf",
            "s.bad": "abc",
            "s.neg": "-1.5",
            "s.ok": "12.5",
        })
        for eid in ("s.unavail", "s.nan", "s.inf", "s.bad"):
            self.assertEqual(mpc.read_float(eid, 7.0), 7.0)
            with self.assertRaises(ValueError):
                mpc.read_kwh(eid)
        with self.assertRaises(ValueError):
            mpc.read_kwh("s.neg")
        self.assertEqual(mpc.read_float("s.ok", 0.0), 12.5)
        self.assertEqual(mpc.read_kwh("s.ok"), 12.5)

    def test_map_action_to_solis(self):
        self.assertEqual(m.map_action_to_solis("Charge", 4.37, 0.0, 11, 85), ("Charge", 4400, 11, 85))
        self.assertEqual(m.map_action_to_solis("Charge", 10.5, 0.0, 11, 100), ("Charge", 10000, 11, 100))
        self.assertEqual(m.map_action_to_solis("Discharge", 0.0, 2.5, 25, 100), ("Self-Use", 0, 25, 100))
        self.assertEqual(m.map_action_to_solis("Export", 0.0, 5.24, 15, 100), ("Discharge", 5200, 15, 100))
        self.assertEqual(m.map_action_to_solis("Hold", 0.0, 0.0, 40, 100), ("Hold", 0, 40, 100))
        self.assertEqual(m.map_action_to_solis("Unknown", 0.0, 0.0, 40, 80), ("Self-Use", 0, 11, 100))

    def test_dispatch_charge_kw(self):
        self.assertEqual(m.dispatch_charge_kw(6.0, 6.0), m.P_CHG_MAX_KW)
        self.assertEqual(m.dispatch_charge_kw(4.0, 2.0), 4.0)
        self.assertEqual(m.dispatch_charge_kw(0.0, 12.5), 0.0)

    def test_run_step_fallback_on_bad_soc_or_prices(self):
        mpc_bad_soc = _DummyMPC({m.ENT_BAT_SOC: "unavailable"})
        mpc_bad_soc.run_step({})
        eid, state, attrs = mpc_bad_soc.published[-1]
        self.assertEqual(eid, m.ENT_PLAN)
        self.assertEqual(state, "Self-Use")
        self.assertEqual(attrs["status"], "fallback")
        self.assertIn(("select/select_option", {"entity_id": m.ENT_MPC_CMD, "option": "Self-Use"}), mpc_bad_soc.service_calls)
        self.assertIn(("button/press", {"entity_id": m.ENT_MPC_HEARTBEAT}), mpc_bad_soc.service_calls)

        mpc_bad_prices = _DummyMPC({
            m.ENT_BAT_SOC: "50.0",
            m.ENT_PRICES: {"prices": [{"time": "bad", "price": 1.0}]},
        })
        mpc_bad_prices.run_step({})
        eid, state, attrs = mpc_bad_prices.published[-1]
        self.assertEqual(eid, m.ENT_PLAN)
        self.assertEqual(state, "Self-Use")
        self.assertEqual(attrs["status"], "fallback")


class Savings(unittest.TestCase):
    def test_grid_arbitrage_includes_losses_excludes_hurdle(self):
        path = os.path.join(tempfile.mkdtemp(), "s.json")
        st = m.SavingsTracker(path)
        t0 = datetime.datetime(2026, 12, 15, 2, 0, tzinfo=TZ)
        d_soc = (10.0 / m.BAT_CAPACITY_KWH) * 100.0
        st.update(t0.timestamp(), m.SOC_FLOOR_PCT, 2.0, 1.0, 0.0, 0.0, t0)
        # Charge 10 kWh internal from grid at 2.00 SEK/kWh -> no artificial dip
        t1 = t0 + datetime.timedelta(minutes=30)
        self.assertEqual(st.update(t1.timestamp(), m.SOC_FLOOR_PCT + d_soc, 3.0, 1.5, 10.0 / m.ETA_CHG, 0.0, t1), 0.0)
        self.assertEqual(st.total_sek, 0.0)
        # Discharge 10 kWh internal to house at 3.00 SEK/kWh
        t2 = t1 + datetime.timedelta(minutes=30)
        delta = st.update(t2.timestamp(), m.SOC_FLOOR_PCT, 3.0, 1.5, 10.0 / m.ETA_CHG, 0.0, t2)
        expected = 10.0 * m.ETA_DIS * 3.0 - (10.0 / m.ETA_CHG) * 2.0
        self.assertAlmostEqual(delta, expected, places=4)
        self.assertAlmostEqual(st.total_sek, expected, places=4)
        self.assertAlmostEqual(m.SavingsTracker(path).total_sek, expected, places=4)

    def test_unprofitable_cycle_negative_and_solar_opportunity_cost(self):
        st = m.SavingsTracker(os.path.join(tempfile.mkdtemp(), "s.json"))
        t0 = datetime.datetime(2026, 12, 15, 10, 0, tzinfo=TZ)
        d_soc = (10.0 / m.BAT_CAPACITY_KWH) * 100.0
        st.update(t0.timestamp(), m.SOC_FLOOR_PCT, 2.5, 0.5, 0.0, 0.0, t0)
        # Grid charge at 2.50, discharge at 2.60 -> loses money after 88.4% round-trip
        t1 = t0 + datetime.timedelta(minutes=30)
        st.update(t1.timestamp(), m.SOC_FLOOR_PCT + d_soc, 2.6, 0.5, 10.0 / m.ETA_CHG, 0.0, t1)
        t2 = t1 + datetime.timedelta(minutes=30)
        loss = st.update(t2.timestamp(), m.SOC_FLOOR_PCT, 2.0, 0.5, 10.0 / m.ETA_CHG, 0.0, t2)
        self.assertAlmostEqual(loss, 10.0 * m.ETA_DIS * 2.6 - (10.0 / m.ETA_CHG) * 2.5, places=4)
        self.assertLess(loss, 0.0)
        # Solar PV charge (d_imp = 0, sell = 0.50), discharge to house at 2.00
        t3 = t2 + datetime.timedelta(minutes=30)
        st.update(t3.timestamp(), m.SOC_FLOOR_PCT + d_soc, 2.0, 0.5, 10.0 / m.ETA_CHG, 0.0, t3)
        t4 = t3 + datetime.timedelta(minutes=30)
        gain = st.update(t4.timestamp(), m.SOC_FLOOR_PCT, 2.0, 0.5, 10.0 / m.ETA_CHG, 0.0, t4)
        self.assertAlmostEqual(gain, 10.0 * m.ETA_DIS * 2.0 - (10.0 / m.ETA_CHG) * 0.5, places=4)

    def test_day_rollover_resets_today_keeps_total(self):
        st = m.SavingsTracker(os.path.join(tempfile.mkdtemp(), "s.json"))
        t0 = datetime.datetime(2026, 12, 15, 22, 30, tzinfo=TZ)
        d_soc = (5.0 / m.BAT_CAPACITY_KWH) * 100.0
        st.update(t0.timestamp(), m.SOC_FLOOR_PCT, 2.0, 1.0, 0.0, 0.0, t0)
        t1 = t0 + datetime.timedelta(minutes=30)
        st.update(t1.timestamp(), m.SOC_FLOOR_PCT + d_soc, 3.0, 1.0, 5.0 / m.ETA_CHG, 0.0, t1)
        t2 = t1 + datetime.timedelta(minutes=30)
        st.update(t2.timestamp(), m.SOC_FLOOR_PCT, 3.0, 1.0, 5.0 / m.ETA_CHG, 0.0, t2)
        self.assertGreater(st.today_sek, 0.0)
        t3 = t2 + datetime.timedelta(hours=1)
        st.update(t3.timestamp(), m.SOC_FLOOR_PCT, 3.0, 1.0, 5.0 / m.ETA_CHG, 0.0, t3)
        self.assertEqual(st.today_sek, 0.0)
        self.assertGreater(st.total_sek, 0.0)

    def test_savings_tracks_days_since_full_and_resets_at_99(self):
        path = os.path.join(tempfile.mkdtemp(), "s.json")
        st = m.SavingsTracker(path)
        t0 = datetime.datetime(2026, 12, 1, 12, 0, tzinfo=TZ)
        st.update(t0.timestamp(), 50.0, 2.0, 1.0, 0.0, 0.0, t0)
        self.assertAlmostEqual(st.days_since_full(t0.timestamp()), 0.0, places=6)
        t15 = t0 + datetime.timedelta(days=15)
        st.update(t15.timestamp(), 50.0, 2.0, 1.0, 0.0, 0.0, t15)
        self.assertGreaterEqual(st.days_since_full(t15.timestamp()), m.BALANCE_INTERVAL_DAYS)
        self.assertGreaterEqual(m.SavingsTracker(path).days_since_full(t15.timestamp()), m.BALANCE_INTERVAL_DAYS)
        t_full = t15 + datetime.timedelta(minutes=15)
        st.update(t_full.timestamp(), 99.0, 2.0, 1.0, 0.0, 0.0, t_full)
        self.assertAlmostEqual(st.days_since_full(t_full.timestamp()), 0.0, places=6)

    def test_pick_balance_slot_prefers_cheap_window_before_peak(self):
        # 8 slots afternoon peak (3.50), 12 slots cheap night (1.50), 8 slots morning peak (4.00)
        prices = [3.50] * 8 + [1.50] * 12 + [4.00] * 8
        loads = [2.0] * len(prices)
        slot = m.pick_balance_slot(m.E_MIN, prices, loads)
        self.assertIsNotNone(slot)
        self.assertGreaterEqual(slot, 8)
        self.assertLess(slot, 20)
        # Unreachable on a 2-slot horizon from E_MIN
        self.assertIsNone(m.pick_balance_slot(m.E_MIN, [1.5, 2.0], [2.0, 2.0]))


if __name__ == "__main__":
    unittest.main()
