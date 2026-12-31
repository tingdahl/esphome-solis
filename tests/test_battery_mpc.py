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
        # Multi-day median stays anchored when one cheap day follows 6 normal days
        week = [2.40] * (96 * 6) + [0.80] * 96
        self.assertAlmostEqual(m.terminal_energy_value(week), 2.40 * m.ETA_DIS, places=9)

    def test_price_history_persists_deduplicates_and_prunes(self):
        path = os.path.join(tempfile.mkdtemp(), "p.json")
        t_end = datetime.datetime(2026, 12, 27, 12, 0, tzinfo=datetime.timezone.utc)
        # Pre-populate with a corrupt entry alongside valid history
        with open(path, "w") as fh:
            json.dump({"slots": {"bad": 2.0, str(int((t_end - datetime.timedelta(days=8)).timestamp())): 9.9}}, fh)
        hist = m.PriceHistory(path)
        slots = {}
        for i in range(96 * 6):
            dt = t_end - datetime.timedelta(minutes=15 * (96 * 7 - 1 - i))
            slots[dt] = 2.40
        for q in range(96):
            dt = t_end - datetime.timedelta(minutes=15 * (95 - q))
            slots[dt] = 0.80
        vals = hist.update(t_end.timestamp(), slots)
        self.assertEqual(len(vals), 96 * 7)
        self.assertAlmostEqual(m.terminal_energy_value(vals), 2.40 * m.ETA_DIS, places=9)
        # Repeated update deduplicates without inflating slot count
        vals_dup = hist.update(t_end.timestamp(), slots)
        self.assertEqual(len(vals_dup), 96 * 7)
        # Reloaded instance preserves exact history and pruned stale/corrupt records
        reloaded = m.PriceHistory(path)
        self.assertEqual(len(reloaded.slots), 96 * 7)
        self.assertAlmostEqual(
            m.terminal_energy_value([p for _, p in sorted(reloaded.slots.items())]),
            2.40 * m.ETA_DIS,
            places=9,
        )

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
        self.savings = m.SavingsTracker(os.path.join(tempfile.mkdtemp(), "s.json"))
        self.shadow = m.ShadowTracker(os.path.join(tempfile.mkdtemp(), "sh.json"))
        self.price_history = m.PriceHistory(os.path.join(tempfile.mkdtemp(), "p.json"))
        self._pmax_cache = {}
        self._warmth_kwh = 0.0
        self._last_warmth_ts = None
        self._last_warmth_soc = None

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

    def test_cold_charge_start_kw(self):
        self.assertEqual(m.cold_charge_start_kw(-7.0), m.WARMUP_COLD_START_KW)
        self.assertEqual(m.cold_charge_start_kw(-5.0), m.WARMUP_COLD_START_KW)
        self.assertAlmostEqual(m.cold_charge_start_kw(5.0), m.WARMUP_MID_START_KW, places=9)
        self.assertAlmostEqual(m.cold_charge_start_kw(10.0), 6.5, places=9)
        self.assertEqual(m.cold_charge_start_kw(15.0), m.P_CHG_MAX_KW)
        self.assertEqual(m.cold_charge_start_kw(20.0), m.P_CHG_MAX_KW)
        vals = [m.cold_charge_start_kw(t) for t in range(-10, 21)]
        self.assertEqual(vals, sorted(vals))

    def test_dispatch_charge_kw(self):
        self.assertEqual(m.dispatch_charge_kw(6.0, 6.0), m.P_CHG_MAX_KW)
        self.assertEqual(m.dispatch_charge_kw(3.0, 2.0), 6.0)
        self.assertEqual(m.dispatch_charge_kw(8.0, 2.0), m.P_CHG_MAX_KW)
        self.assertEqual(m.dispatch_charge_kw(0.0, 12.5), 0.0)
        # Warmup-saturated slot requests full P_CHG_MAX_KW; strictly below keeps 2x headroom
        self.assertEqual(m.dispatch_charge_kw(2.6, 2.0, warmup_cap_kw=2.6), m.P_CHG_MAX_KW)
        self.assertEqual(m.dispatch_charge_kw(1.5, 2.0, warmup_cap_kw=5.0), 3.0)

    def test_read_bms_max_charge_kw(self):
        mpc_primary = _DummyMPC({
            m.ENT_BAT_VOLTAGE: "300.0",
            m.ENT_BMS_CHG_LIMIT: "17.0",
            m.ENT_BMS_CHG_LIMIT_ALT: "25.0",
        })
        self.assertAlmostEqual(mpc_primary.read_bms_max_charge_kw(50.0), 5.1, places=6)
        self.assertIsNone(mpc_primary.read_bms_max_charge_kw(m.BMS_LIMIT_VALID_MAX_SOC))
        mpc_alt = _DummyMPC({
            m.ENT_BAT_VOLTAGE: "300.0",
            m.ENT_BMS_CHG_LIMIT: "0.0",
            m.ENT_BMS_CHG_LIMIT_ALT: "20.0",
        })
        self.assertAlmostEqual(mpc_alt.read_bms_max_charge_kw(50.0), 6.0, places=6)
        mpc_missing = _DummyMPC({m.ENT_BAT_VOLTAGE: "300.0"})
        self.assertIsNone(mpc_missing.read_bms_max_charge_kw(50.0))

    def test_derive_band_charge_soc_max(self):
        mpc = _DummyMPC()
        times = ["2026-12-17T01:00:00+00:00", "2026-12-17T01:15:00+00:00"]
        zeros = [0.0, 0.0]
        # Partial slot before a cheaper contiguous slot guards slot 0 instead of block peak
        action, _, soc_max, _, _ = mpc.derive_band(
            40.0, zeros, [4.0, 10.0], zeros, [40.0, 48.2, 68.5], times, net_loads_kw=[2.0, 2.0]
        )
        self.assertEqual((action, soc_max), ("Charge", 49))
        # Saturated blocks with no cheaper later charge slot open soc_max to 100%
        action, _, soc_max, _, _ = mpc.derive_band(
            40.0, zeros, [10.0, 10.0], zeros, [40.0, 60.4, 80.8], times, net_loads_kw=[2.0, 2.0]
        )
        self.assertEqual((action, soc_max), ("Charge", 100))
        action, _, soc_max, _, _ = mpc.derive_band(
            40.0, zeros, [6.0, 10.0], zeros, [40.0, 52.2, 72.6], times, net_loads_kw=[6.0, 2.0]
        )
        self.assertEqual((action, soc_max), ("Charge", 100))
        action, _, soc_max, _, _ = mpc.derive_band(
            40.0, zeros, [2.6, 4.1], zeros, [40.0, 45.3, 53.7], times,
            net_loads_kw=[2.0, 2.0], warmup_cap0_kw=2.6, warmup_caps_kw=[2.6, 4.1],
        )
        self.assertEqual((action, soc_max), ("Charge", 100))
        # Dec 21 05:15 fuse-saturated last slot avoids premature 92% cutoff
        action, _, soc_max, _, _ = mpc.derive_band(
            72.0, zeros, [9.54, 0.0], zeros, [72.0, 91.5, 91.5], times,
            net_loads_kw=[2.46, 2.46], buy_prices=[2.58, 2.72],
        )
        self.assertEqual((action, soc_max), ("Charge", 100))
        # Saturated block followed by a cheaper future charge slot after Hold saves room
        times3 = times + ["2026-12-17T01:30:00+00:00"]
        zeros3 = [0.0, 0.0, 0.0]
        action, _, soc_max, _, _ = mpc.derive_band(
            40.0, zeros3, [2.6, 0.0, 10.0], zeros3, [40.0, 45.3, 45.3, 65.7], times3,
            net_loads_kw=[2.0, 2.0, 2.0], buy_prices=[2.54, 2.60, 2.49],
            warmup_caps_kw=[2.6, 3.5, 10.0],
        )
        self.assertEqual((action, soc_max), ("Charge", 46))
        # Saturated slot 0 followed by non-saturated partial slot 1 keeps ceil(peak)
        action, _, soc_max, _, _ = mpc.derive_band(
            40.0, zeros, [10.0, 3.0], zeros, [40.0, 60.4, 66.5], times, net_loads_kw=[2.0, 2.0]
        )
        self.assertEqual((action, soc_max), ("Charge", 67))

    def test_floor_recovery_plan(self):
        # Normal SOC and 10% deadband clamp to E_MIN without forcing recovery
        e0_ok, lb_ok = m.floor_recovery_plan(m.BAT_CAPACITY_KWH * 0.50, [2.0] * 10)
        self.assertAlmostEqual(e0_ok, m.BAT_CAPACITY_KWH * 0.50, places=6)
        self.assertEqual(lb_ok, [m.E_MIN] * 10)
        e0_db, lb_db = m.floor_recovery_plan(m.BAT_CAPACITY_KWH * 0.10, [2.0] * 10)
        self.assertAlmostEqual(e0_db, m.E_MIN, places=6)
        self.assertEqual(lb_db, [m.E_MIN] * 10)

        # 9% over 48 slots (< 96): keep true e0, hold >= e0 until slot 47, require E_MIN at slot 47
        e9 = m.BAT_CAPACITY_KWH * 0.09
        e0_48, lb_48 = m.floor_recovery_plan(e9, [2.0] * 48)
        self.assertAlmostEqual(e0_48, e9, places=6)
        self.assertEqual(lb_48[:47], [e9] * 47)
        self.assertAlmostEqual(lb_48[47], m.E_MIN - 1e-4, places=6)

        # 9% over 120 slots (> 96): enforce E_MIN from slot 95 onward (24 h deadline)
        e0_120, lb_120 = m.floor_recovery_plan(e9, [2.0] * 120)
        self.assertAlmostEqual(e0_120, e9, places=6)
        self.assertEqual(lb_120[:95], [e9] * 95)
        self.assertEqual(lb_120[95:], [m.E_MIN - 1e-4] * 25)

        # Critical 5% cold at -5C needs 2 slots to reach 11% -> feasible at slot 0, E_MIN from slot 1
        e5 = m.BAT_CAPACITY_KWH * 0.05
        e0_crit, lb_crit = m.floor_recovery_plan(e5, [2.0] * 4, temps_c=[-5.0] * 4, warmth_kwh=0.0)
        self.assertAlmostEqual(e0_crit, e5, places=6)
        self.assertAlmostEqual(lb_crit[0], e5, places=6)
        self.assertEqual(lb_crit[1:], [m.E_MIN - 1e-4] * 3)

        # Unreachable horizon stays feasible at e_raw
        e0_unreach, lb_unreach = m.floor_recovery_plan(e9, [13.0, 13.0])
        self.assertAlmostEqual(e0_unreach, e9, places=6)
        self.assertEqual(lb_unreach, [e9, e9])

        # derive_band maps 9% -> 11% recovery charge to ("Charge", 11, 11) and wait to ("Hold", 11, 100)
        mpc = _DummyMPC()
        times = ["2026-12-27T10:00:00+00:00", "2026-12-27T10:15:00+00:00"]
        action_chg, smin_chg, smax_chg, _, _ = mpc.derive_band(
            9.0, [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [9.0, 11.0, 11.0], times, net_loads_kw=[2.0, 2.0]
        )
        self.assertEqual((action_chg, smin_chg, smax_chg), ("Charge", 11, 11))
        action_hold, smin_hold, smax_hold, _, _ = mpc.derive_band(
            9.0, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [9.0, 9.0, 11.0], times, net_loads_kw=[2.0, 2.0]
        )
        self.assertEqual((action_hold, smin_hold, smax_hold), ("Hold", 11, 100))

    def test_derive_band_pv_surplus_vs_battery_export(self):
        mpc = _DummyMPC()
        times = ["2026-06-15T10:00:00+00:00", "2026-06-15T10:15:00+00:00"]
        # Pure PV surplus with idle battery must return Hold, not Export
        action, soc_min, _, _, _ = mpc.derive_band(
            100.0, [4.0, 3.0], [0.0, 0.0], [0.0, 0.0], [100.0, 100.0, 100.0], times
        )
        self.assertEqual((action, soc_min), ("Hold", 100))
        # Active battery export followed by pure PV export stops trough at slot 0
        action, soc_min, _, _, _ = mpc.derive_band(
            80.0, [3.0, 2.0], [0.0, 0.0], [4.0, 0.0], [80.0, 70.0, 60.0], times
        )
        self.assertEqual((action, soc_min), ("Export", 70))

    def test_export_dispatch_does_not_double_count_p_exp(self):
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        slot0 = now_utc.replace(minute=(now_utc.minute // 15) * 15, second=0, microsecond=0)
        slot1 = slot0 + datetime.timedelta(minutes=15)
        mpc = _DummyMPC({
            m.ENT_BAT_SOC: "80.0",
            m.ENT_PRICES: {
                "prices": [
                    {"time": slot0.isoformat(), "price": 3.5},
                    {"time": slot1.isoformat(), "price": 2.0},
                ]
            },
        })
        mpc.solve_lp = lambda *args, **kwargs: (
            [3.0, 0.0], [0.0, 0.0], [4.0, 0.0], [80.0, 70.0, 70.0]
        )
        mpc.run_step({})
        self.assertIn(
            ("select/select_option", {"entity_id": m.ENT_MPC_CMD, "option": "Discharge"}),
            mpc.service_calls,
        )
        self.assertIn(
            ("number/set_value", {"entity_id": m.ENT_MPC_POWER, "value": 4000}),
            mpc.service_calls,
        )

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
        # Cold warmup makes a 5-slot horizon unreachable at -5C from cold, but reachable when warm
        short_prices = [1.5, 1.5, 1.5, 1.5, 4.0]
        short_loads = [2.0] * 5
        self.assertIsNotNone(m.pick_balance_slot(m.E_MIN, short_prices, short_loads, temps_c=[15.0] * 5))
        self.assertIsNone(
            m.pick_balance_slot(m.E_MIN, short_prices, short_loads, temps_c=[-5.0] * 5, warmth_kwh=0.0)
        )
        self.assertIsNotNone(
            m.pick_balance_slot(m.E_MIN, short_prices, short_loads, temps_c=[-5.0] * 5, warmth_kwh=m.WARMUP_MAX_KWH)
        )

    def test_shadow_tracker_grid_arbitrage_and_persistence(self):
        path = os.path.join(tempfile.mkdtemp(), "sh.json")
        sh = m.ShadowTracker(path)
        t0 = datetime.datetime(2027, 1, 1, 2, 0, tzinfo=TZ)
        # Cold start syncs virtual SOC to real SOC
        self.assertEqual(sh.advance(t0.timestamp(), m.SOC_FLOOR_PCT, 0.0, 0.0, 1.0, 0.2, t0), 0.0)
        self.assertAlmostEqual(sh.sim_soc, m.SOC_FLOOR_PCT, places=6)

        # Command shadow to charge at 8 kW (real battery stays idle at 11%)
        sh.record_command("Charge", 11, 100, 8.0, 0.0, 10.0)
        t1 = t0 + datetime.timedelta(minutes=15)
        # House uses 2 kW (0.5 kWh over 15 min) while real battery is idle -> d_imp = 0.5
        self.assertEqual(sh.advance(t1.timestamp(), m.SOC_FLOOR_PCT, 0.5, 0.0, 3.0, 0.5, t1), 0.0)
        ac_chg = 8.0 * 0.25  # 2.0 kWh AC in
        de_chg = ac_chg * m.ETA_CHG
        expected_soc = m.SOC_FLOOR_PCT + (de_chg / m.BAT_CAPACITY_KWH) * 100.0
        self.assertAlmostEqual(sh.sim_soc, expected_soc, places=6)
        self.assertAlmostEqual(sh.sim_imp_kwh, 0.5 + ac_chg, places=6)

        # Now real battery (Tibber) discharges to cover the entire 1.0 kWh house load (d_imp = 0)
        sh.record_command("Discharge", 11, 100, 0.0, 0.0, 10.0)
        t2 = t1 + datetime.timedelta(minutes=15)
        real_dis_int = 1.0 / m.ETA_DIS
        real_soc_t2 = m.SOC_FLOOR_PCT - (real_dis_int / m.BAT_CAPACITY_KWH) * 100.0
        delta = sh.advance(t2.timestamp(), real_soc_t2, 0.5, 0.0, 3.0, 0.5, t2)
        # Shadow covers full 1.0 kWh house load (cost basis 2.0 kWh * 1.0 SEK = 2.0 SEK, rev 1.0 * 3.0)
        ac_dis = 1.0
        out_int = ac_dis / m.ETA_DIS
        expected_delta = ac_dis * 3.0 - (out_int / de_chg) * (ac_chg * 1.0)
        self.assertAlmostEqual(delta, expected_delta, places=4)
        self.assertAlmostEqual(sh.total_sek, expected_delta, places=4)
        self.assertAlmostEqual(sh.discharged_kwh, ac_dis, places=6)

        # Reloading from disk preserves full shadow state and totals
        reloaded = m.ShadowTracker(path)
        self.assertAlmostEqual(reloaded.total_sek, expected_delta, places=4)
        self.assertAlmostEqual(reloaded.sim_soc, sh.sim_soc, places=6)
        self.assertAlmostEqual(reloaded.sim_imp_kwh, sh.sim_imp_kwh, places=6)
        self.assertEqual(reloaded.last_cmd["action"], "Discharge")

    def test_shadow_tracker_pv_surplus_export_hold_and_caps(self):
        path = os.path.join(tempfile.mkdtemp(), "sh2.json")
        sh = m.ShadowTracker(path)
        t0 = datetime.datetime(2027, 6, 1, 10, 0, tzinfo=TZ)
        sh.advance(t0.timestamp(), 50.0, 0.0, 0.0, 2.0, 0.5, t0)

        # Hold keeps sim_soc unchanged even if grid imports
        sh.record_command("Hold", 50, 100, 0.0, 0.0, 10.0)
        t1 = t0 + datetime.timedelta(minutes=15)
        sh.advance(t1.timestamp(), 50.0, 1.0, 0.0, 2.0, 0.5, t1)
        self.assertAlmostEqual(sh.sim_soc, 50.0, places=6)

        # Charge capped by fuse headroom (P_IMP_MAX_KW=12 - net_load=9 -> 3 kW), warmup cap, and soc_max
        sh.record_command("Charge", 11, 100, 10.0, 0.0, 10.0)
        t2 = t1 + datetime.timedelta(minutes=15)
        sh.advance(t2.timestamp(), 50.0, 3.25, 0.0, 2.0, 0.5, t2)  # 2.25 kWh / 0.25 h = 9 kW load
        self.assertAlmostEqual(sh.sim_soc, 50.0 + (3.0 * 0.25 * m.ETA_CHG / m.BAT_CAPACITY_KWH) * 100.0, places=5)

        soc_before_warmup = sh.sim_soc
        sh.record_command("Charge", 11, 100, 10.0, 0.0, 2.0)
        t3 = t2 + datetime.timedelta(minutes=15)
        sh.advance(t3.timestamp(), 50.0, 3.25, 0.0, 2.0, 0.5, t3)  # 0 kW load -> warmup cap 2 kW binds
        self.assertAlmostEqual(
            sh.sim_soc, soc_before_warmup + (2.0 * 0.25 * m.ETA_CHG / m.BAT_CAPACITY_KWH) * 100.0, places=5
        )

        # Charge capped by soc_max
        cap_soc = sh.sim_soc + 1.0
        sh.record_command("Charge", 11, cap_soc, 10.0, 0.0, 10.0)
        t4 = t3 + datetime.timedelta(minutes=15)
        sh.advance(t4.timestamp(), 50.0, 3.25, 0.0, 2.0, 0.5, t4)
        self.assertAlmostEqual(sh.sim_soc, cap_soc, places=5)

        # Discharge (Self-Use) absorbs PV surplus (net_load = -1.0 kWh) valued at prev sell_price (0.50);
        # pass buy=3.0, sell=1.5 at t5 so the upcoming [t5, t6] Export interval uses those prices.
        basis_before_pv = sh.cost_basis_sek
        soc_before_pv = sh.sim_soc
        sh.record_command("Discharge", 11, 100, 0.0, 0.0, 10.0)
        t5 = t4 + datetime.timedelta(minutes=15)
        sh.advance(t5.timestamp(), 50.0, 3.25, 1.0, 3.0, 1.5, t5)  # d_exp = 1.0 kWh PV surplus
        self.assertAlmostEqual(sh.sim_soc, soc_before_pv + (1.0 * m.ETA_CHG / m.BAT_CAPACITY_KWH) * 100.0, places=5)
        self.assertAlmostEqual(sh.cost_basis_sek - basis_before_pv, 1.0 * 0.5, places=6)

        # Export splits revenue between house load (0.5 kWh @ buy=3.0) and grid export (0.5 kWh @ sell=1.5)
        stored_before = sh.stored_kwh
        basis_before_exp = sh.cost_basis_sek
        sh.record_command("Export", 11, 100, 0.0, 4.0, 10.0)
        t6 = t5 + datetime.timedelta(minutes=15)
        # House uses 0.5 kWh (d_imp=+0.5, d_exp=0), shadow exports 1.0 kWh AC -> 0.5 to house, 0.5 to grid
        delta_exp = sh.advance(t6.timestamp(), 50.0, 3.75, 1.0, 3.0, 1.5, t6)
        out_int = 1.0 / m.ETA_DIS
        expected_cost = basis_before_exp * (out_int / stored_before)
        expected_rev = 0.5 * 3.0 + 0.5 * 1.5
        self.assertAlmostEqual(delta_exp, expected_rev - expected_cost, places=4)


if __name__ == "__main__":
    unittest.main()
