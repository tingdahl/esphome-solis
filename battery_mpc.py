import bisect
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
import math
from zoneinfo import ZoneInfo
import appdaemon.plugins.hass.hassapi as hass
import numpy as np
from scipy.optimize import linprog

WEATHER_ENTITY = "weather.smhi_home"
ENT_BAT_SOC = "sensor.energi_solis_inverter_solis_battery_soc"
ENT_BAT_VOLTAGE = "sensor.energi_solis_inverter_solis_battery_voltage"
ENT_BMS_CHG_LIMIT = "sensor.energi_solis_inverter_solis_bms_charge_current_limit"
ENT_BMS_CHG_LIMIT_ALT = "sensor.energi_solis_inverter_solis_bms_charge_current_limit_33206"
ENT_PRICES = "sensor.nordpool_se3_48h_context"
ENT_PLAN = "sensor.battery_mpc_plan"
ENT_SAVINGS = "sensor.battery_mpc_savings"
ENT_SHADOW_SAVINGS = "sensor.battery_mpc_shadow_savings"
ENT_MPC_CMD = "select.energi_solis_inverter_solis_mpc_command"
ENT_MPC_POWER = "number.energi_solis_inverter_solis_mpc_target_power"
ENT_MPC_SOC_MIN = "number.energi_solis_inverter_solis_mpc_soc_min"
ENT_MPC_SOC_MAX = "number.energi_solis_inverter_solis_mpc_soc_max"
ENT_MPC_HEARTBEAT = "button.energi_solis_inverter_solis_mpc_heartbeat"
ENT_MPC_ZERO_EXPORT = "switch.energi_solis_inverter_solis_mpc_zero_export_request"
LOCAL_TZ = ZoneInfo("Europe/Stockholm")

TEMP_MIN_C, TEMP_MAX_C = -40.0, 45.0
PRICE_MIN_SEK, PRICE_MAX_SEK = -20.0, 50.0
CYCLE_COST_MAX = 5.0
MAX_SLOT_STALENESS_S = 1800

BAT_CAPACITY_KWH = 11.52
SOC_FLOOR_PCT = 11.0
SOC_RECOVERY_TRIGGER_PCT = SOC_FLOOR_PCT - 2.0  # 1% deadband at 10%; recover to E_MIN at <= 9%
SOC_CRITICAL_PCT = 6.0                          # recover as soon as physically reachable at <= 6%
FLOOR_RECOVERY_DEADLINE_SLOTS = 96              # recover within 24 h (or end of horizon)
SOC_CEIL_PCT = 100.0
BALANCE_INTERVAL_DAYS = 14.0
BALANCE_FULL_SOC_PCT = 99.0
E_MIN = BAT_CAPACITY_KWH * (SOC_FLOOR_PCT / 100.0)
E_MAX = BAT_CAPACITY_KWH * (SOC_CEIL_PCT / 100.0)
P_CHG_MAX_KW = 10.0
CHARGE_POWER_HEADROOM_FACTOR = 2.0
WARMUP_WARM_TEMP_C = 15.0
WARMUP_MID_TEMP_C = 5.0
WARMUP_COLD_TEMP_C = -5.0
WARMUP_MID_START_KW = 3.0
WARMUP_COLD_START_KW = 1.5
WARMUP_DECAY = 0.88           # per 15-min slot (~80 min half-life)
WARMUP_GAIN_KW_PER_KWH = 2.4  # kW unlocked per kWh of active thermal energy W
WARMUP_MAX_KWH = (P_CHG_MAX_KW - WARMUP_COLD_START_KW) / WARMUP_GAIN_KW_PER_KWH
BMS_LIMIT_VALID_MAX_SOC = 90.0
P_IMP_MAX_KW = 12.0  # 3x230V 20A fuses = 13.8 kW; leave ~1.8 kW phase-imbalance headroom
P_DIS_MAX_KW = 8.0
P_EXP_MAX_KW = 8.0
ETA_CHG = 0.94
ETA_DIS = 0.94
DT = 0.25
PRICE_HISTORY_DAYS = 7
LOAD_SCALE = 1.0

# --- Heat pump price-aware heating load + base load model ---
T_BAL_C = 13.5                 # balance point; above it only standby draw
STANDBY_KWH_DAY = 2.454        # kWh/day at/above T_BAL_C (hot water etc.)
SLOPE_KWH_PER_C = 1.159        # kWh/day per degC below T_BAL_C
SLOPE_BELOW_0_EXTRA = 1.515    # additional kWh/day per degC below 0 degC
DAILY_CAP_KWH = 60.0           # raised: 12 Dec drew >4 kWh/h on NIBE
MAX_SLOT_KW = 5.0              # raised from 3.5 (12 Dec hours of 4.1-4.3 kWh seen)
QUANTILE_WEIGHTS = [1.227, 1.129, 1.046, 0.871, 0.727]
BASE_LOAD_KW = [
    [0.597, 0.767, 0.589, 0.583, 0.598, 0.476, 0.485, 0.599, 0.241, 0.126, 0.089, 0.183,
     0.090, 0.138, 0.099, 0.162, 0.349, 0.683, 0.494, 0.580, 0.930, 0.852, 0.833, 0.619],
    [0.679, 0.643, 0.547, 0.466, 0.537, 0.578, 0.472, 0.562, 0.651, 0.442, 0.300, 0.218,
     0.150, 0.295, 0.402, 0.375, 0.529, 0.802, 0.829, 0.859, 1.127, 0.996, 0.890, 0.901],
]


def daily_hp_kwh(mean_temp_c):
    e = (
        STANDBY_KWH_DAY
        + SLOPE_KWH_PER_C * max(0.0, T_BAL_C - mean_temp_c)
        + SLOPE_BELOW_0_EXTRA * max(0.0, -mean_temp_c)
    )
    return min(DAILY_CAP_KWH, max(0.0, e))


def _rank_quantiles(prices):
    n = len(prices)
    if n < 2:
        return [0.5] * n
    srt = sorted(prices)
    out = []
    for x in prices:
        lo = bisect.bisect_left(srt, x)
        eq = bisect.bisect_right(srt, x) - lo
        out.append((lo + (eq - 1) / 2.0) / (n - 1))
    return out


def _weight(q):
    return QUANTILE_WEIGHTS[min(len(QUANTILE_WEIGHTS) - 1, int(q * len(QUANTILE_WEIGHTS)))]


def _distribute(total_kwh, weights, slot_h, cap_kw):
    """Split total_kwh by weights, cap each slot, redistribute excess."""
    n = len(weights)
    cap = cap_kw * slot_h
    e = [0.0] * n
    free = list(range(n))
    rem = min(total_kwh, cap * n)
    while free and rem > 1e-9:
        ws = sum(weights[i] for i in free) or float(len(free))
        over = False
        for i in free:
            if rem * (weights[i] or 1.0) / ws > cap - e[i] + 1e-12:
                over = True
        if not over:
            for i in free:
                e[i] += rem * (weights[i] or 1.0) / ws
            break
        nxt = []
        for i in free:
            share = rem * (weights[i] or 1.0) / ws
            if share >= cap - e[i]:
                rem -= cap - e[i]
                e[i] = cap
            else:
                nxt.append(i)
        free = nxt
    return e


def estimate_heating_profile_kw(slots, slot_minutes=15, scale=1.0):
    """slots: chronological dicts {temp_c, price, day_key}. Returns kW per slot.
    scale: learned multiplier on the daily heating curve (see LoadLearner.hp_scale)."""
    slot_h = slot_minutes / 60.0
    per_day = defaultdict(list)
    for i, s in enumerate(slots):
        per_day[s["day_key"]].append(i)
    out = [0.0] * len(slots)
    full_day = 24.0 / slot_h
    for idx in per_day.values():
        temps = [slots[i]["temp_c"] for i in idx]
        total = daily_hp_kwh(sum(temps) / len(temps)) * scale * len(idx) / full_day
        q = _rank_quantiles([slots[i]["price"] for i in idx])
        e = _distribute(total, [_weight(x) for x in q], slot_h, MAX_SLOT_KW)
        for i, ei in zip(idx, e):
            out[i] = ei / slot_h
    return out


def estimate_base_load_kw(hour_local, is_weekend=False, profile=None):
    """profile: [[24 weekday], [24 weekend]] learned from the last 2 weeks; else static fallback."""
    table = profile if profile is not None else BASE_LOAD_KW
    return table[1 if is_weekend else 0][int(hour_local) % 24]


# --- Annex heating (low setpoints, driven by input_numbers) ---
# daily kWh = k * max(0, setpoint - outdoor_temp)  [k in kWh/day per degC]
# energy_entity=None -> no energy counter: k stays at the prior and the modelled energy is
# removed from the learned base load. Priors from the 12 Dec dashboard (~3.5 kWh Annex heat
# pump, ~3.5 kWh floor heating in 15 h); the learner replaces them for groups with a counter.
ANNEX_GROUPS = {
    "annex_hp": {"energy_entity": "sensor.varmepump_energy",
                 "setpoint_entity": "input_number.annex_target_temperature", "k0": 0.33},
    "floor_badrum": {"energy_entity": "sensor.badrum_termostat_summation_delivered",
                     "setpoint_entity": "input_number.annex_badrum_hall_target_temperature", "k0": 0.24},
    "floor_hall": {"energy_entity": "sensor.hall_termostat_summation_delivered",
                   "setpoint_entity": "input_number.annex_badrum_hall_target_temperature", "k0": 0.16},
    # "forrad": {"energy_entity": None, "setpoint_entity": "input_number.forrad_temperatur", "k0": ...},
}
ANNEX_PRIOR_DEGDAYS = 3.0      # prior weight (degC*days) when blending k with the learned value
ANNEX_K_MIN_F, ANNEX_K_MAX_F = 0.3, 3.0


def estimate_annex_kw(temp_c, setpoints, k_by_group):
    """Thermostat load: flat kW = sum k * max(0, setpoint - T) / 24."""
    return sum(
        k_by_group[g] * max(0.0, setpoints[g] - temp_c) / 24.0
        for g in ANNEX_GROUPS if g in setpoints
    )


def estimate_annex_profile_kw(slots, setpoints, k_by_group):
    """Distribute each day's Annex heating across slots using within-day price quintiles."""
    per_day = defaultdict(list)
    for i, s in enumerate(slots):
        per_day[s["day_key"]].append(i)
    out = [0.0] * len(slots)
    for idx in per_day.values():
        day_sum = sum(estimate_annex_kw(slots[i]["temp_c"], setpoints, k_by_group) for i in idx)
        if day_sum <= 0.0:
            continue
        weights = [_weight(q) for q in _rank_quantiles([slots[i]["price"] for i in idx])]
        w_sum = sum(weights)
        if w_sum > 0.0:
            for i, w in zip(idx, weights):
                out[i] = day_sum * w / w_sum
    return out


# --- Rolling 2-week learner for base load, heating bias and Annex slopes ---
# True whole-house energy = grid import - export + PV + battery discharge - battery charge.
# (Grid net alone is NOT house load once a battery/PV is behind the meter.)
ENT_IMPORT = "sensor.tibber_cb8158ec4600_1_0_1_8_0"
ENT_EXPORT = "sensor.tibber_cb8158ec4600_1_0_2_8_0"
ENT_PV = "sensor.energi_solis_inverter_solis_pv_lifetime_energy"
ENT_BAT_CHG = "sensor.energi_solis_inverter_solis_battery_charge_total"
ENT_BAT_DIS = "sensor.energi_solis_inverter_solis_battery_discharge_total"
ENT_HP = "sensor.tot_consumption_33824"     # NIBE; verify it matches the dashboard's NIBE bar
ENT_TEMP = "sensor.current_outdoor_temperature_bt1_30002"
LEARN_WINDOW_DAYS = 14
LEARN_PRIOR_SAMPLES = 4.0      # static table counts as this many 15-min samples per bucket
HP_SCALE_MIN, HP_SCALE_MAX, HP_SCALE_MIN_DAYS = 0.8, 1.6, 3
RESIDUAL_T_REF_C = 15.0        # balance point degC for untracked thermostat/electric heating
RESIDUAL_BETA_PRIOR_WEIGHT = 25.0  # ridge penalty (h * degC^2) shrinking beta toward 0
RESIDUAL_BETA_MIN_HOURS = 24.0
RESIDUAL_BETA_MIN_SXX = 10.0   # minimum within-bucket weighted temp variance (h * degC^2)
RESIDUAL_BETA_MAX_KW_PER_C = 0.5


def estimate_residual_heating_kw(temp_c, beta):
    """Untracked temperature-driven load: beta * max(0, RESIDUAL_T_REF_C - temp_c) [kW]."""
    return max(0.0, beta) * max(0.0, RESIDUAL_T_REF_C - temp_c)


def terminal_energy_value(buy_prices: list) -> float:
    """Value (SEK per internal kWh) of energy left in the battery at horizon end.

    Uses the pure median of the supplied rolling price history (typically 7 days
    from PriceHistory) * ETA_DIS, clamped >= 0: smooths out single-day price dips
    and spikes without letting a few extreme hours skew the reference.
    """
    if not buy_prices:
        return 0.0
    srt = sorted(buy_prices)
    mid = len(srt) // 2
    med = srt[mid] if len(srt) % 2 else 0.5 * (srt[mid - 1] + srt[mid])
    return max(0.0, med * ETA_DIS)


def cold_charge_start_kw(temp_c: float) -> float:
    """Initial cold-battery charge cap (kW) before self-heating from charging."""
    if temp_c >= WARMUP_WARM_TEMP_C:
        return P_CHG_MAX_KW
    if temp_c >= WARMUP_MID_TEMP_C:
        frac = (temp_c - WARMUP_MID_TEMP_C) / (WARMUP_WARM_TEMP_C - WARMUP_MID_TEMP_C)
        return WARMUP_MID_START_KW + frac * (P_CHG_MAX_KW - WARMUP_MID_START_KW)
    if temp_c >= WARMUP_COLD_TEMP_C:
        frac = (temp_c - WARMUP_COLD_TEMP_C) / (WARMUP_MID_TEMP_C - WARMUP_COLD_TEMP_C)
        return WARMUP_COLD_START_KW + frac * (WARMUP_MID_START_KW - WARMUP_COLD_START_KW)
    return WARMUP_COLD_START_KW


def dispatch_charge_kw(p_chg_kw: float, net_load_kw: float, warmup_cap_kw=None) -> float:
    """Return charge power to request from the ESP32.

    If the LP hit its 3-phase import planning cap (P_IMP_MAX_KW) or its
    cold-battery warmup cap (warmup_cap_kw), request full P_CHG_MAX_KW so the
    BMS and live 19 A per-phase clamp govern speed as cells warm / loads vary.
    Otherwise give partial charge slots 2x headroom (capped at P_CHG_MAX_KW) to
    recover from BMS cold ramp-up without bursting at full 10 kW on small top-ups.
    """
    if p_chg_kw <= 0.05:
        return p_chg_kw
    if p_chg_kw + net_load_kw >= P_IMP_MAX_KW - 0.05:
        return P_CHG_MAX_KW
    if warmup_cap_kw is not None and p_chg_kw >= warmup_cap_kw - 0.05:
        return P_CHG_MAX_KW
    return min(P_CHG_MAX_KW, p_chg_kw * CHARGE_POWER_HEADROOM_FACTOR)


def map_action_to_solis(action: str, p_chg_kw: float, p_dis_kw: float, soc_min: int, soc_max: int):
    """Map LP action + power to (esp_command, target_power_w, soc_min, soc_max)."""
    round_100w = lambda kw: int(round(max(0.0, kw) * 1000.0 / 100.0) * 100)
    if action == "Charge":
        return "Charge", max(100, min(int(P_CHG_MAX_KW * 1000), round_100w(p_chg_kw))), int(SOC_FLOOR_PCT), int(soc_max)
    if action == "Export":
        return "Discharge", max(100, min(8000, round_100w(p_dis_kw))), int(soc_min), int(SOC_CEIL_PCT)
    if action == "Discharge":
        return "Self-Use", 0, int(soc_min), int(SOC_CEIL_PCT)
    if action == "Hold":
        return "Hold", 0, int(soc_min), int(soc_max)
    return "Self-Use", 0, int(SOC_FLOOR_PCT), int(SOC_CEIL_PCT)


def floor_recovery_plan(e0: float, net_loads_kw: list, temps_c=None,
                        warmth_kwh: float = 0.0, slot0_bms_max_kw=None):
    """Return (e0_lp, e_lower) for LP-native recovery to E_MIN when SOC drops below trigger."""
    n = len(net_loads_kw)
    e_raw = max(0.0, min(E_MAX, e0))
    soc0_pct = (e_raw / BAT_CAPACITY_KWH) * 100.0
    if soc0_pct > SOC_RECOVERY_TRIGGER_PCT:
        return max(E_MIN, e_raw), [E_MIN] * n
    e_reach = e_raw
    w = max(0.0, min(WARMUP_MAX_KWH, float(warmth_kwh)))
    t_earliest = None
    for t in range(n):
        if temps_c is not None:
            cold_t = cold_charge_start_kw(temps_c[t])
            if t == 0 and slot0_bms_max_kw is not None and math.isfinite(slot0_bms_max_kw) and slot0_bms_max_kw > 0.0:
                cold_t = min(cold_t, float(slot0_bms_max_kw))
            warmup_cap_t = min(P_CHG_MAX_KW, cold_t + WARMUP_GAIN_KW_PER_KWH * w)
        else:
            warmup_cap_t = P_CHG_MAX_KW
        max_chg_t = min(warmup_cap_t, max(0.0, P_IMP_MAX_KW - net_loads_kw[t]))
        e_reach = min(E_MAX, e_reach + DT * ETA_CHG * max_chg_t)
        w = min(WARMUP_MAX_KWH, WARMUP_DECAY * w + max_chg_t * DT)
        if e_reach >= E_MIN - 1e-6:
            t_earliest = t
            break
    if t_earliest is None:
        return e_raw, [e_raw] * (n - 1) + [max(e_raw, e_reach - 1e-4)]
    deadline = (
        t_earliest
        if soc0_pct <= SOC_CRITICAL_PCT
        else max(t_earliest, min(n, FLOOR_RECOVERY_DEADLINE_SLOTS) - 1)
    )
    return e_raw, [e_raw if t < deadline else (E_MIN - 1e-4) for t in range(n)]


def pick_balance_slot(e0: float, buy_prices: list, net_loads_kw: list,
                      temps_c=None, warmth_kwh: float = 0.0, slot0_bms_max_kw=None,
                      terminal_prices=None):
    """Pick the cheapest-to-charge slot index before the best peak to reach 100% SOC."""
    n = len(buy_prices)
    if n < 2:
        return None
    if temps_c is not None and len(temps_c) != n:
        raise ValueError(f"temps_c length {len(temps_c)} != horizon length {n}")
    e_cur = max(0.0, min(E_MAX, e0))
    e_need = max(0.0, E_MAX - e_cur)
    if e_need <= 1e-4:
        return 0
    e_reach = e_cur
    w = max(0.0, min(WARMUP_MAX_KWH, float(warmth_kwh)))
    t_earliest = None
    for t in range(n):
        if temps_c is not None:
            cold_t = cold_charge_start_kw(temps_c[t])
            if t == 0 and slot0_bms_max_kw is not None and math.isfinite(slot0_bms_max_kw) and slot0_bms_max_kw > 0.0:
                cold_t = min(cold_t, float(slot0_bms_max_kw))
            warmup_cap_t = min(P_CHG_MAX_KW, cold_t + WARMUP_GAIN_KW_PER_KWH * w)
        else:
            warmup_cap_t = P_CHG_MAX_KW
        max_chg_t = min(warmup_cap_t, max(0.0, P_IMP_MAX_KW - net_loads_kw[t]))
        e_reach = min(E_MAX, e_reach + DT * ETA_CHG * max_chg_t)
        w = min(WARMUP_MAX_KWH, WARMUP_DECAY * w + max_chg_t * DT)
        if e_reach >= E_MAX - 1e-4:
            t_earliest = t
            break
    if t_earliest is None:
        return None
    k_slots = max(1, int(math.ceil(e_need / (DT * ETA_CHG * P_CHG_MAX_KW))))
    v_term_price = terminal_energy_value(terminal_prices if terminal_prices else buy_prices) / ETA_DIS
    best_slot = t_earliest
    best_score = -float("inf")
    for t in range(t_earliest, n):
        cheapest_k = sorted(buy_prices[:t + 1])[:k_slots]
        avg_chg = sum(cheapest_k) / len(cheapest_k)
        best_after = max(buy_prices[t + 1:]) if t + 1 < n else v_term_price
        score = best_after - avg_chg
        if score > best_score:
            best_score = score
            best_slot = t
    return best_slot


class LoadLearner:
    """Samples cumulative energy counters every run, keeps a rolling window on disk."""

    def __init__(self, path, window_days=LEARN_WINDOW_DAYS):
        self.path = path
        self.window_s = window_days * 86400
        self.records = []   # {ts, dt_h, house, hp, temp, h, we, day, g:{grp:{e, x}}}
        self.last = None    # {ts, c: {name: kWh}}
        try:
            with open(path) as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return
            raw_records = data.get("records", [])
            if isinstance(raw_records, list):
                req = ("ts", "dt_h", "house", "hp", "temp", "h", "we", "day")
                for r in raw_records:
                    if not isinstance(r, dict) or not all(k in r for k in req):
                        continue
                    nums = (r["ts"], r["dt_h"], r["house"], r["hp"], r["temp"])
                    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in nums):
                        continue
                    if (
                        r["dt_h"] <= 0
                        or not (TEMP_MIN_C <= r["temp"] <= TEMP_MAX_C)
                        or isinstance(r["h"], bool) or not isinstance(r["h"], int) or not (0 <= r["h"] < 24)
                        or not isinstance(r["we"], bool)
                        or not isinstance(r["day"], str)
                    ):
                        continue
                    self.records.append(r)
            last = data.get("last")
            if (
                isinstance(last, dict)
                and not isinstance(last.get("ts"), bool)
                and isinstance(last.get("ts"), (int, float))
                and math.isfinite(last["ts"])
                and isinstance(last.get("c"), dict)
                and all(
                    not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
                    for v in last["c"].values()
                )
            ):
                self.last = last
        except Exception:
            pass

    def add_sample(self, ts, counters, temp_c, local_dt, setpoints):
        """counters: kWh totals for imp/exp/pv/chg/dis/hp plus 'g_<group>' for metered Annex
        groups. setpoints: {group: degC}. Returns True if a record was added."""
        if (
            isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts)
            or isinstance(temp_c, bool) or not isinstance(temp_c, (int, float))
            or not math.isfinite(temp_c) or not (TEMP_MIN_C <= temp_c <= TEMP_MAX_C)
            or not isinstance(counters, dict)
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in counters.values()
            )
        ):
            return False
        prev, self.last = self.last, {"ts": ts, "c": counters}
        added = False
        if prev is not None and set(prev["c"]) == set(counters):
            dt_h = (ts - prev["ts"]) / 3600.0
            d = {k: counters[k] - prev["c"][k] for k in counters}
            # guard: gaps, restarts, counter resets/glitches
            if 0.02 <= dt_h <= 0.5 and all(v >= -1e-6 for v in d.values()):
                house = d["imp"] - d["exp"] + d["pv"] + d["dis"] - d["chg"]
                if house >= 0 and d["hp"] <= house + 0.05 and house / dt_h < 25:
                    mid = local_dt - (local_dt - local_dt.fromtimestamp(prev["ts"], local_dt.tzinfo)) / 2
                    g = {}
                    for name, sp in setpoints.items():
                        g[name] = {"e": d.get("g_" + name),
                                   "x": max(0.0, sp - temp_c) * dt_h / 24.0}
                    self.records.append({
                        "ts": ts, "dt_h": dt_h, "house": house, "hp": d["hp"],
                        "temp": temp_c, "h": mid.hour, "we": mid.weekday() >= 5,
                        "day": mid.strftime("%Y-%m-%d"), "g": g,
                    })
                    added = True
        cutoff = ts - self.window_s
        self.records = [r for r in self.records if r["ts"] >= cutoff]
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({"records": self.records, "last": self.last}, fh)
            os.replace(tmp, self.path)
        except Exception:
            pass
        return added

    def annex_k(self):
        """kWh/day per degC for each Annex group: learned (blended with prior) if metered."""
        out = {}
        for name, cfg in ANNEX_GROUPS.items():
            k0 = cfg["k0"]
            if cfg["energy_entity"] is None:
                out[name] = k0
                continue
            se = sx = 0.0
            for r in self.records:
                gr = r.get("g", {}).get(name)
                if gr and gr["e"] is not None:
                    se += gr["e"]
                    sx += gr["x"]
            k = (se + k0 * ANNEX_PRIOR_DEGDAYS) / (sx + ANNEX_PRIOR_DEGDAYS)
            out[name] = max(k0 * ANNEX_K_MIN_F, min(k0 * ANNEX_K_MAX_F, k))
        return out

    def residual_model(self):
        """Decompose (house - NIBE - Annex) kW into hourly base load + beta * max(0, T_ref - T).

        Uses fixed-effects WLS within each (is_weekend, hour) bucket so diurnal shape
        does not bias beta, then subtracts beta * x from each sample before averaging.
        Returns ([[24 weekday], [24 weekend]], beta_kw_per_c).
        """
        ks = self.annex_k()
        samples = []
        bucket_w = defaultdict(float)
        bucket_wx = defaultdict(float)
        bucket_wy = defaultdict(float)
        total_hours = 0.0

        for r in self.records:
            w = r["dt_h"]
            if w <= 0:
                continue
            annex = 0.0
            for name, gr in r.get("g", {}).items():
                annex += gr["e"] if gr["e"] is not None else ks.get(name, 0.0) * gr["x"]
            y = max(0.0, r["house"] - r["hp"] - annex) / w
            x = max(0.0, RESIDUAL_T_REF_C - r["temp"])
            key = (r["we"], r["h"])
            samples.append((key, w, x, y))
            bucket_w[key] += w
            bucket_wx[key] += w * x
            bucket_wy[key] += w * y
            total_hours += w

        sxx = sxy = 0.0
        for key, w, x, y in samples:
            bw = bucket_w[key]
            dx = x - bucket_wx[key] / bw
            dy = y - bucket_wy[key] / bw
            sxx += w * dx * dx
            sxy += w * dx * dy

        if total_hours >= RESIDUAL_BETA_MIN_HOURS and sxx >= RESIDUAL_BETA_MIN_SXX:
            beta = sxy / (sxx + RESIDUAL_BETA_PRIOR_WEIGHT)
            beta = max(0.0, min(RESIDUAL_BETA_MAX_KW_PER_C, beta))
        else:
            beta = 0.0

        base_sums = defaultdict(float)
        for key, w, x, y in samples:
            base_sums[key] += w * (y - beta * x)

        k_h = LEARN_PRIOR_SAMPLES * 0.25
        out = []
        for we in (False, True):
            row = []
            for h in range(24):
                prior = BASE_LOAD_KW[1 if we else 0][h]
                key = (we, h)
                val = (base_sums[key] + prior * k_h) / (bucket_w[key] + k_h)
                row.append(max(0.0, val))
            out.append(row)
        return out, beta

    def base_profile(self):
        """Mean residual base load kW per [weekend][hour] after removing thermal slope."""
        return self.residual_model()[0]

    def hp_scale(self):
        """Actual / modelled daily NIBE energy over complete days in the window."""
        days = defaultdict(lambda: [0.0, 0.0, 0.0])  # hours, hp kWh, temp*hours
        for r in self.records:
            a = days[r["day"]]
            a[0] += r["dt_h"]
            a[1] += r["hp"]
            a[2] += r["temp"] * r["dt_h"]
        act = mod = 0.0
        n = 0
        for hrs, hp, th in days.values():
            if hrs >= 20.0:
                act += hp * 24.0 / hrs
                mod += daily_hp_kwh(th / hrs)
                n += 1
        if n < HP_SCALE_MIN_DAYS or mod <= 0:
            return 1.0
        return max(HP_SCALE_MIN, min(HP_SCALE_MAX, act / mod))


class SavingsTracker:
    """Tracks realized battery arbitrage savings in SEK (accounts for ETA_CHG/ETA_DIS, no hurdle)."""

    def __init__(self, path):
        self.path = path
        self.total_sek = 0.0
        self.today_sek = 0.0
        self.today_key = ""
        self.month_sek = 0.0
        self.month_key = ""
        self.stored_kwh = 0.0
        self.cost_basis_sek = 0.0
        self.discharged_kwh = 0.0
        self.last_full_ts = None
        self.last = None
        try:
            with open(path) as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return
            for attr in ("total_sek", "today_sek", "month_sek", "stored_kwh", "cost_basis_sek", "discharged_kwh"):
                v = data.get(attr, 0.0)
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v):
                    setattr(self, attr, float(v))
            if isinstance(data.get("today_key"), str):
                self.today_key = data["today_key"]
            if isinstance(data.get("month_key"), str):
                self.month_key = data["month_key"]
            lf = data.get("last_full_ts")
            if not isinstance(lf, bool) and isinstance(lf, (int, float)) and math.isfinite(lf):
                self.last_full_ts = float(lf)
            last = data.get("last")
            req = ("ts", "soc", "buy", "sell", "imp", "exp")
            if isinstance(last, dict) and all(
                not isinstance(last.get(k), bool)
                and isinstance(last.get(k), (int, float))
                and math.isfinite(last[k])
                for k in req
            ):
                self.last = {k: float(last[k]) for k in req}
        except Exception:
            pass

    def _save(self):
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({
                    "total_sek": self.total_sek,
                    "today_sek": self.today_sek,
                    "today_key": self.today_key,
                    "month_sek": self.month_sek,
                    "month_key": self.month_key,
                    "stored_kwh": self.stored_kwh,
                    "cost_basis_sek": self.cost_basis_sek,
                    "discharged_kwh": self.discharged_kwh,
                    "last_full_ts": self.last_full_ts,
                    "last": self.last,
                }, fh)
            os.replace(tmp, self.path)
        except Exception:
            pass

    def update(self, ts, soc_pct, buy_price, sell_price, imp_kwh, exp_kwh, local_dt):
        """Update inventory cost basis on charge and book realized SEK savings on discharge."""
        day_key = local_dt.strftime("%Y-%m-%d")
        month_key = local_dt.strftime("%Y-%m")
        if self.today_key != day_key:
            self.today_key = day_key
            self.today_sek = 0.0
        if self.month_key != month_key:
            self.month_key = month_key
            self.month_sek = 0.0

        vals = (ts, soc_pct, buy_price, sell_price, imp_kwh, exp_kwh)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals):
            return 0.0
        if not (0.0 <= soc_pct <= 100.0):
            return 0.0

        sample = {"ts": float(ts), "soc": float(soc_pct), "buy": float(buy_price),
                  "sell": float(sell_price), "imp": float(imp_kwh), "exp": float(exp_kwh)}

        if self.last_full_ts is None or soc_pct >= BALANCE_FULL_SOC_PCT:
            self.last_full_ts = float(ts)

        if self.last is None:
            self.stored_kwh = max(0.0, (soc_pct - SOC_FLOOR_PCT) / 100.0 * BAT_CAPACITY_KWH)
            self.cost_basis_sek = self.stored_kwh * (buy_price / ETA_CHG)
            self.last = sample
            self._save()
            return 0.0

        prev = self.last
        dt_h = (ts - prev["ts"]) / 3600.0
        self.last = sample
        delta_sek = 0.0

        if 0.02 <= dt_h <= 1.0:
            p_buy, p_sell = prev["buy"], prev["sell"]
            d_imp = max(0.0, imp_kwh - prev["imp"])
            d_exp = max(0.0, exp_kwh - prev["exp"])
            de = ((soc_pct - prev["soc"]) / 100.0) * BAT_CAPACITY_KWH

            if de > 1e-6:
                ac_in = de / ETA_CHG
                from_grid = min(ac_in, d_imp)
                from_pv = ac_in - from_grid
                self.stored_kwh += de
                self.cost_basis_sek += from_grid * p_buy + from_pv * p_sell
            elif de < -1e-6:
                out_int = -de
                ac_out = out_int * ETA_DIS
                to_grid = min(ac_out, d_exp)
                to_house = ac_out - to_grid
                revenue = to_house * p_buy + to_grid * p_sell
                if self.stored_kwh > 1e-6:
                    frac = min(1.0, out_int / self.stored_kwh)
                    used_cost = self.cost_basis_sek * frac
                    self.stored_kwh = max(0.0, self.stored_kwh - out_int)
                    self.cost_basis_sek = max(0.0, self.cost_basis_sek - used_cost)
                else:
                    used_cost = (out_int / ETA_CHG) * p_buy
                delta_sek = revenue - used_cost
                self.total_sek += delta_sek
                self.today_sek += delta_sek
                self.month_sek += delta_sek
                self.discharged_kwh += ac_out

        self._save()
        return delta_sek

    def days_since_full(self, ts: float) -> float:
        if self.last_full_ts is None:
            return 0.0
        return max(0.0, (ts - self.last_full_ts) / 86400.0)


class ShadowTracker(SavingsTracker):
    """Counterfactual MPC simulator & savings tracker on the real load/PV/prices."""

    def __init__(self, path):
        self.sim_soc = None
        self.warmth_kwh = 0.0
        self.sim_imp_kwh = 0.0
        self.sim_exp_kwh = 0.0
        self.last_real = None
        self.last_cmd = None
        super().__init__(path)
        try:
            with open(path) as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return
            soc = data.get("sim_soc")
            if (
                not isinstance(soc, bool)
                and isinstance(soc, (int, float))
                and math.isfinite(soc)
                and 0.0 <= soc <= 100.0
            ):
                self.sim_soc = float(soc)
            wk = data.get("warmth_kwh", 0.0)
            if not isinstance(wk, bool) and isinstance(wk, (int, float)) and math.isfinite(wk):
                self.warmth_kwh = max(0.0, min(WARMUP_MAX_KWH, float(wk)))
            for attr in ("sim_imp_kwh", "sim_exp_kwh"):
                v = data.get(attr, 0.0)
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0:
                    setattr(self, attr, float(v))
            lr = data.get("last_real")
            req_real = ("ts", "soc", "imp", "exp")
            if isinstance(lr, dict) and all(
                not isinstance(lr.get(k), bool)
                and isinstance(lr.get(k), (int, float))
                and math.isfinite(lr[k])
                for k in req_real
            ):
                self.last_real = {k: float(lr[k]) for k in req_real}
            lc = data.get("last_cmd")
            req_cmd = ("soc_min", "soc_max", "charge_kw", "export_kw", "warmup_cap_kw")
            if (
                isinstance(lc, dict)
                and isinstance(lc.get("action"), str)
                and all(
                    not isinstance(lc.get(k), bool)
                    and isinstance(lc.get(k), (int, float))
                    and math.isfinite(lc[k])
                    for k in req_cmd
                )
            ):
                self.last_cmd = {"action": lc["action"], **{k: float(lc[k]) for k in req_cmd}}
        except Exception:
            pass

    def _save(self):
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({
                    "total_sek": self.total_sek,
                    "today_sek": self.today_sek,
                    "today_key": self.today_key,
                    "month_sek": self.month_sek,
                    "month_key": self.month_key,
                    "stored_kwh": self.stored_kwh,
                    "cost_basis_sek": self.cost_basis_sek,
                    "discharged_kwh": self.discharged_kwh,
                    "last_full_ts": self.last_full_ts,
                    "last": self.last,
                    "sim_soc": self.sim_soc,
                    "warmth_kwh": self.warmth_kwh,
                    "sim_imp_kwh": self.sim_imp_kwh,
                    "sim_exp_kwh": self.sim_exp_kwh,
                    "last_real": self.last_real,
                    "last_cmd": self.last_cmd,
                }, fh)
            os.replace(tmp, self.path)
        except Exception:
            pass

    def advance(self, ts, real_soc, imp_kwh, exp_kwh, buy_price, sell_price, local_dt):
        """Advance virtual SOC over the elapsed interval using realized net house load."""
        vals = (ts, real_soc, imp_kwh, exp_kwh, buy_price, sell_price)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals):
            return 0.0
        if not (0.0 <= real_soc <= 100.0):
            return 0.0

        cur_real = {"ts": float(ts), "soc": float(real_soc), "imp": float(imp_kwh), "exp": float(exp_kwh)}
        if self.sim_soc is None or self.last_real is None:
            self.sim_soc = float(real_soc)
            self.warmth_kwh = 0.0
            self.sim_imp_kwh = 0.0
            self.sim_exp_kwh = 0.0
            self.last_real = cur_real
            return super().update(
                ts, self.sim_soc, buy_price, sell_price, self.sim_imp_kwh, self.sim_exp_kwh, local_dt
            )

        prev_real = self.last_real
        self.last_real = cur_real
        dt_s = float(ts) - prev_real["ts"]
        dt_h = dt_s / 3600.0

        if (
            0.02 <= dt_h <= 1.0
            and (imp_kwh - prev_real["imp"]) >= -1e-6
            and (exp_kwh - prev_real["exp"]) >= -1e-6
        ):
            d_imp = max(0.0, imp_kwh - prev_real["imp"])
            d_exp = max(0.0, exp_kwh - prev_real["exp"])
            de_real = ((real_soc - prev_real["soc"]) / 100.0) * BAT_CAPACITY_KWH
            bat_ac_net = -(de_real / ETA_CHG) if de_real > 0.0 else (-de_real) * ETA_DIS
            net_load_kwh = max(-P_EXP_MAX_KW * dt_h, min(25.0 * dt_h, d_imp - d_exp + bat_ac_net))
            net_load_kw = net_load_kwh / dt_h

            self.warmth_kwh = max(0.0, min(WARMUP_MAX_KWH, self.warmth_kwh * (WARMUP_DECAY ** (dt_s / 900.0))))

            cmd = self.last_cmd
            action = cmd["action"] if cmd is not None else "Hold"
            de_sim = 0.0
            sim_net_grid = net_load_kwh

            if action == "Charge":
                max_chg_kw = min(cmd["charge_kw"], cmd["warmup_cap_kw"], max(0.0, P_IMP_MAX_KW - net_load_kw))
                max_int_add = max(0.0, (cmd["soc_max"] - self.sim_soc) / 100.0 * BAT_CAPACITY_KWH)
                ac_chg = min(max_chg_kw * dt_h, max_int_add / ETA_CHG)
                de_sim = ac_chg * ETA_CHG
                sim_net_grid = net_load_kwh + ac_chg
            elif action == "Discharge":
                if net_load_kwh > 0.0:
                    max_int_out = max(0.0, (self.sim_soc - cmd["soc_min"]) / 100.0 * BAT_CAPACITY_KWH)
                    ac_dis = min(net_load_kwh, P_DIS_MAX_KW * dt_h, max_int_out * ETA_DIS)
                    de_sim = -ac_dis / ETA_DIS
                    sim_net_grid = net_load_kwh - ac_dis
                else:
                    max_int_add = max(0.0, (cmd["soc_max"] - self.sim_soc) / 100.0 * BAT_CAPACITY_KWH)
                    ac_chg = min(-net_load_kwh, cmd["warmup_cap_kw"] * dt_h, max_int_add / ETA_CHG)
                    de_sim = ac_chg * ETA_CHG
                    sim_net_grid = net_load_kwh + ac_chg
            elif action == "Export":
                max_int_out = max(0.0, (self.sim_soc - cmd["soc_min"]) / 100.0 * BAT_CAPACITY_KWH)
                ac_dis = min(min(P_DIS_MAX_KW, cmd["export_kw"]) * dt_h, max_int_out * ETA_DIS)
                de_sim = -ac_dis / ETA_DIS
                sim_net_grid = net_load_kwh - ac_dis

            self.sim_soc = max(0.0, min(SOC_CEIL_PCT, self.sim_soc + (de_sim / BAT_CAPACITY_KWH) * 100.0))
            if de_sim > 0.0:
                self.warmth_kwh = max(0.0, min(WARMUP_MAX_KWH, self.warmth_kwh + de_sim / ETA_CHG))
            self.sim_imp_kwh += max(0.0, sim_net_grid)
            self.sim_exp_kwh += max(0.0, -sim_net_grid)

        return super().update(
            ts, self.sim_soc, buy_price, sell_price, self.sim_imp_kwh, self.sim_exp_kwh, local_dt
        )

    def record_command(self, action, soc_min, soc_max, charge_kw, export_kw, warmup_cap_kw):
        self.last_cmd = {
            "action": str(action),
            "soc_min": float(soc_min),
            "soc_max": float(soc_max),
            "charge_kw": float(charge_kw),
            "export_kw": float(export_kw),
            "warmup_cap_kw": float(warmup_cap_kw),
        }
        self._save()


class PriceHistory:
    """Persists a rolling window of 15-minute all-in buy prices on disk."""

    def __init__(self, path, window_days=PRICE_HISTORY_DAYS):
        self.path = path
        self.window_s = window_days * 86400
        self.slots = {}  # {int_epoch_s: float_buy_price}
        try:
            with open(path) as fh:
                data = json.load(fh)
            raw_slots = data.get("slots", {}) if isinstance(data, dict) else {}
            if isinstance(raw_slots, dict):
                for k, v in raw_slots.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        continue
                    try:
                        ts = int(k)
                        price = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(price) and PRICE_MIN_SEK <= price <= PRICE_MAX_SEK:
                        self.slots[ts] = price
        except Exception:
            pass

    def _save(self):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as fh:
                json.dump({"slots": {str(k): v for k, v in self.slots.items()}}, fh)
            os.replace(tmp, self.path)
        except Exception:
            pass

    def update(self, now_ts: float, slot_prices_by_dt: dict) -> list:
        changed = False
        for dt_utc, price in slot_prices_by_dt.items():
            if isinstance(price, bool) or not isinstance(price, (int, float)):
                continue
            p = float(price)
            if not math.isfinite(p) or not (PRICE_MIN_SEK <= p <= PRICE_MAX_SEK):
                continue
            ts = int(dt_utc.timestamp())
            if self.slots.get(ts) != p:
                self.slots[ts] = p
                changed = True
        cutoff = int(now_ts - self.window_s)
        stale = [ts for ts in self.slots if ts < cutoff]
        for ts in stale:
            del self.slots[ts]
            changed = True
        if changed:
            self._save()
        return [p for _, p in sorted(self.slots.items())]


# --- Clear-sky maximum PV output model (Uddevalla) ---
_LAT, _LON = 58.3455, 11.9440
_A, _K, _C, _TILT, _PAZ = 4709.42, 0.0899577, 0.184167, 9.31728, 223.105
_SA, _SE = 18.0, 5.5
_RBF = (
    (50, -2, -0.16572),
    (50, 3, -0.00000),
    (50, 8, -0.15652),
    (70, -2, -0.50517),
    (70, 3, 0.35058),
    (70, 8, -0.29063),
    (70, 13, 0.21248),
    (70, 18, -0.60000),
    (70, 23, -0.60000),
    (90, 3, -0.46589),
    (90, 8, 0.60000),
    (90, 13, -0.39705),
    (90, 18, 0.54638),
    (90, 23, 0.33140),
    (90, 28, 0.32558),
    (90, 33, -0.50746),
    (110, 3, 0.60000),
    (110, 8, -0.48985),
    (110, 13, -0.16646),
    (110, 18, -0.60000),
    (110, 23, -0.60000),
    (110, 28, 0.08135),
    (110, 33, 0.01191),
    (110, 38, -0.09326),
    (110, 43, 0.31535),
    (130, -2, -0.60000),
    (130, 3, -0.03640),
    (130, 8, -0.50367),
    (130, 13, 0.60000),
    (130, 18, 0.60000),
    (130, 23, 0.60000),
    (130, 28, -0.10927),
    (130, 33, 0.27407),
    (130, 38, -0.19493),
    (130, 43, 0.17259),
    (130, 48, -0.60000),
    (130, 53, 0.18827),
    (150, -2, -0.36296),
    (150, 3, 0.60000),
    (150, 8, -0.48490),
    (150, 13, -0.37007),
    (150, 18, 0.13668),
    (150, 23, -0.60000),
    (150, 28, -0.09295),
    (150, 38, 0.11992),
    (150, 43, -0.19830),
    (150, 48, 0.60000),
    (150, 53, -0.16643),
    (170, 3, -0.60000),
    (170, 8, 0.10060),
    (170, 13, 0.17271),
    (170, 18, -0.60000),
    (170, 23, 0.51893),
    (170, 43, 0.16381),
    (170, 48, -0.39641),
    (170, 53, 0.10075),
    (190, 3, -0.42983),
    (190, 8, -0.07191),
    (190, 13, 0.21682),
    (190, 18, -0.60000),
    (190, 28, -0.13054),
    (190, 33, 0.14867),
    (190, 43, 0.00505),
    (190, 48, 0.29773),
    (190, 53, -0.08287),
    (210, 3, -0.07531),
    (210, 8, -0.11849),
    (210, 13, -0.32834),
    (210, 18, 0.00387),
    (210, 23, 0.60000),
    (210, 28, -0.39321),
    (210, 33, 0.06169),
    (210, 38, 0.13146),
    (210, 43, -0.15812),
    (210, 48, -0.12406),
    (210, 53, 0.09403),
    (230, 3, 0.15880),
    (230, 8, -0.55040),
    (230, 13, 0.60000),
    (230, 18, -0.54073),
    (230, 23, -0.60000),
    (230, 28, 0.18863),
    (230, 33, 0.47479),
    (230, 38, -0.57581),
    (230, 43, 0.60000),
    (230, 48, -0.17052),
    (250, 3, -0.29755),
    (250, 8, -0.46839),
    (250, 13, 0.04290),
    (250, 18, -0.53192),
    (250, 23, 0.60000),
    (250, 28, 0.20551),
    (250, 33, -0.60000),
    (250, 38, 0.43906),
    (250, 43, -0.34983),
    (270, 3, -0.14832),
    (270, 8, 0.24778),
    (270, 13, 0.28657),
    (270, 18, 0.01089),
    (270, 23, 0.22508),
    (270, 28, -0.60000),
    (270, 33, 0.37897),
    (290, 3, 0.21285),
    (290, 8, -0.60000),
    (290, 13, 0.30037),
    (290, 18, -0.60000),
    (310, 3, 0.31941),
    (310, 8, -0.60000),
    (310, 13, 0.07398),
)
_JD_2025_01_01 = 2460676.5
_SUB = (60, 210, 360, 510, 660, 810)


def _sun(jd):
    n = jd - 2451545.0
    L = math.radians((280.460 + 0.9856474 * n) % 360)
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.020) * math.sin(2 * g)
    eps = math.radians(23.439 - 0.0000004 * n)
    dec = math.asin(math.sin(eps) * math.sin(lam))
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24
    ha = math.radians((gmst * 15 + _LON) % 360) - ra
    la = math.radians(_LAT)
    el = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha))
    az = math.atan2(
        -math.sin(ha) * math.cos(dec),
        math.cos(la) * math.sin(dec) - math.sin(la) * math.cos(dec) * math.cos(ha),
    )
    return math.degrees(el), math.degrees(az) % 360


def _power(el, az):
    if el <= 0:
        return 0.0
    e = math.radians(max(el, 0.01))
    a = math.radians(az)
    am = 1 / (math.sin(e) + 0.50572 * (el + 6.07995) ** -1.6364)
    dni = _A * math.exp(-_K * am)
    t, pz = math.radians(_TILT), math.radians(_PAZ)
    cosi = math.sin(e) * math.cos(t) + math.cos(e) * math.sin(t) * math.cos(a - pz)
    base = dni * max(cosi, 0.0) + _C * dni * (1 + math.cos(t)) / 2 * math.sqrt(math.sin(e))
    corr = 1.0
    for ca, ce, w in _RBF:
        corr += w * math.exp(-0.5 * (((az - ca) / _SA) ** 2 + ((el - ce) / _SE) ** 2))
    return max(base * corr, 0.0)


def pmax(day_in_year):
    d = int(day_in_year)
    if not 1 <= d <= 366:
        raise ValueError("day_in_year must be in 1..366")
    out = []
    for q in range(96):
        tot = 0.0
        for s in _SUB:
            el, az = _sun(_JD_2025_01_01 + (d - 1) + (q * 900 + s) / 86400.0)
            tot += _power(el, az)
        out.append(tot / len(_SUB))
    return out


class BatteryMPC(hass.Hass):
    def initialize(self):
        self._pmax_cache = {}
        self._warmth_kwh = 0.0
        self._last_warmth_ts = None
        self._last_warmth_soc = None
        app_dir = os.path.dirname(os.path.abspath(__file__))
        self.learner = LoadLearner(os.path.join(app_dir, "load_learner.json"))
        self.savings = SavingsTracker(os.path.join(app_dir, "battery_savings.json"))
        self.shadow = ShadowTracker(os.path.join(app_dir, "battery_shadow.json"))
        self.price_history = PriceHistory(os.path.join(app_dir, "price_history.json"))
        self.run_in(self.run_step, 5)
        for minute in (0, 15, 30, 45):
            self.run_hourly(self.run_step, f"00:{minute:02d}:00")

    def floor_15min(self, dt: datetime) -> datetime:
        return dt.replace(minute=(dt.minute // 15) * 15, second=0, microsecond=0)

    def read_float(self, entity_id: str, default: float, attribute: str = None) -> float:
        val = self.get_state(entity_id, attribute=attribute)
        if val in (None, "unknown", "unavailable", "") or isinstance(val, bool):
            return default
        try:
            v = float(val)
        except (TypeError, ValueError):
            return default
        return v if math.isfinite(v) else default

    def read_bms_max_charge_kw(self, real_soc: float):
        """Return live BMS charge limit (kW) below CV taper SOC, or None if unavailable."""
        if real_soc >= BMS_LIMIT_VALID_MAX_SOC:
            return None
        bat_v = self.read_float(ENT_BAT_VOLTAGE, float("nan"))
        if not math.isfinite(bat_v) or not (100.0 <= bat_v <= 800.0):
            return None
        lim_a = None
        for eid in (ENT_BMS_CHG_LIMIT, ENT_BMS_CHG_LIMIT_ALT):
            val = self.read_float(eid, float("nan"))
            if math.isfinite(val) and val > 0.1:
                lim_a = val
                break
        if lim_a is None:
            return None
        kw = (lim_a * bat_v) / 1000.0
        if kw < 0.5:
            return None
        return min(P_CHG_MAX_KW, kw)

    def read_kwh(self, entity_id: str) -> float:
        val = self.get_state(entity_id)
        if val in (None, "unknown", "unavailable", "") or isinstance(val, bool):
            raise ValueError(f"{entity_id} unavailable")
        try:
            v = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{entity_id} invalid float: {val!r}") from exc
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{entity_id} out of range: {v}")
        unit = self.get_state(entity_id, attribute="unit_of_measurement")
        if unit == "Wh":
            v /= 1000.0
        elif unit == "MWh":
            v *= 1000.0
        return v

    def read_setpoints(self) -> dict:
        return {
            name: self.read_float(cfg["setpoint_entity"], float("nan"))
            for name, cfg in ANNEX_GROUPS.items()
        }

    def learn_sample(self, temp_c: float, setpoints: dict):
        try:
            counters = {
                "imp": self.read_kwh(ENT_IMPORT), "exp": self.read_kwh(ENT_EXPORT),
                "pv": self.read_kwh(ENT_PV), "chg": self.read_kwh(ENT_BAT_CHG),
                "dis": self.read_kwh(ENT_BAT_DIS), "hp": self.read_kwh(ENT_HP),
            }
            for name, cfg in ANNEX_GROUPS.items():
                if cfg["energy_entity"]:
                    counters["g_" + name] = self.read_kwh(cfg["energy_entity"])
            if any(math.isnan(v) for v in setpoints.values()):
                raise ValueError("Annex setpoint unavailable")
        except Exception as exc:
            self.log(f"Load learner: inputs unavailable ({exc})", level="WARNING")
            self.learner.last = None  # do not bridge across an outage
            return
        self.learner.add_sample(time.time(), counters, temp_c, datetime.now(LOCAL_TZ), setpoints)

    def fetch_smhi_hourly(self, fallback_cloud_factor: float) -> dict:
        """Return {(year, month, day, hour_utc): {'cloud_factor': float, 'temp_c': float}}."""
        hourly = {}
        try:
            resp = self.call_service(
                "weather/get_forecasts",
                entity_id=WEATHER_ENTITY,
                type="hourly",
            )
            if not isinstance(resp, dict):
                return hourly
            forecast_list = (
                resp.get("result", {})
                .get("response", {})
                .get(WEATHER_ENTITY, {})
                .get("forecast", [])
            )
            if not isinstance(forecast_list, list):
                return hourly
            for item in forecast_list:
                if not isinstance(item, dict):
                    continue
                try:
                    dt_str = item.get("datetime")
                    if dt_str is None:
                        continue
                    dt = datetime.fromisoformat(dt_str)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    dt_utc = dt.astimezone(timezone.utc)

                    cov = item.get("cloud_coverage")
                    if cov is not None:
                        cov_f = float(cov)
                        if math.isfinite(cov_f):
                            cov_frac = max(0.0, min(1.0, cov_f / 100.0))
                            cloud_factor = (1.0 - 0.75 * (cov_frac ** 1.3)) * fallback_cloud_factor
                        else:
                            cloud_factor = fallback_cloud_factor
                    else:
                        cloud_factor = fallback_cloud_factor

                    temp_c = None
                    if item.get("temperature") is not None:
                        t_val = float(item["temperature"])
                        if math.isfinite(t_val) and TEMP_MIN_C <= t_val <= TEMP_MAX_C:
                            temp_c = t_val

                    hourly[(dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour)] = {
                        "cloud_factor": cloud_factor,
                        "temp_c": temp_c,
                    }
                except (TypeError, ValueError):
                    continue
        except Exception as exc:
            self.log(f"SMHI forecast fetch failed, using fallback values: {exc}", level="WARNING")
        return hourly

    def get_solar_kw(self, dt_utc: datetime, smhi_hourly: dict, fallback_factor: float) -> float:
        doy = dt_utc.timetuple().tm_yday
        if doy not in self._pmax_cache:
            if len(self._pmax_cache) > 3:
                self._pmax_cache.clear()
            self._pmax_cache[doy] = pmax(doy)
        utc_slot = dt_utc.hour * 4 + (dt_utc.minute // 15)
        entry = smhi_hourly.get((dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour))
        factor = entry["cloud_factor"] if entry is not None else fallback_factor
        return (self._pmax_cache[doy][utc_slot] / 1000.0) * factor

    def solve_lp(self, e0: float, buy_prices: list, sell_prices: list, net_loads_kw: list, cycle_cost: float,
                 balance_slot=None, terminal_prices=None, temps_c=None, warmth_kwh: float = 0.0,
                 slot0_bms_max_kw=None):
        n = len(buy_prices)
        if n < 2 or len(sell_prices) != n or len(net_loads_kw) != n:
            raise ValueError(f"Invalid LP horizon length: {n}")
        if (
            not math.isfinite(e0)
            or not math.isfinite(cycle_cost)
            or not all(math.isfinite(x) for x in buy_prices)
            or not all(math.isfinite(x) for x in sell_prices)
            or not all(math.isfinite(x) for x in net_loads_kw)
        ):
            raise ValueError("Non-finite input passed to solve_lp")
        if terminal_prices is not None and (
            not terminal_prices or not all(math.isfinite(x) for x in terminal_prices)
        ):
            raise ValueError("Invalid terminal_prices passed to solve_lp")
        if temps_c is not None:
            if len(temps_c) != n or not all(math.isfinite(x) for x in temps_c):
                raise ValueError("Invalid temps_c passed to solve_lp")
            if not math.isfinite(warmth_kwh) or warmth_kwh < 0.0:
                raise ValueError("Invalid warmth_kwh passed to solve_lp")
        e0_lp, e_lower = floor_recovery_plan(
            e0, net_loads_kw, temps_c=temps_c, warmth_kwh=warmth_kwh, slot0_bms_max_kw=slot0_bms_max_kw
        )

        # Decision variables per slot t:
        # [0..n-1]     P_imp(t): grid import (kW)
        # [n..2n-1]    P_exp(t): grid export (kW)
        # [2n..3n-1]   P_chg(t): battery charge (kW)
        # [3n..4n-1]   P_dis(t): battery discharge (kW)
        # Terminal energy E_end = e0_lp + sum(DT * (ETA_CHG * P_chg - P_dis / ETA_DIS));
        # subtracting v_term * E_end values leftover stored energy at horizon end.
        v_term = terminal_energy_value(terminal_prices if terminal_prices is not None else buy_prices)
        half_cycle = 0.5 * cycle_cost
        c = np.zeros(4 * n)
        for t in range(n):
            c[t] = buy_prices[t] * DT
            c[n + t] = -sell_prices[t] * DT
            c[2 * n + t] = (half_cycle - v_term * ETA_CHG) * DT
            c[3 * n + t] = (half_cycle + v_term / ETA_DIS) * DT

        # Power balance: P_imp(t) - P_exp(t) - P_chg(t) + P_dis(t) = load(t) - solar(t)
        A_eq = np.zeros((n, 4 * n))
        b_eq = np.array(net_loads_kw, dtype=float)
        for t in range(n):
            A_eq[t, t] = 1.0
            A_eq[t, n + t] = -1.0
            A_eq[t, 2 * n + t] = -1.0
            A_eq[t, 3 * n + t] = 1.0

        # SOC bounds: e_lower[t] <= e0_lp + sum(DT * (ETA_CHG * P_chg - P_dis / ETA_DIS)) <= E_MAX
        # Optional thermal warmup bounds: P_chg(t) <= P_cold(T_t) + gamma * W(t)
        n_ub = 3 * n if temps_c is not None else 2 * n
        A_ub = np.zeros((n_ub, 4 * n))
        b_ub = np.zeros(n_ub)
        for t in range(1, n + 1):
            for k in range(t):
                A_ub[t - 1, 2 * n + k] = DT * ETA_CHG
                A_ub[t - 1, 3 * n + k] = -DT / ETA_DIS
                A_ub[n + t - 1, 2 * n + k] = -DT * ETA_CHG
                A_ub[n + t - 1, 3 * n + k] = DT / ETA_DIS
            b_ub[t - 1] = E_MAX - e0_lp
            b_ub[n + t - 1] = -(e_lower[t - 1] - e0_lp)

        if balance_slot is not None and 0 <= balance_slot < n:
            b_ub[n + balance_slot] = -(E_MAX - 1e-4 - e0_lp)
            if balance_slot + 1 < n:
                b_ub[n + balance_slot + 1] = -(E_MAX - 1e-4 - e0_lp)

        if temps_c is not None:
            w0 = max(0.0, min(WARMUP_MAX_KWH, float(warmth_kwh)))
            for t in range(n):
                cold_t = cold_charge_start_kw(temps_c[t])
                if t == 0 and slot0_bms_max_kw is not None and math.isfinite(slot0_bms_max_kw) and slot0_bms_max_kw > 0.0:
                    cold_t = min(cold_t, float(slot0_bms_max_kw))
                A_ub[2 * n + t, 2 * n + t] = 1.0
                for k in range(t):
                    A_ub[2 * n + t, 2 * n + k] = -WARMUP_GAIN_KW_PER_KWH * DT * (WARMUP_DECAY ** (t - 1 - k))
                b_ub[2 * n + t] = cold_t + WARMUP_GAIN_KW_PER_KWH * w0 * (WARMUP_DECAY ** t)

        bounds = (
            [(0.0, max(P_IMP_MAX_KW, net_loads_kw[t])) for t in range(n)]
            + [(0.0, max(P_EXP_MAX_KW, -net_loads_kw[t])) for t in range(n)]
            + [(0.0, P_CHG_MAX_KW)] * n
            + [(0.0, P_DIS_MAX_KW)] * n
        )
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"LP solver failed: {res.message}")

        p_exp = res.x[n:2 * n]
        p_chg = res.x[2 * n:3 * n]
        p_dis = res.x[3 * n:4 * n]

        e_traj = [e0_lp]
        e_traj_min = min(e0_lp, E_MIN)
        for t in range(n):
            e_next = e_traj[-1] + DT * (ETA_CHG * p_chg[t] - p_dis[t] / ETA_DIS)
            e_traj.append(max(e_traj_min, min(E_MAX, e_next)))

        soc_traj = [round((e / BAT_CAPACITY_KWH) * 100.0, 1) for e in e_traj]
        return p_exp, p_chg, p_dis, soc_traj

    def derive_band(self, current_soc: float, p_exp, p_chg, p_dis, soc_traj: list, times: list,
                    net_loads_kw=None, warmup_cap0_kw=None, buy_prices=None, warmup_caps_kw=None):
        lo_floor = int(SOC_FLOOR_PCT)
        hi_ceil = int(SOC_CEIL_PCT)
        if p_chg[0] > 0.05:
            action = "Charge"

            def cap_at(idx: int):
                if warmup_caps_kw is not None:
                    return warmup_caps_kw[idx]
                return warmup_cap0_kw if idx == 0 else None

            def slot_saturated(idx: int) -> bool:
                if p_chg[idx] >= P_CHG_MAX_KW - 0.05:
                    return True
                if net_loads_kw is not None and p_chg[idx] + net_loads_kw[idx] >= P_IMP_MAX_KW - 0.05:
                    return True
                cap = cap_at(idx)
                return cap is not None and p_chg[idx] >= cap - 0.05

            is_partial = not slot_saturated(0)
            soc_min = lo_floor
            if is_partial:
                peak = soc_traj[1]
                soc_max = max(lo_floor, min(hi_ceil, int(math.ceil(peak))))
            else:
                peak = soc_traj[0]
                last_t = 0
                for t in range(len(p_chg)):
                    if p_chg[t] > 0.05:
                        peak = max(peak, soc_traj[t + 1])
                        last_t = t
                    else:
                        break
                has_later_cheaper = buy_prices is not None and any(
                    p_chg[t] > 0.05 and buy_prices[t] < buy_prices[last_t] - 0.005
                    for t in range(last_t + 1, len(p_chg))
                )
                if slot_saturated(last_t) and not has_later_cheaper:
                    soc_max = hi_ceil
                else:
                    soc_max = max(lo_floor, min(hi_ceil, int(math.ceil(peak))))
        elif p_dis[0] > 0.05 and p_exp[0] > 0.05:
            action = "Export"
            trough = soc_traj[0]
            for t in range(len(p_exp)):
                if p_dis[t] > 0.05 and p_exp[t] > 0.05:
                    trough = min(trough, soc_traj[t + 1])
                else:
                    break
            soc_min = max(lo_floor, min(hi_ceil, int(math.floor(trough))))
            soc_max = hi_ceil
        elif p_dis[0] > 0.05:
            action = "Discharge"
            trough = soc_traj[0]
            for t in range(len(p_dis)):
                if p_dis[t] > 0.05:
                    trough = min(trough, soc_traj[t + 1])
                else:
                    break
            soc_min = max(lo_floor, min(hi_ceil, int(math.floor(trough))))
            soc_max = hi_ceil
        else:
            action = "Hold"
            soc_min = max(lo_floor, min(hi_ceil, int(round(current_soc))))
            soc_max = hi_ceil

        target_soc, target_time = soc_traj[0], times[0]
        for t in range(1, len(soc_traj)):
            if soc_traj[t] >= target_soc:
                target_soc = soc_traj[t]
                target_time = times[min(t, len(times) - 1)]
            elif target_soc > soc_traj[0] + 1.0:
                break

        return action, soc_min, soc_max, target_soc, target_time

    def dispatch_to_solis(self, esp_cmd: str, power_w: int, soc_min: int, soc_max: int, zero_export: bool = False):
        calls = [
            ("number/set_value", {"entity_id": ENT_MPC_SOC_MIN, "value": int(soc_min)}),
            ("number/set_value", {"entity_id": ENT_MPC_SOC_MAX, "value": int(soc_max)}),
            ("number/set_value", {"entity_id": ENT_MPC_POWER, "value": int(power_w)}),
            ("select/select_option", {"entity_id": ENT_MPC_CMD, "option": esp_cmd}),
            ("switch/turn_on" if zero_export else "switch/turn_off", {"entity_id": ENT_MPC_ZERO_EXPORT}),
            ("button/press", {"entity_id": ENT_MPC_HEARTBEAT}),
        ]
        for service, data in calls:
            try:
                self.call_service(service, **data)
            except Exception as exc:
                self.log(f"Solis dispatch warning ({service} {data.get('entity_id')}): {exc}", level="WARNING")

    def safe_fallback(self, reason: str):
        self.log(f"Battery MPC fallback -> Self-Use: {reason}", level="ERROR")
        self.dispatch_to_solis("Self-Use", 0, int(SOC_FLOOR_PCT), int(SOC_CEIL_PCT), zero_export=False)
        self.set_state(
            ENT_PLAN,
            state="Self-Use",
            attributes={
                "friendly_name": "Battery MPC Plan",
                "status": "fallback",
                "fallback_reason": reason,
            },
        )

    def run_step(self, kwargs):
        try:
            self._run_step_impl()
        except Exception as exc:
            self.safe_fallback(f"Unhandled error: {exc}")

    def _run_step_impl(self):
        now_utc = datetime.now(timezone.utc)
        slot_start = self.floor_15min(now_utc)

        real_soc = self.read_float(ENT_BAT_SOC, float("nan"))
        if not math.isfinite(real_soc) or not (0.0 <= real_soc <= 100.0):
            self.safe_fallback(f"Battery SOC unavailable/out of range: {real_soc}")
            return

        cycle_cost = max(0.0, min(CYCLE_COST_MAX, self.read_float("input_number.battery_cycle_cost", 0.25)))
        fallback_factor = max(0.0, min(1.0, self.read_float("input_number.solar_cloud_factor", 1.0)))
        fallback_temp_c = max(
            TEMP_MIN_C,
            min(
                TEMP_MAX_C,
                self.read_float(
                    ENT_TEMP,
                    self.read_float(WEATHER_ENTITY, 5.0, attribute="temperature"),
                ),
            ),
        )

        grid_credit = self.read_float("input_number.grid_credit", 0.0)
        grid_cost = self.read_float("input_number.grid_cost", 0.0)
        energiskatt = self.read_float("input_number.energiskatt", 0.0)
        provider_markup = self.read_float("input_number.electricity_provider_markup", 0.0)
        current_sales_sensor = self.read_float("sensor.electricity_sales_price_garvarmyrvagen_8", float("nan"))

        smhi_hourly = self.fetch_smhi_hourly(fallback_factor)

        setpoints = self.read_setpoints()
        self.learn_sample(fallback_temp_c, setpoints)
        base_profile, residual_beta = self.learner.residual_model()
        hp_scale = self.learner.hp_scale()
        annex_k = self.learner.annex_k()
        live_sp = {
            g: v for g, v in setpoints.items()
            if math.isfinite(v) and TEMP_MIN_C <= v <= TEMP_MAX_C
        }

        prices_raw = self.get_state(ENT_PRICES, attribute="prices")
        if not isinstance(prices_raw, list):
            self.safe_fallback("Price attribute missing or not a list")
            return

        parsed_prices = {}
        all_parsed_prices = {}
        for entry in prices_raw:
            if not isinstance(entry, dict) or "time" not in entry or "price" not in entry:
                continue
            try:
                t = datetime.fromisoformat(entry["time"])
                if t.tzinfo is None:
                    t = t.replace(tzinfo=timezone.utc)
                t_utc = t.astimezone(timezone.utc)
                buy_price = float(entry["price"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(buy_price) or not (PRICE_MIN_SEK <= buy_price <= PRICE_MAX_SEK):
                continue
            if t_utc not in all_parsed_prices:
                all_parsed_prices[t_utc] = buy_price + provider_markup * 1.25
            if t_utc >= slot_start and t_utc not in parsed_prices:
                parsed_prices[t_utc] = (entry["time"], buy_price)

        if len(parsed_prices) < 2:
            self.safe_fallback("Insufficient valid future price slots")
            return

        sorted_times = sorted(parsed_prices)
        if abs((sorted_times[0] - slot_start).total_seconds()) > MAX_SLOT_STALENESS_S:
            self.safe_fallback(f"First price slot stale ({sorted_times[0].isoformat()})")
            return

        future = []
        last_known_temp = fallback_temp_c
        for t_utc in sorted_times:
            time_str, np_price = parsed_prices[t_utc]
            t_local = t_utc.astimezone(LOCAL_TZ)
            raw_spot = (np_price - energiskatt - grid_cost) / 1.25
            buy_price = np_price + provider_markup * 1.25
            sell_price = raw_spot + grid_credit
            if not future and math.isfinite(current_sales_sensor) and PRICE_MIN_SEK <= current_sales_sensor <= PRICE_MAX_SEK:
                sell_price = current_sales_sensor

            smhi_slot = smhi_hourly.get((t_utc.year, t_utc.month, t_utc.day, t_utc.hour))
            if smhi_slot is not None and smhi_slot["temp_c"] is not None:
                temp_c = smhi_slot["temp_c"]
                last_known_temp = temp_c
            else:
                temp_c = last_known_temp

            base_kw = estimate_base_load_kw(
                t_local.hour, is_weekend=(t_local.weekday() >= 5), profile=base_profile
            )
            solar_kw = self.get_solar_kw(t_utc, smhi_hourly, fallback_factor)
            future.append({
                "time": time_str,
                "buy": buy_price,
                "sell": sell_price,
                "temp_c": temp_c,
                "day_key": t_local.strftime("%Y-%m-%d"),
                "base_kw": base_kw,
                "solar_kw": solar_kw,
            })

        hp_slots = [{"temp_c": f["temp_c"], "price": f["buy"], "day_key": f["day_key"]} for f in future]
        hp_kw_list = estimate_heating_profile_kw(hp_slots, slot_minutes=15, scale=hp_scale)

        annex_kw_list = estimate_annex_profile_kw(hp_slots, live_sp, annex_k)
        res_heat_kw_list = [estimate_residual_heating_kw(f["temp_c"], residual_beta) for f in future]

        buy_prices = [f["buy"] for f in future]
        sell_prices = [f["sell"] for f in future]
        net_loads_kw = [
            ((f["base_kw"] + hp_kw + ax_kw + rh_kw) * LOAD_SCALE) - f["solar_kw"]
            for f, hp_kw, ax_kw, rh_kw in zip(future, hp_kw_list, annex_kw_list, res_heat_kw_list)
        ]
        times = [f["time"] for f in future]

        now_ts = time.time()
        local_dt = datetime.now(LOCAL_TZ)
        terminal_buy_prices = self.price_history.update(now_ts, all_parsed_prices) or buy_prices
        try:
            imp_kwh = self.read_kwh(ENT_IMPORT)
            exp_kwh = self.read_kwh(ENT_EXPORT)
        except ValueError:
            imp_kwh = exp_kwh = float("nan")
        self.savings.update(
            now_ts, real_soc, buy_prices[0], sell_prices[0], imp_kwh, exp_kwh, local_dt
        )
        self.set_state(
            ENT_SAVINGS,
            state=f"{self.savings.total_sek:.2f}",
            attributes={
                "friendly_name": "Battery MPC Savings",
                "unit_of_measurement": "SEK",
                "device_class": "monetary",
                "state_class": "total",
                "today_sek": f"{self.savings.today_sek:.2f}",
                "month_sek": f"{self.savings.month_sek:.2f}",
                "total_sek": f"{self.savings.total_sek:.2f}",
                "stored_kwh": f"{self.savings.stored_kwh:.2f}",
                "cost_basis_sek": f"{self.savings.cost_basis_sek:.2f}",
                "discharged_kwh": f"{self.savings.discharged_kwh:.2f}",
            },
        )

        e0 = BAT_CAPACITY_KWH * (real_soc / 100.0)
        if self._last_warmth_ts is not None and self._last_warmth_soc is not None:
            dt_s = now_ts - self._last_warmth_ts
            if dt_s > 0.0:
                self._warmth_kwh *= WARMUP_DECAY ** (dt_s / 900.0)
                if 60.0 <= dt_s <= 3600.0:
                    chg_in_kwh = max(0.0, (real_soc - self._last_warmth_soc) / 100.0 * BAT_CAPACITY_KWH / ETA_CHG)
                    self._warmth_kwh += chg_in_kwh
                self._warmth_kwh = max(0.0, min(WARMUP_MAX_KWH, self._warmth_kwh))
        self._last_warmth_ts = now_ts
        self._last_warmth_soc = real_soc

        temps_c = [f["temp_c"] for f in future]
        bms_max_kw = self.read_bms_max_charge_kw(real_soc)
        if bms_max_kw is not None:
            w0 = max(
                0.0,
                min(WARMUP_MAX_KWH, (bms_max_kw - cold_charge_start_kw(temps_c[0])) / WARMUP_GAIN_KW_PER_KWH),
            )
            self._warmth_kwh = w0
        else:
            w0 = self._warmth_kwh
        cold0 = (
            min(cold_charge_start_kw(temps_c[0]), bms_max_kw)
            if bms_max_kw is not None else cold_charge_start_kw(temps_c[0])
        )
        warmup_cap0_kw = min(P_CHG_MAX_KW, cold0 + WARMUP_GAIN_KW_PER_KWH * w0)

        days_since_full = self.savings.days_since_full(now_ts)
        balance_due = days_since_full >= BALANCE_INTERVAL_DAYS
        balance_slot = (
            pick_balance_slot(
                e0, buy_prices, net_loads_kw,
                temps_c=temps_c, warmth_kwh=w0, slot0_bms_max_kw=bms_max_kw,
                terminal_prices=terminal_buy_prices,
            )
            if balance_due else None
        )

        try:
            p_exp, p_chg, p_dis, soc_traj_real = self.solve_lp(
                e0, buy_prices, sell_prices, net_loads_kw, cycle_cost,
                balance_slot=balance_slot, terminal_prices=terminal_buy_prices,
                temps_c=temps_c, warmth_kwh=w0, slot0_bms_max_kw=bms_max_kw,
            )
        except RuntimeError as exc:
            if balance_slot is None:
                raise
            self.log(f"Top-balance LP constraint skipped ({exc}), retrying unconstrained", level="WARNING")
            p_exp, p_chg, p_dis, soc_traj_real = self.solve_lp(
                e0, buy_prices, sell_prices, net_loads_kw, cycle_cost,
                balance_slot=None, terminal_prices=terminal_buy_prices,
                temps_c=temps_c, warmth_kwh=w0, slot0_bms_max_kw=bms_max_kw,
            )
        w_sim = w0
        warmup_caps_kw = []
        for t in range(len(p_chg)):
            c_t = cold_charge_start_kw(temps_c[t])
            if t == 0 and bms_max_kw is not None:
                c_t = min(c_t, bms_max_kw)
            warmup_caps_kw.append(min(P_CHG_MAX_KW, c_t + WARMUP_GAIN_KW_PER_KWH * w_sim))
            w_sim = min(WARMUP_MAX_KWH, WARMUP_DECAY * w_sim + float(p_chg[t]) * DT)

        action, soc_min, soc_max, target_y, target_x = self.derive_band(
            real_soc, p_exp, p_chg, p_dis, soc_traj_real, times,
            net_loads_kw=net_loads_kw, warmup_cap0_kw=warmup_cap0_kw,
            buy_prices=buy_prices, warmup_caps_kw=warmup_caps_kw,
        )
        esp_cmd, target_power_w, esp_soc_min, esp_soc_max = map_action_to_solis(
            action,
            dispatch_charge_kw(float(p_chg[0]), net_loads_kw[0], warmup_cap_kw=warmup_cap0_kw),
            float(p_dis[0]),
            soc_min,
            soc_max,
        )
        self.dispatch_to_solis(
            esp_cmd, target_power_w, esp_soc_min, esp_soc_max, zero_export=(sell_prices[0] < 0.0)
        )

        total_forecast_solar_kwh = round(sum(f["solar_kw"] * DT for f in future), 2)
        total_forecast_hp_kwh = round(sum(hp_kw * DT for hp_kw in hp_kw_list), 2)

        # Compact parallel arrays for dashboard plotting (15-min slots)
        plan_t = [f["time"] for f in future]
        plan_soc = [round(s, 1) for s in soc_traj_real[1:]]
        # AppDaemon's set_state strips falsy 0.0 values from attribute lists, shifting
        # daytime solar into night slots on parallel-array charts; floor at 0.0001 kW.
        plan_solar = [max(0.0001, round(f["solar_kw"], 2)) for f in future]
        plan_load = [round((f["base_kw"] + hp_kw + ax_kw + rh_kw) * LOAD_SCALE, 2)
                     for f, hp_kw, ax_kw, rh_kw in zip(future, hp_kw_list, annex_kw_list, res_heat_kw_list)]
        plan_buy = [round(f["buy"], 3) or 0.0001 for f in future]
        plan_sell = [round(f["sell"], 3) or 0.0001 for f in future]

        plan_attrs = {
                "friendly_name": "Battery MPC Plan",
                "status": "ok",
                "real_soc": real_soc,
                "soc_min": soc_min,
                "soc_max": soc_max,
                "charge_kw": round(float(p_chg[0]), 2),
                "warmup_slot0_cap_kw": round(warmup_cap0_kw, 2),
                "discharge_kw": round(float(p_dis[0]), 2),
                "export_kw": round(float(p_exp[0]), 2),
                "forecast_solar_kw": round(future[0]["solar_kw"], 2),
                "forecast_solar_horizon_kwh": total_forecast_solar_kwh,
                "forecast_hp_kw": round(hp_kw_list[0], 2),
                "forecast_base_kw": round(future[0]["base_kw"], 2),
                "forecast_hp_horizon_kwh": total_forecast_hp_kwh,
                "hp_scale": round(hp_scale, 3),
                "forecast_annex_kw": round(annex_kw_list[0], 2),
                "annex_k": {g: round(v, 3) for g, v in annex_k.items()},
                "forecast_residual_heat_kw": round(res_heat_kw_list[0], 2),
                "residual_heat_kw_per_c": round(residual_beta, 4),
                "learner_samples": len(self.learner.records),
                "forecast_temp_c": round(future[0]["temp_c"], 1),
                "smhi_slots_loaded": len(smhi_hourly),
                "current_buy_price": round(buy_prices[0], 3),
                "current_sell_price": round(sell_prices[0], 3),
                "terminal_price_ref": round(terminal_energy_value(terminal_buy_prices) / ETA_DIS, 3),
                "price_history_slots": len(terminal_buy_prices),
                "horizon_target_soc": target_y,
                "horizon_target_time": target_x,
                "days_since_full_charge": f"{days_since_full:.1f}",
                "balance_due": balance_due,
                "plan_t": plan_t,
                "plan_soc": plan_soc,
                "plan_solar": plan_solar,
                "plan_load": plan_load,
                "plan_buy": plan_buy,
                "plan_sell": plan_sell,
        }
        if bms_max_kw is not None:
            plan_attrs["bms_max_charge_kw"] = round(bms_max_kw, 2)
        self.set_state(ENT_PLAN, state=action, attributes=plan_attrs)
        self.log(
            f"Battery MPC: {action} | SOC {real_soc:.0f}% (band [{soc_min}%, {soc_max}%]) | "
            f"Load {future[0]['base_kw'] + hp_kw_list[0] + annex_kw_list[0] + res_heat_kw_list[0]:.2f} kW "
            f"(Base {future[0]['base_kw']:.2f} + HP {hp_kw_list[0]:.2f} + Annex {annex_kw_list[0]:.2f} "
            f"+ ResHeat {res_heat_kw_list[0]:.2f} @ {future[0]['temp_c']:.1f}C) | "
            f"Solar {future[0]['solar_kw']:.2f} kW | Buy {buy_prices[0]:.2f} / Sell {sell_prices[0]:.2f}"
        )
        self._update_shadow(
            now_ts, local_dt, real_soc, imp_kwh, exp_kwh,
            buy_prices, sell_prices, net_loads_kw, times, temps_c,
            cycle_cost, terminal_buy_prices,
        )

    def _update_shadow(self, now_ts, local_dt, real_soc, imp_kwh, exp_kwh,
                       buy_prices, sell_prices, net_loads_kw, times, temps_c,
                       cycle_cost, terminal_buy_prices):
        """Run counterfactual shadow MPC on independent virtual SOC for benchmarking."""
        try:
            self.shadow.advance(
                now_ts, real_soc, imp_kwh, exp_kwh, buy_prices[0], sell_prices[0], local_dt
            )
            if self.shadow.sim_soc is None:
                return
            sim_e0 = BAT_CAPACITY_KWH * (self.shadow.sim_soc / 100.0)
            sim_w0 = self.shadow.warmth_kwh
            sim_warmup_cap0_kw = min(
                P_CHG_MAX_KW, cold_charge_start_kw(temps_c[0]) + WARMUP_GAIN_KW_PER_KWH * sim_w0
            )
            sim_days_since_full = self.shadow.days_since_full(now_ts)
            sim_balance_due = sim_days_since_full >= BALANCE_INTERVAL_DAYS
            sim_balance_slot = (
                pick_balance_slot(
                    sim_e0, buy_prices, net_loads_kw,
                    temps_c=temps_c, warmth_kwh=sim_w0, terminal_prices=terminal_buy_prices,
                )
                if sim_balance_due else None
            )
            try:
                sp_exp, sp_chg, sp_dis, sp_soc_traj = self.solve_lp(
                    sim_e0, buy_prices, sell_prices, net_loads_kw, cycle_cost,
                    balance_slot=sim_balance_slot, terminal_prices=terminal_buy_prices,
                    temps_c=temps_c, warmth_kwh=sim_w0,
                )
            except RuntimeError as exc:
                if sim_balance_slot is None:
                    raise
                self.log(f"Shadow top-balance LP constraint skipped ({exc}), retrying unconstrained", level="WARNING")
                sp_exp, sp_chg, sp_dis, sp_soc_traj = self.solve_lp(
                    sim_e0, buy_prices, sell_prices, net_loads_kw, cycle_cost,
                    balance_slot=None, terminal_prices=terminal_buy_prices,
                    temps_c=temps_c, warmth_kwh=sim_w0,
                )
            w_sim = sim_w0
            sim_warmup_caps_kw = []
            for t in range(len(sp_chg)):
                c_t = cold_charge_start_kw(temps_c[t])
                sim_warmup_caps_kw.append(min(P_CHG_MAX_KW, c_t + WARMUP_GAIN_KW_PER_KWH * w_sim))
                w_sim = min(WARMUP_MAX_KWH, WARMUP_DECAY * w_sim + float(sp_chg[t]) * DT)
            sim_action, sim_soc_min, sim_soc_max, _, _ = self.derive_band(
                self.shadow.sim_soc, sp_exp, sp_chg, sp_dis, sp_soc_traj, times,
                net_loads_kw=net_loads_kw, warmup_cap0_kw=sim_warmup_cap0_kw,
                buy_prices=buy_prices, warmup_caps_kw=sim_warmup_caps_kw,
            )
            self.shadow.record_command(
                sim_action,
                sim_soc_min,
                sim_soc_max,
                dispatch_charge_kw(float(sp_chg[0]), net_loads_kw[0], warmup_cap_kw=sim_warmup_cap0_kw),
                float(sp_dis[0]),
                sim_warmup_cap0_kw,
            )
            self.set_state(
                ENT_SHADOW_SAVINGS,
                state=f"{self.shadow.total_sek:.2f}",
                attributes={
                    "friendly_name": "Battery MPC Shadow Savings",
                    "unit_of_measurement": "SEK",
                    "device_class": "monetary",
                    "state_class": "total",
                    "today_sek": f"{self.shadow.today_sek:.2f}",
                    "month_sek": f"{self.shadow.month_sek:.2f}",
                    "total_sek": f"{self.shadow.total_sek:.2f}",
                    "stored_kwh": f"{self.shadow.stored_kwh:.2f}",
                    "cost_basis_sek": f"{self.shadow.cost_basis_sek:.2f}",
                    "discharged_kwh": f"{self.shadow.discharged_kwh:.2f}",
                    "sim_soc": round(self.shadow.sim_soc, 1),
                    "sim_action": sim_action,
                    "sim_soc_min": sim_soc_min,
                    "sim_soc_max": sim_soc_max,
                    "days_since_full_charge": f"{sim_days_since_full:.1f}",
                },
            )
        except Exception as exc:
            self.log(f"Shadow MPC update skipped ({exc})", level="WARNING")