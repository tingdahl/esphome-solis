import json
P=json.load(open('params.json'))
f=lambda l:'['+', '.join('%.3f'%x for x in l)+']'
src='''"""Heat pump price-aware heating load + base load model (stdlib only).

Fitted on Home Assistant long-term statistics, hourly, 2026-07-07 .. 2026-12-10
(sensor.tot_consumption_33824, sensor.current_outdoor_temperature_bt1_30002,
sensor.nord_pool_se3_current_price, Tibber Pulse grid import/export).
"""
from collections import defaultdict

T_BAL_C = %(tb).1f                 # balance point; above it only standby draw
STANDBY_KWH_DAY = %(S).3f          # kWh/day at/above T_BAL_C (hot water etc.)
SLOPE_KWH_PER_C = %(a).3f          # kWh/day per degC below T_BAL_C
SLOPE_BELOW_0_EXTRA = %(b2).3f     # additional kWh/day per degC below 0 degC
DAILY_CAP_KWH = %(cap).1f          # 1.1 x max observed day
MAX_SLOT_KW = %(maxkw).2f          # max observed hourly mean kW
# relative multipliers by within-day price-rank quintile (cheapest .. priciest), mean 1.0
QUANTILE_WEIGHTS = %(W)s
# residual (grid net - heat pump) median kW, [weekday, weekend] x hour 0..23.
# PROXY: no whole-house/PV/battery long-term stats exist; see notes.
BASE_LOAD_KW = [%(b0)s,
                %(b1)s]


def daily_hp_kwh(mean_temp_c):
    e = STANDBY_KWH_DAY + SLOPE_KWH_PER_C * max(0.0, T_BAL_C - mean_temp_c) \
        + SLOPE_BELOW_0_EXTRA * max(0.0, -mean_temp_c)
    return min(DAILY_CAP_KWH, max(0.0, e))


def _rank_quantiles(prices):
    n = len(prices)
    if n < 2:
        return [0.5] * n
    srt = sorted(prices)
    import bisect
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


def estimate_heating_profile_kw(slots, slot_minutes=15):
    """slots: chronological dicts {temp_c, price, day_key}. Returns kW per slot."""
    slot_h = slot_minutes / 60.0
    per_day = defaultdict(list)
    for i, s in enumerate(slots):
        per_day[s["day_key"]].append(i)
    out = [0.0] * len(slots)
    full_day = 24.0 / slot_h
    for idx in per_day.values():
        temps = [slots[i]["temp_c"] for i in idx]
        total = daily_hp_kwh(sum(temps) / len(temps)) * len(idx) / full_day
        q = _rank_quantiles([slots[i]["price"] for i in idx])
        e = _distribute(total, [_weight(x) for x in q], slot_h, MAX_SLOT_KW)
        for i, ei in zip(idx, e):
            out[i] = ei / slot_h
    return out


def estimate_base_load_kw(hour_local, is_weekend=False):
    return BASE_LOAD_KW[1 if is_weekend else 0][int(hour_local) %% 24]
'''%dict(P,W=f(P['W']),b0=f(P['base'][0]),b1=f(P['base'][1]))
open('hp_model.py','w').write(src)
