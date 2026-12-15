"""Clear-sky maximum PV output for sensor.garvarmyrvagen_8_total_output_power (Uddevalla).

pmax(day_in_year) -> list of 96 floats: mean power [W] per 15-minute quarter
of the UTC day (index 0 = 00:00-00:15 UTC). day_in_year is 1..366 (UTC date).
Multiply each quarter by a 0..1 cloudiness factor for a forecast.
Pure standard library; no external files.
"""
import math

_LAT, _LON = 58.3455, 11.9440
# physical clear-sky base model: A, k, c, tilt, panel azimuth
_A, _K, _C, _TILT, _PAZ = 4709.42, 0.0899577, 0.184167, 9.31728, 223.105
# empirical shading/orientation correction: (azimuth, elevation, weight) Gaussian bumps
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
    (310, 13, 0.07398)
)
_JD_2025_01_01 = 2460676.5
_SUB = (60, 210, 360, 510, 660, 810)  # seconds-in-quarter sample points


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
    az = math.atan2(-math.sin(ha) * math.cos(dec),
                    math.cos(la) * math.sin(dec) - math.sin(la) * math.cos(dec) * math.cos(ha))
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

