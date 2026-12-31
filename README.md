# Solis Battery MPC & ESPHome Controller

Production battery Model Predictive Control (MPC) and Modbus RTU interface for a 3-phase Solis hybrid inverter paired with a Dyness Tower Pro high-voltage LFP battery in Uddevalla, Sweden (SE3).

It replaces the inverter's built-in Solis AI with a two-tier architecture:
1. **Strategic planner ([`battery_mpc.py`](battery_mpc.py) on AppDaemon):** Runs every 15 minutes over the 48-hour Nord Pool SE3 price horizon, SMHI hourly weather forecast, a clear-sky + shading PV model, and a self-calibrating 4-component household load model (`LoadLearner`). Solves a linear program (LP) with `scipy.optimize.linprog` (HiGHS) and sends high-level operating targets (`Command`, `Target Power`, `[SOC Min, SOC Max]`, `Zero Export Request`, and a heartbeat) to Home Assistant.
2. **Real-time hardware controller ([`solis-sniffer.yaml`](solis-sniffer.yaml) on ESP32):** Polls the Solis every `5s` over RS485 and enforces a non-oscillating per-phase `19 A` fuse guard (`20 A` main fuses), dynamic `[soc_min, soc_max]` band cutoff with an anti-chatter latch, layered watchdogs, and a negative-price zero-export breaker — writing **only** to volatile RAM registers (`43135`/`43136`) during normal steering.

---

## Architecture

```text
  Nord Pool SE3 (48h) + SMHI Hourly + HA Energy Counters
                          │
                          ▼  (every 15 min)
          AppDaemon: battery_mpc.py (BatteryMPC)
            ├─ LoadLearner (14-day rolling JSON window)
            ├─ PV clear-sky + RBF shading + SMHI cloudiness
            └─ HiGHS LP (48h horizon, 15-min slots)
                          │
                          ▼  HA entities + Heartbeat
          ESPHome (M5Stack Atom Lite + Atomic RS485 A131)
            ├─ 5s per-phase 19 A fuse guard (L1/L2/L3)
            ├─ 5s [soc_min, soc_max] latch enforcement
            ├─ 20-min HA watchdog & 3-min Solis keepalive
            └─ Negative-price zero-export breaker (43074)
                          │
                          ▼  Modbus RTU (9600 8N1, Slave 0x01)
         Solis 3-Phase Hybrid Inverter + Dyness Battery
```

## Repository Structure

| File / Path | Purpose |
| :--- | :--- |
| [`solis-sniffer.yaml`](solis-sniffer.yaml) | ESPHome firmware: RS485 Modbus client, telemetry sensors, local fuse guard, SOC-band latch, watchdogs, and zero-export breaker |
| [`battery_mpc.py`](battery_mpc.py) | AppDaemon app (`BatteryMPC`): load forecasting (`LoadLearner`), PV estimation, HiGHS LP optimizer, and ESP32 dispatch |
| [`solare_estimate.py`](solare_estimate.py) | Standalone Uddevalla clear-sky + empirical RBF shading PV model (inlined into `battery_mpc.py`) |
| [`tests/test_battery_mpc.py`](tests/test_battery_mpc.py) | Offline unit tests (AppDaemon, `numpy`, and `scipy` stubbed) |
| [`tools/hp_model/`](tools/hp_model/) | Offline fitting scripts (`load.py`, `fit.py`, `gen.py`, `val.py`) used to fit the NIBE heat pump curve from HA statistics |
| [`Makefile`](Makefile) | Setup, ESPHome `check`/`build`/`deploy`, MPC `test-mpc`/`check-mpc`/`deploy-mpc` |
| [`secrets.yaml.example`](secrets.yaml.example) | Template for local `secrets.yaml` (Wi-Fi, OTA password, API key; `secrets.yaml` is gitignored) |

---

## Hardware & RS485 Wiring

Originally built as a passive bus sniffer alongside an Enequi Core controller, the ESP32 now operates as the **active Modbus RTU client** (`role: client`, `address: 0x01`, `update_interval: 5s`) without Enequi on the bus.

- **Controller**: M5Stack Atom Lite (`board: m5stack-atom`, ESP32, `esp-idf` framework)
- **RS485 Transceiver**: M5Stack Atomic RS485 Base (`SKU: A131`, SP3485EE)
- **UART Pinout**: `RX = GPIO22`, `TX = GPIO19`, `9600` baud, `8N1`, `rx_buffer_size: 512` (so 86-register sweeps do not overflow the default 256-byte buffer). Power the Atom Lite via USB-C; leave the `DC24V` screw terminal empty.
- **Physical Bus Tap (RJ45 / Cat5 T568B)**:
  - **Green pair (Pins 3 & 6: White/Green & Green)**: RS485 `A` / `B` (measured at `1–5 V DC` bursts; positive DC probe → `A`, negative → `B`).
  - **White/Brown (Pin 7)**: `G` (common ground reference).
  - Do **not** tap the CAN BMS port between the inverter and battery.

---

## Modbus Register Map (`solis-sniffer.yaml`)

### Read-Only Telemetry (FC `0x04` Input Registers)

| Register(s) | Type / Scaling | ESPHome Sensor | Notes / Sign Convention |
| :--- | :--- | :--- | :--- |
| `33029–33030` | `U32` (kWh) | `Solis PV Lifetime Energy` | Cumulative `total_increasing` |
| `33057–33058` | `U32` (W) | `Solis PV Total Power` | Live PV generation |
| `33133` | `U16 × 0.1` (V) | `Solis Battery Voltage` | Live DC bus voltage |
| `33135` + `33149–33150` | `U16` dir + `U32` (W) | `Solis Battery Power` | `33135`: `0` = Charge (`+W`), `1` = Discharge (`-W`) |
| `33139` | `U16` (%) | `Solis Battery SOC` | Used for 5 s SOC-band enforcement |
| `33143` | `U16 × 0.1` (A) | `Solis BMS Charge Current Limit` | Diagnostic BMS charge current limit (primary) |
| `33144` | `U16 × 0.1` (A) | `Solis BMS Discharge Current Limit` | Diagnostic BMS discharge current limit |
| `33206` | `U16 × 0.1` (A) | `Solis BMS Charge Current Limit 33206` | Diagnostic fallback BMS charge limit register |
| `33151–33152` | `S32` (W) | `Solis Inverter Active Power` | AC grid-port power: `-W` = charging from AC, `+W` = discharging/PV to AC |
| `33161–33162` / `33165–33166` | `U32` (kWh) | `Solis Battery Charge Total` / `Discharge Total` | Lifetime DC counters (see efficiency note below) |
| `33169–33170` / `33173–33174` | `U32` (kWh) | `Solis Grid Import Total` / `Export Total` | Lifetime grid counters |
| `33257` / `33259` / `33261` | `S32 × -1` (W) | `Solis Meter Power L1` / `L2` / `L3` | Inverted so `+W` = import, `-W` = export |
| Derived (`33257..33262`) | `L1 + L2 + L3` (W) | `Solis Meter Active Power` | Total 3-phase grid power (`+W` import, `-W` export) |
| Derived (`33257..33262`) | `max(0, L1, L2, L3) / 230` (A) | `Solis Max Phase Import Current` | Hottest phase import current |

### Control & Diagnostic Holding Registers (FC `0x03` Read / FC `0x06` Write)

| Register | Storage | Scaling | Entity / Usage |
| :--- | :--- | :--- | :--- |
| `43110` | Flash (read-only here) | Bitfield `U16` | `Solis Storage Control Mode` — must be **`33`** (`0x21`: Self-Use + Allow Grid Charging) |
| `43135` | **Volatile RAM** | `0`=Off/Self-Use, `1`=Charge/Hold, `2`=Discharge | `Solis RC Force Mode` — written dynamically (`~5 min` Solis internal watchdog) |
| `43136` | **Volatile RAM** | `U16 × 10` (W) | `Solis RC Force Power` — written dynamically (`0` = Hold when `43135=1`) |
| `43483` | Flash (read-only here) | Bitfield `U16` | `Solis Advanced Switches` (Bit 7 = built-in Grid Peak Shaving) |
| `43073` | Flash (read-only here) | Bitfield `U16` | `Solis EPM Switch` (live readback: `16`) |
| `43074` | Flash (**rare change-only write**) | `U16 × 100` (W) | `Solis Export Power Limit` (live normal: `110` = `11,000 W`; `0` = zero export) |

---

## Key Engineering Decisions & Safeguards

### 1. Zero Flash Wear Steering & ESP32-Side SOC Band
- Solis hybrid SOC limit registers (`43010`, `43011`, `43024`, `43137`) and `43110` are **flash/EEPROM-backed**; writing them every 15 minutes (~35,000 writes/year) risks wearing out inverter flash.
- Therefore, **all routine steering writes only to volatile RAM (`43135` and `43136`)**, and routine Home Assistant setpoint entities (`mpc_command`, `mpc_target_power`, `mpc_soc_min`, `mpc_soc_max`, `mpc_zero_export_request`) use `restore_value: false` / `ALWAYS_OFF` so the ESP32 NVS isn't worn either (`mpc_control_enabled` uses `RESTORE_DEFAULT_OFF` and only writes NVS on manual toggles).
- Instead of sending SOC limits to inverter flash, the ESP32 reads `Solis Battery SOC` (`33139`) every `5s` and enforces `[soc_min, soc_max]` locally with an **anti-chatter latch (`mpc_soc_latched`)**:
  - `Charge`: latches to `Hold` (`43135=1, 43136=0`) once `SOC >= soc_max`.
  - `Discharge`: latches to `Hold` once `SOC <= soc_min`.
  - `Self-Use`: if `soc_min > 11%` and `SOC <= soc_min`, latches to `Hold` so self-use cannot drain below reserve.
  - The latch clears only when HA pushes a new command/band update, preventing voltage-recovery bounce (`+1%` SOC after load stops) from toggling charge/discharge back on.

### 2. Non-Oscillating 19 A Per-Phase Fuse Guard
- With `3 × 230 V × 20 A` (`13.8 kW` total, `4.6 kW`/phase) main fuses, a `10 kW` 3-phase charge (`3.33 kW`/phase) combined with a single-phase household load can trip one phase even when total 3-phase import is under `12 kW`.
- Rather than using an on/off threshold that hunts up and down, the ESP32 subtracts its own actual AC charge power `P_chg,actual = max(0, -inv_active_power)` from the hottest phase `max(L1, L2, L3)` to compute the exact non-battery load and remaining headroom:
  ```text
  P_safe = max(0, P_chg,actual + 3 * (limit_w - max(L1, L2, L3)))
  ```
  where `limit_w = mpc_phase_limit_a * 230` (default `19.0 A` = `4,370 W`/phase).
- **Anti-hunting rules:** instant downward drop on overload, slow upward ramp (`+600 W` per `5s` tick), `180 W` deadband below `limit_w`, and Modbus writes suppressed unless mode changes, power delta `>= 150 W` (or drop to `0`), or the `180 s` keepalive timer expires.
- Fails safe to `0 W` if any meter or inverter power sensor is `NaN`.

### 3. Layered Watchdogs & Instant Kill Switch
1. **Kill switch (`Solis MPC Control Enabled`):** Uses `RESTORE_DEFAULT_OFF` (persists the last armed state across reboots/flashes while booting into safe `Self-Use` `0 W` until the next MPC tick); turning it `OFF` immediately writes `43136=0, 43135=0` (and restores `43074=110` if zero-export was active). Dry-run diagnostics (`Solis MPC Planned Mode` / `Power`) continue updating while `OFF`.
2. **ESP32 HA watchdog (`20 min`):** AppDaemon presses `Solis MPC Heartbeat` every 15-minute run (even when the command hasn't changed). If the HA API disconnects or `20 min` pass without a refresh, the ESP32 drops to `Self-Use` (`43135=0, 43136=0`).
3. **Solis hardware watchdog (`~5 min`):** Built into Solis firmware on `43135`/`43136`; if the ESP32 ever hangs or loses power, the inverter automatically reverts to normal `Self-Use` within ~5 minutes.

### 4. Negative-Price Zero-Export Breaker
- `43074` (`Solis Export Power Limit`, `100 W/unit`) is flash-backed, so it is **only written on rare state transitions** (roughly 10–20 times/year):
  - `battery_mpc.py` sets `Solis MPC Zero Export Request` when `sell_price < 0`.
  - The ESP32 triggers `43074 = 0` **only** if `Zero Export Request` is `ON` **and** actual grid export exceeds `100 W` (`L1 + L2 + L3 < -100 W`) for `30 s` (`6` ticks) — avoiding flash writes on cloudy negative-price days or when the battery absorbs surplus PV.
  - Restores `43074 = 110` (`11,000 W`) once negative pricing ends, on watchdog timeout, or on kill switch `OFF`.

### 5. LP Optimization & Economics (`battery_mpc.py`)
- **Action mapping (`map_action_to_solis`):**
  - `Charge` → ESP32 `Charge` (`[11%, peak]`, fuse-guarded up to `10,000 W`).
  - `Discharge` (cover house load) → ESP32 `Self-Use` (`[trough, 100%]`) so Solis's own fast meter loop matches house load millisecond-by-millisecond with zero unintended grid export, while the ESP32 stops discharge at `soc_min`.
  - `Export` → ESP32 `Discharge` (`[trough, 100%]`, up to `8,000 W`).
  - `Hold` → ESP32 `Hold` (`43135=1, 43136=0`).
- **Measured efficiency (`ETA_CHG = 0.94`, `ETA_DIS = 0.94`):** Verified directly against HA state history (`33151` vs `33149` at `PV < 20 W`): inverter AC→DC charging measured `92.6%` (`94.2%` median at `3.2 kW`), DC→AC discharging measured `97.9%`, giving `~90.7%` inverter-only and `~87–88%` total AC-to-AC round-trip after ~3–4% LFP cell loss.
- **Cycle wear hurdle (`0.25 SEK/kWh` full cycle):**
  - *Capex & usable energy:* `42,000 + 15,000 = 57,000 SEK` for `19 kWh` nominal (`3,000 SEK/kWh` nominal, or `~3,370 SEK/kWh` usable at `89%` DoD between `11%` and `100%` SOC). The marginal cell-module expansion (`+7.5 kWh` for `15,000 SEK`) is `2,000 SEK/kWh` nominal (`~2,250 SEK/kWh` usable).
  - *Calendar depreciation excluded:* Time write-off (~10–15 yr life) is a sunk cost that accrues whether the battery cycles or sits idle, so including it in marginal dispatch would make the battery skip profitable spreads.
  - *Pure cycle-wear math (6,000 LFP cycles):* `2,250 / 6,000 ≈ 0.37 SEK/kWh` (cell-module replacement) to `3,370 / 6,000 ≈ 0.56 SEK/kWh` (full system).
  - *Calendar-limited discount:* At `~300–400` cycles/year in Sweden, calendar life (~12–15 yr) is reached before `6,000` cycles, so the true marginal wear of an extra cycle is lower — set to **`0.25 SEK/kWh`** full cycle (enough to filter out noise without missing real spreads), split evenly (`0.5 * cycle_cost` on `P_chg` and `0.5 * cycle_cost` on `P_dis`) so `input_number.battery_cycle_cost` equals the full-cycle hurdle directly.
- **Terminal SOC value (`terminal_energy_value`):** Values energy remaining at the end of the 48 h horizon at `max(0, median * ETA_DIS)`, taking the pure median over a rolling 7-day history of 15-minute `buy_price`s persisted in `price_history.json` (`PriceHistory`, populated organically from the existing 48 h price feed). Stays invariant as earlier hours roll off and naturally charges on unusually cheap days (or drains on spikes) relative to the past week.
- **Cold-battery linear warmup ramp (`cold_charge_start_kw` + `solve_lp`):** Models outdoor Dyness LFP self-heating directly inside the LP as `P_chg(t) <= P_cold(T_t) + gamma * W(t)` where `W` accumulates charge energy with exponential decay (`WARMUP_DECAY = 0.88` per 15 min, `WARMUP_GAIN_KW_PER_KWH = 2.4`). Starts cold charging earlier and avoids cooling gaps, seeds `W0` from the live BMS charge-current limit (`33143` / `33206`) whenever `SOC < 90%`, and still dispatches full `10,000 W` on warmup-saturated slots so the BMS ramps immediately once cells warm.
- **14-day LFP top-balance (`BALANCE_INTERVAL_DAYS = 14`):** `SavingsTracker` persists `last_full_ts` (reset whenever `SOC >= 99%`). If 14 days pass without reaching full charge, `pick_balance_slot()` picks the cheapest charging window prior to the best upcoming peak and `solve_lp(..., balance_slot=...)` constrains the LP to reach `100%` SOC and hold it for one 15-minute slot so Dyness passive cell balancing and BMS SOC calibration complete without blind forced charging.
- **LP-native floor recovery (`floor_recovery_plan`):** When SOC drops to `<= 9%` (`SOC_RECOVERY_TRIGGER_PCT = 9.0`, leaving a 1% deadband at `10%` to avoid chatter), `solve_lp()` keeps the true starting energy instead of clamping up to `E_MIN`, forbids further discharge (`>= e0`), and requires recovery back to `E_MIN` (`11%`) within 24 h (`96` slots, or end of horizon if shorter) so the LP picks the cheapest slot or folds recovery into a planned charge. At `<= 6%` (`SOC_CRITICAL_PCT`), recovery is enforced as soon as physically reachable under warmup and fuse limits.
- **Counterfactual shadow tracker (`ShadowTracker`):** Runs the same LP and savings accounting every 15 minutes on an independent virtual SOC (`battery_shadow.json`), reconstructing actual realized net house demand (load − PV) from the real grid and battery deltas so `sensor.battery_mpc_shadow_savings` benchmarks what MPC would have saved apples-to-apples against `sensor.battery_mpc_savings` when another controller (e.g., Tibber) steers the battery.
- **Exact Nord Pool vs. utility tariff math:** `sensor.nordpool_se3_48h_context` excludes `input_number.electricity_provider_markup` (`0.068 SEK/kWh` + 25% VAT = `+0.085 SEK/kWh`). `battery_mpc.py` computes `raw_spot = (np_price - energiskatt - grid_cost) / 1.25`, `buy_price = np_price + provider_markup * 1.25`, and `sell_price = raw_spot + grid_credit` (using `sensor.electricity_sales_price_garvarmyrvagen_8` for slot `0`), matching live utility sensors to 6 decimal places.
- **Input & solver safeguards:** `safe_fallback()` releases to `Self-Use` on unavailable/out-of-range SOC, stale/missing prices, or any unhandled exception. `LoadLearner` validates JSON records on startup and rejects `NaN`/`Inf`/out-of-range readings; `solve_lp()` bounds both `P_imp` and `P_exp` (`max(P_EXP_MAX_KW, -net_loads_kw[t])`) so high PV surplus on a full battery cannot make the LP infeasible.

### 6. Load & Solar Forecasting Model
1. **NIBE Heat Pump (`sensor.tot_consumption_33824`):** Piecewise-linear daily curve fitted on 158 complete 24 h days through `−8.7 °C` (`T_BAL_C = 13.5 °C`, `STANDBY = 2.454 kWh/day`, `SLOPE = 1.159 kWh/day/°C`, `SLOPE_BELOW_0_EXTRA = 1.515 kWh/day/°C`, `MAX_SLOT_KW = 5.0 kW`, `DAILY_CAP_KWH = 60.0 kWh`), distributed across each day by 5 price-rank quintile weights (`[1.227, 1.129, 1.046, 0.871, 0.727]`) and scaled online by `LoadLearner.hp_scale()` (`0.8–1.6`).
2. **Annex Heating (`ANNEX_GROUPS`):** Metered per group (`annex_hp`: `sensor.varmepump_energy` + `input_number.annex_target_temperature`; `floor_badrum`: `sensor.badrum_termostat_summation_delivered` and `floor_hall`: `sensor.hall_termostat_summation_delivered` + `input_number.annex_badrum_hall_target_temperature`). Learns `k` (kWh/day per °C ΔT) over the 14-day rolling window and distributes daily energy using the same price-rank quintile weights to match HA price-steered preheating.
3. **Untracked Heating (`ResHeat`) & Hourly Base Load (`Base`):** `LoadLearner.residual_model()` computes true house energy (`import - export + PV + bat_dis - bat_chg`), subtracts NIBE and Annex energy, and separates the residual via fixed-effects weighted least squares (within each `(is_weekend, hour)` bucket, ridge penalty `25.0`) into `beta * max(0, 15.0 - temp_c)` (`ResHeat`) plus an unbiased 24-hour weekday/weekend `Base` profile.
4. **Solar PV:** Uddevalla physical clear-sky model (`58.3455°N, 11.9440°E`, `tilt = 9.3°`, `azimuth = 223.1°`) + empirical Gaussian RBF shading correction (`_RBF`), scaled by SMHI hourly `cloud_coverage`.
5. **AppDaemon zero-stripping workaround:** AppDaemon's `set_state` recursively strips falsy `0.0` floats from attribute lists; `plan_solar`, `plan_buy`, and `plan_sell` replace exact zeros with `0.0001` so nighttime values are preserved and chart arrays stay aligned (`plan_soc` uses `soc_traj_real[1:]`, end-of-slot SOC matching `horizon_target_soc`).

---

## Setup & Deployment

### Prerequisites

- Python 3 + `make`
- `scp` key-based SSH access to `root@jakob` for AppDaemon deployment
- **In SolisCloud (one-time before enabling active control):**
  1. Turn **Solis AI OFF**.
  2. Enable **Allow Grid Charging** under Self-Use mode so `Solis Storage Control Mode` (`43110`) reads **`33`** (turning Solis AI off resets `43110` to `1`, which blocks `Charge` commands).
- **In Home Assistant:** Set `input_number.battery_cycle_cost` to `0.25`.

### Initial Setup

```bash
cp secrets.yaml.example secrets.yaml
# Edit secrets.yaml with Wi-Fi credentials, OTA password, and a 32-byte base64 API key
make setup
```

### Make Targets

| Command | Description |
| :--- | :--- |
| `make check` | Validate `solis-sniffer.yaml` (stdout suppressed so secrets are never printed) |
| `make build` | Compile the ESP-IDF firmware binary |
| `make deploy` | Compile and OTA-upload ESPHome firmware (`DEVICE=OTA`, or pass `DEVICE=/dev/ttyUSB0` for USB) |
| `make logs` | Stream live logs from the ESP32 |
| `make test-mpc` | Run offline unit tests (`tests/test_battery_mpc.py`) |
| `make check-mpc` | Run `test-mpc` and byte-compile `battery_mpc.py` |
| `make deploy-mpc` | Run `check-mpc`, then `scp battery_mpc.py` to `MPC_HOST:MPC_DEST` (default `root@jakob:/app_configs/a0d7b954_appdaemon/apps`) |
| `make clean` / `make distclean` | Clean ESPHome build caches (and `.venv` for `distclean`, preserving `secrets.yaml`) |

### AppDaemon Configuration (`/app_configs/a0d7b954_appdaemon/apps/apps.yaml`)

```yaml
battery_mpc:
  module: battery_mpc
  class: BatteryMPC
```



---

## Troubleshooting

- **Battery doesn't charge when `Solis MPC Command = Charge` (`Solis Battery Power = 0 W`):** Check `sensor.energi_solis_inverter_solis_storage_control_mode` (`43110`). If it reads `1`, enable **Allow Grid Charging** in SolisCloud under Self-Use so it reads `33`.
- **Plan sensor shows `Self-Use` (`status: fallback`):** Check AppDaemon logs for the exact `fallback_reason` (e.g., `Battery SOC unavailable`, stale `nordpool_se3_48h_context`, or solver error).
- **Resetting learner history (`load_learner.json`):** Located next to `battery_mpc.py` on the AppDaemon host; safe to delete if sensor IDs or record schemas change (`LoadLearner` rebuilds it over the next 14 days).
- **RS485 no signal / garbled bytes (`0xFF`, `0x7F`, `0xDF`):** Check the active Cat5 pair in **DC Volts** mode (`1–5 V DC` bursts); swap `A` and `B` wires on the A131 if bytes are inverted.
