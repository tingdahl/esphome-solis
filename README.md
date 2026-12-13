# Solis RS485 Sniffer (ESPHome)

Passive RS485 Modbus RTU sniffer for a Solis hybrid inverter (with a Dyness Tower Pro high-voltage battery) sharing an RS485 bus with an Enequi Core controller. Using ESPHome's `modbus_monitor`, it listens silently to Modbus traffic on the wire and publishes real-time power and cumulative energy telemetry to Home Assistant without interfering with Enequi Core polling.

## Hardware & Wiring

- **Controller**: M5Stack Atom Lite (`board: m5stack-atom`, ESP32, `esp-idf` framework)
- **RS485 Transceiver**: M5Stack Atomic RS485 Base (`SKU: A131`, SP3485EE transceiver)
- **UART Pinout**:
  - `RX`: `GPIO22`
  - `TX`: `GPIO19` (kept configured so the A131 auto-direction circuit stays properly biased in receive mode; the sniffer never transmits)
  - `DC24V` screw terminal: **leave empty**; power the Atom Lite via USB-C.
- **Physical Bus Tap**:
  - Insert a passive, straight-through RJ45 splitter on the RS485 COM cable between the Enequi Core and the Solis inverter (do **not** tap the CAN BMS port between the inverter and battery).
  - Verify the active RS485 twisted pair on your Cat5 T568B drop using a multimeter in **DC Volts** mode (`1–5 V DC` fluctuating bursts):
    - In this installation, the **Green pair (Pins 3 & 6: White/Green & Green)** carries the RS485 bus (`A` / `B`: positive DC probe → `A`, negative → `B`).
    - **White/Brown (Pin 7)** connects to `G` (common ground reference).
- **Bus Parameters**: `9600` baud, `8N1`, `rx_buffer_size: 512` (so 177-byte responses for 86-register sweeps do not overflow the default 256-byte UART RX buffer).

## Intercepted Modbus Registers & Sensors

The sniffer filters for Modbus Slave `1`, Function Code `0x04` (Read Input Registers), across the blocks actively polled by the Enequi Core:

| Register Block | Register(s) | Type / Scaling | ESPHome Sensor Name | Notes / Sign Convention |
| :--- | :--- | :--- | :--- | :--- |
| `33132..33217` | `33133` | `U16 × 0.1` (V) | `Solis Battery Voltage` | Throttled average `5s` |
| `33132..33217` | `33139` | `U16` (%) | `Solis Battery SOC` | Throttled average `5s` |
| `33132..33217` | `33135` + `33149–33150` | `U16` dir + `U32` (W) | `Solis Battery Power` | `33135`: `0` = Charge (`+W`), `1` = Discharge (`-W`); `2s` avg |
| `33132..33217` | `33161–33162` | `U32 × 0.1` (kWh) | `Solis Battery Charge Total` | Lifetime cumulative `total_increasing` |
| `33132..33217` | `33165–33166` | `U32 × 0.1` (kWh) | `Solis Battery Discharge Total` | Lifetime cumulative `total_increasing` |
| `33132..33217` | `33169–33170` | `U32 × 0.1` (kWh) | `Solis Grid Import Total` | Lifetime cumulative `total_increasing` |
| `33132..33217` | `33173–33174` | `U32 × 0.1` (kWh) | `Solis Grid Export Total` | Lifetime cumulative `total_increasing` |
| `33048..33058` | `33057–33058` | `U32` (W) | `Solis PV Total Power` | Throttled average `2s` |
| Derived on ESP32 | `pv_power` integration | Riemann sum (`kWh`) | `Solis PV Energy` | Used because Enequi Core skips `33029`/`33035`; `restore: true` |
| `33250..33264` | `33257..33262` (`L1+L2+L3`) | `-(S32+S32+S32)` (W) | `Solis Meter Active Power` | Inverted sum so `+W` = grid import, `-W` = grid export; `2s` avg |

## Quick Start & Deployment

### Prerequisites

- `python3` and `make`
- USB-C cable for initial flashing (subsequent updates use Over-The-Air Wi-Fi by default)

### Setup

1. Create your local secrets file from the template:
   ```bash
   cp secrets.yaml.example secrets.yaml
   ```
2. Edit `secrets.yaml` with your Wi-Fi credentials, OTA password, and a 32-byte base64 API encryption key (`openssl rand -base64 32`).
3. Bootstrap the local Python virtual environment (`.venv`) with pinned ESPHome:
   ```bash
   make setup
   ```

### Make Targets

| Command | Description |
| :--- | :--- |
| `make help` | Show available targets and `DEVICE` override examples |
| `make setup` | Create `.venv` and install pinned dependencies from `requirements.txt` |
| `make check` | Validate `solis-sniffer.yaml` (stdout suppressed so secrets are never printed) |
| `make build` | Compile the ESP-IDF firmware binary |
| `make deploy` | Compile and upload over OTA (`DEVICE=OTA`, no log streaming) |
| `make deploy DEVICE=/dev/ttyUSB0` | Compile and flash over USB serial (for initial setup) |
| `make upload DEVICE=<host-or-ip>` | Upload an already-built binary to an explicit host/IP |
| `make run` | Compile, upload, and stream live logs |
| `make logs` | Stream live logs from the device (`DEVICE=OTA` or explicit address/port) |
| `make clean` | Clean ESPHome build, `idedata`, and storage caches |
| `make distclean` | Remove `.esphome` and `.venv` (preserves `secrets.yaml`) |

## Home Assistant Integration

1. **Pairing**: Home Assistant discovers the device via mDNS (`solis-rs485-sniffer.local`; standard DHCP works without a static IP). Under **Settings → Devices & Services → ESPHome**, click **Configure** and paste `api_encryption_key` from `secrets.yaml`.
2. **Energy Dashboard** (**Settings → Dashboards → Energy**):
   - **Solar Panels**: `Solis PV Energy`
   - **Home Battery Storage** (**Type of power measurement**: `Standard`):
     - Energy charged into the battery: `Solis Battery Charge Total`
     - Energy discharged from the battery: `Solis Battery Discharge Total`
     - Battery power sensor: `Solis Battery Power`
     - Battery state of charge sensor: `Solis Battery SOC`
   - **Electricity Grid**: Keep your utility/P1 meter as billing truth (or compare against `Solis Grid Import Total` and `Solis Grid Export Total`).
3. **Optional Derived Template Sensors** (in Home Assistant `configuration.yaml` or Template Helpers):
   - **House Load Power**: `[0, (grid + pv - bat) | round(0)] | max` using `sensor.solis_meter_active_power`, `sensor.solis_pv_total_power`, and `sensor.solis_battery_power`.
   - **Solis Battery Charge Power / Discharge Power**: split positive and negative values of `sensor.solis_battery_power` for power flow cards.

## Troubleshooting

- **No signal / empty logs**: Measure all 4 Cat5 twisted pairs with a multimeter in **DC Volts** mode (not AC mode, which picks up capacitive phantom voltage on floating pairs). The live RS485 pair shows `1–5 V DC` bursts; wire the positive probe to `A` and negative probe to `B`.
- **Garbled bytes (`0xFF`, `0x7F`, `0xDF`) and `parse failed` warnings**: `A` and `B` polarity is inverted. Swap the two wires in terminals `A` and `B` on the A131 (no re-flash required).
- **Debugging raw UART traffic**: Temporarily add a `uart.debug` block with `dummy_receiver: true` (and comment out `modbus:` / `modbus_monitor:`) to inspect raw RX hex frames. Remove `uart.debug` in production, as logging long frames over Wi-Fi introduces mid-frame delays that split the 177-byte 86-register response.

## Shadow Battery MPC (AppDaemon)

`shadow_battery_mpc.py` is an AppDaemon app that plans battery charge/discharge with an LP over the 48 h Nord Pool prices, a clear-sky PV model (same model as `solare_estimate.py`, inlined) and a load forecast:

- **NIBE heating**: piecewise-linear daily curve vs outdoor temperature plus price-rank weights (fitted with `tools/hp_model/` on Jul-Dec 2026 HA statistics), scaled by a learned `hp_scale`.
- **Annex heating** (low setpoints): `k * max(0, setpoint - T)` per group, with setpoints read from the `input_number` helpers and `k` learned from `sensor.varmepump_energy`. The floor-heating `k` stays at its prior until an energy sensor is set in `ANNEX_GROUPS`.
- **Base load**: rolling 14-day mean of (house - NIBE - Annex heating) per hour and weekday/weekend, where house = grid import - export + PV + battery discharge - battery charge. State is kept in `load_learner.json` next to the app (delete it if the record format changes).

| Command | Description |
| :--- | :--- |
| `make test-mpc` | Offline unit tests (`tests/`, AppDaemon/numpy/scipy stubbed) |
| `make check-mpc` | Tests plus byte-compile |
| `make deploy-mpc` | Run `check-mpc`, then `scp shadow_battery_mpc.py` to `MPC_HOST:MPC_DEST` (default `root@jakob:/app_configs/a0d7b954_appdaemon/apps`) |
