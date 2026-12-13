CONFIG ?= solis-sniffer.yaml
SECRETS ?= secrets.yaml
VENV ?= .venv
PYTHON ?= python3
ESPHOME := $(VENV)/bin/python -m esphome
DEVICE ?= OTA

# Shadow battery MPC (AppDaemon app on Home Assistant)
MPC_APP ?= shadow_battery_mpc.py
MPC_HOST ?= root@jakob
MPC_DEST ?= /app_configs/a0d7b954_appdaemon/apps

.DEFAULT_GOAL := help

.PHONY: help setup check check-secrets build upload deploy run logs clean distclean test-mpc check-mpc deploy-mpc

help:
	@echo "Solis RS485 Sniffer (ESPHome)"
	@echo ""
	@echo "Targets:"
	@echo "  setup      Create $(VENV) and install pinned ESPHome dependencies"
	@echo "  check      Validate $(CONFIG) without printing resolved secrets"
	@echo "  build      Compile firmware binary from $(CONFIG)"
	@echo "  deploy     Compile and upload firmware without streaming logs (DEVICE=$(DEVICE))"
	@echo "  upload     Upload already-compiled firmware (DEVICE=$(DEVICE))"
	@echo "  run        Compile, upload, and stream device logs (DEVICE=$(DEVICE))"
	@echo "  logs       Stream logs from device (DEVICE=$(DEVICE))"
	@echo "  test-mpc   Run offline unit tests for $(MPC_APP)"
	@echo "  check-mpc  Run the tests and byte-compile $(MPC_APP)"
	@echo "  deploy-mpc scp $(MPC_APP) to $(MPC_HOST):$(MPC_DEST) (runs check-mpc first)"
	@echo "  clean      Clean ESPHome build, idedata, and storage caches"
	@echo "  distclean  Remove .esphome cache and $(VENV) (preserves $(SECRETS))"
	@echo ""
	@echo "Examples:"
	@echo "  make deploy                       # OTA update via mDNS (default)"
	@echo "  make deploy DEVICE=/dev/ttyUSB0   # Initial USB serial flash"
	@echo "  make logs DEVICE=<host-or-ip>     # Stream logs from explicit address"

$(VENV)/.installed: requirements.txt
	@test -x "$(VENV)/bin/python" || $(PYTHON) -m venv "$(VENV)"
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	@touch "$(VENV)/.installed"

check-secrets:
	@if [ ! -f "$(SECRETS)" ]; then \
		echo "Error: $(SECRETS) not found. Copy secrets.yaml.example to $(SECRETS) and fill in your values." >&2; \
		exit 1; \
	fi

setup: $(VENV)/.installed
	@if [ ! -f "$(SECRETS)" ]; then \
		echo "Reminder: Copy secrets.yaml.example to $(SECRETS) and fill in your values."; \
	else \
		echo "Setup complete. $(SECRETS) is present."; \
	fi

check: $(VENV)/.installed check-secrets
	$(ESPHOME) config "$(CONFIG)" > /dev/null
	@echo "Configuration $(CONFIG) is valid."

build: $(VENV)/.installed check-secrets
	$(ESPHOME) compile "$(CONFIG)"

upload: $(VENV)/.installed check-secrets
	$(ESPHOME) upload --device "$(DEVICE)" "$(CONFIG)"

deploy: $(VENV)/.installed check-secrets
	$(ESPHOME) run --no-logs --device "$(DEVICE)" "$(CONFIG)"

run: $(VENV)/.installed check-secrets
	$(ESPHOME) run --device "$(DEVICE)" "$(CONFIG)"

logs: $(VENV)/.installed check-secrets
	$(ESPHOME) logs --device "$(DEVICE)" "$(CONFIG)"

clean:
	@if [ -x "$(VENV)/bin/python" ]; then \
		$(ESPHOME) clean "$(CONFIG)" || true; \
	fi
	rm -rf .esphome/build .esphome/idedata .esphome/storage

distclean:
	rm -rf .esphome "$(VENV)"

test-mpc:
	python3 -m unittest discover -s tests

check-mpc: test-mpc
	python3 -m py_compile $(MPC_APP)

deploy-mpc: check-mpc
	scp $(MPC_APP) $(MPC_HOST):$(MPC_DEST)
