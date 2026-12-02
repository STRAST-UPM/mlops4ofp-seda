############################################
# AUTOMATIC LOADING OF ENVIRONMENT VARIABLES
# (MLflow, etc.)
############################################

# ============================================================
# EXECUTION ENVIRONMENT
# ============================================================
# Official way (students): Docker container with Python 3.11 and every
# dependency already installed (see Dockerfile and compose.yaml):
#
#     docker compose run --rm mlops        # opens a terminal in the container
#     make setup && make data              # (inside the container)
#
# Inside the container the variable MLOPS4OFP_CONTAINER=1 is defined
# and the python3 of the container is used (any local .venv is ignored).
#
# Native way (lecturer/development only): `make setup-native` creates .venv
# with uv (or with python3.11 if there is no uv) from requirements.lock.
# ============================================================

PYTHON_VERSION := 3.11

ifeq ($(MLOPS4OFP_CONTAINER),1)
IN_CONTAINER := 1
VENV_PY := python3
else
IN_CONTAINER :=
VENV_PY := .venv/bin/python3
# Tools of .venv (dvc, mlflow, jupyter) first in native mode
export PATH := $(CURDIR)/.venv/bin:$(PATH)
endif

# Native mode only: uv or, failing that, the python3.11 of the system
UV ?= $(shell command -v uv 2>/dev/null || \
        (test -x $(HOME)/.local/bin/uv && echo $(HOME)/.local/bin/uv) || \
        (test -x $(HOME)/.cargo/bin/uv && echo $(HOME)/.cargo/bin/uv))
PY311 ?= $(shell command -v python3.11 2>/dev/null || \
        (test -x /opt/homebrew/bin/python3.11 && echo /opt/homebrew/bin/python3.11) || \
        (test -x /usr/local/bin/python3.11 && echo /usr/local/bin/python3.11))


# If .mlops4ofp/env.sh exists it is included automatically
# and its variables reach every make command.
#
# There is no need to `source` it by hand.
#
ifneq ("$(wildcard .mlops4ofp/env.sh)","")
include .mlops4ofp/env.sh
export
endif

############################################
# SETUP — MLOps4OFP (once)
############################################

SETUP_PY = setup/setup.py
SETUP_ENV = .mlops4ofp/env.sh
SETUP_CFG ?= setup/local.yaml

help-setup:
	@echo "=============================================="
	@echo " MLOps4OFP — PROJECT SETUP"
	@echo "=============================================="
	@echo ""
	@echo "Run ONCE per copy of the project. The configuration is stored in the"
	@echo "project folder, so it is kept between sessions: in a new session just"
	@echo "open the container again (docker compose run --rm mlops)."
	@echo ""
	@echo "  Everything runs INSIDE the Docker container:"
	@echo "      docker compose run --rm mlops"
	@echo ""
	@echo "  make setup"
	@echo "      Configure the project in local mode (setup/local.yaml):"
	@echo "      local git repository and identity, local DVC storage, MLflow."
	@echo "      Safe to repeat: an existing setup is not changed."
	@echo ""
	@echo "  make setup SETUP_CFG=setup/remote.yaml"
	@echo "      The same with another configuration (lecturer demo)"
	@echo ""
	@echo "  make check-setup"
	@echo "      Check the environment (libraries, tools) and the setup"
	@echo ""
	@echo "  make data"
	@echo "      Unpack data/raw.csv.gz into data/raw.csv (once)"
	@echo ""
	@echo "  make test"
	@echo "      Run the automated tests of the platform"
	@echo ""
	@echo "  make clean-setup"
	@echo "      Remove only the setup configuration (.mlops4ofp/), after confirmation."
	@echo "      Results, DVC data and git history are kept."
	@echo ""
	@echo "=============================================="

setup:
ifeq ($(IN_CONTAINER),1)
	@echo "==> Project setup in the container (config: $(SETUP_CFG))"
	@$(VENV_PY) $(SETUP_PY) --config $(SETUP_CFG)
else
	@echo ""
	@echo "[ERROR] This project runs inside the Docker container."
	@echo "  1. Start Docker Desktop."
	@echo "  2. In the project folder:  docker compose run --rm mlops"
	@echo "  3. Inside the container:   make setup"
	@echo "  See READMEs/README-setup.md"
	@echo "  (Lecturer/development without Docker: make setup-native)"
	@exit 1
endif

setup-native:
	@echo "==> NATIVE setup (lecturer/development only) (config: $(SETUP_CFG))"
	@if [ -n "$(UV)" ]; then \
		if [ ! -x $(VENV_PY) ]; then \
			echo "==> Creating .venv with Python $(PYTHON_VERSION) using uv (downloaded if needed)"; \
			$(UV) venv --python $(PYTHON_VERSION) .venv || exit 1; \
		else \
			echo "==> .venv already exists"; \
		fi; \
		echo "==> Installing the pinned dependencies (requirements.lock) with uv"; \
		$(UV) pip sync --python $(VENV_PY) requirements.lock || exit 1; \
	elif [ -n "$(PY311)" ]; then \
		echo "==> uv not found: using $(PY311) (slower alternative)"; \
		if [ ! -x $(VENV_PY) ]; then $(PY311) -m venv .venv || exit 1; fi; \
		$(VENV_PY) -m pip install --upgrade pip -q || exit 1; \
		echo "==> Installing the pinned dependencies (requirements.lock) with pip"; \
		$(VENV_PY) -m pip install -r requirements.lock || exit 1; \
	else \
		echo ""; \
		echo "[ERROR] 'uv' not found. Install it with:"; \
		echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"; \
		echo "  (or on macOS: brew install uv) and open a new terminal."; \
		echo "  See READMEs/README-setup.md"; \
		exit 1; \
	fi
	@$(VENV_PY) $(SETUP_PY) --config $(SETUP_CFG)


check-setup:
	@echo "==> Checking the environment (libraries and tools)"
	@$(PYTHON) setup/check_env.py
	@echo "==> Checking the project setup"
	@$(VENV_PY) setup/check_setup.py

# ------------------------------------------------------------
# RAW DATA: unpack data/raw.csv.gz -> data/raw.csv
# (raw.csv exceeds GitHub's 100 MB limit; only the .gz is in git. The .gz may
# also be distributed separately: it must be placed at data/raw.csv.gz)
# ------------------------------------------------------------
RAW_GZ  := data/raw.csv.gz
RAW_CSV := data/raw.csv

data:
	@test -f $(RAW_GZ) || (echo "[ERROR] $(RAW_GZ) not found."; \
		echo "  Download the dataset file raw.csv.gz (course Moodle), put it in the data/ folder of the project and run make data again."; exit 1)
	@if [ -f $(RAW_CSV) ]; then \
		echo "==> $(RAW_CSV) already exists (not overwritten)"; \
	else \
		echo "==> Unpacking $(RAW_GZ) -> $(RAW_CSV)"; \
		gunzip -k -c $(RAW_GZ) > $(RAW_CSV); \
		echo "==> Done: $$(wc -l < $(RAW_CSV)) lines"; \
	fi

# ------------------------------------------------------------
# TESTS: automated tests of the platform (tests/), inside the container
# ------------------------------------------------------------
test:
	@test -d tests || (echo "[INFO] The automated tests are not part of the course copy of the platform."; exit 1)
	@$(PYTHON) -m pytest tests -q

# ------------------------------------------------------------
# LOCK (lecturer): regenerate requirements.lock from requirements.txt
# for macOS (Intel and Apple Silicon), Linux and WSL; then: docker compose build
# ------------------------------------------------------------
lock:
	@test -n "$(UV)" || (echo "[ERROR] uv is not installed"; exit 1)
	$(UV) pip compile requirements.txt --universal --python-version $(PYTHON_VERSION) -o requirements.lock

# Removes only .mlops4ofp/ (the setup configuration). It never removes .dvc/
# (versioned), .dvc_storage/ (published data), executions/ or git history.
# Asks for confirmation; CONFIRM=yes skips it (scripts).
clean-setup:
	@echo "This removes the setup configuration (.mlops4ofp/)."
	@echo "Results (executions/), DVC data (.dvc_storage/) and git history are kept."
	@if [ "$(CONFIRM)" != "yes" ]; then \
		printf "Type yes to continue: "; read answer; \
		[ "$$answer" = "yes" ] || { echo "Cancelled: nothing was removed."; exit 1; }; \
	fi
	@rm -rf .mlops4ofp
	@echo "[OK] Setup configuration removed. Run make setup to configure the project again."

############################################
# ADMIN — DVC GARBAGE COLLECTION (PELIGRO)
############################################

gc-admin:
	@echo "==============================================="
	@echo " ⚠️  DVC GARBAGE COLLECTION — ADMINISTRATOR ⚠️"
	@echo "==============================================="
	@echo ""
	@echo "This operation PERMANENTLY deletes"
	@echo "the DVC blobs not referenced by ANY commit."
	@echo ""
	@echo "Remote affected: 'storage'"
	@echo ""
	@echo "Do NOT run it unless you know exactly what you are doing."
	@echo ""
	@read -p "Type EXACTLY 'GC-ADMIN' to continue: " CONFIRM; \
	if [ "$$CONFIRM" != "GC-ADMIN" ]; then \
		echo "[ABORT] Operation cancelled."; exit 1; \
	fi
	@echo ""
	@echo "==> Running dvc gc (this may take a while)..."
	@$(DVC) gc -r storage --all-branches --all-tags --all-commits --force
	@echo ""
	@echo "[OK] Garbage collection completed on the DVC remote."




############################################
# EXECUTION ENVIRONMENT (PIPELINE)
############################################

ifeq ($(IN_CONTAINER),1)
PYTHON := python3
DVC := dvc
else ifneq ("$(wildcard .venv/bin/python3)","")
PYTHON := .venv/bin/python3
DVC := .venv/bin/dvc
else
# Without .venv, use the executables of the system so that targets
# such as `make setup`, which create the virtual environment, can run.
PYTHON := python3
DVC := dvc
endif

$(info [INFO] Python interpreter: $(PYTHON))

# Outside the Docker container (and without the lecturer's native .venv) the phases cannot run:
# stop at once with a clear message instead of a Python traceback (e.g. "No module named matplotlib").
ifneq ($(IN_CONTAINER),1)
ifeq ("$(wildcard $(VENV_PY))","")
ifneq ($(filter-out setup setup-native lock help help% check-variant-format,$(MAKECMDGOALS)),)
$(error You are on your computer, outside the Docker container. Open the container first, in the repository folder and with Docker Desktop running:  docker compose run --rm mlops   and then run the same make command again (practical guide, section 4.2))
endif
endif
endif

############################################
# Generic targets per phase (reused)
############################################

script-run-generic: check-variant-format
	@echo "==> Running phase $(PHASE) for variant $(VARIANT)"
	$(PYTHON) $(SCRIPT) --variant $(VARIANT)


############################################
# VARIANT GENERIC (creates the variant on disk and registers it)
############################################
variant-generic: check-variant-format
	@echo "==> Creating variant $(PHASE):$(VARIANT)"
	@$(PYTHON) mlops4ofp/tools/params_manager.py create-variant --phase $(PHASE) --variant $(VARIANT) $(if $(RAW),--raw $(RAW)) $(EXTRA_SET_FLAGS)
	@echo "==> Next: make script$(shell echo $(PHASE) | cut -c2)-run VARIANT=$(VARIANT)"

publish-generic: check-variant-format
	@echo "==> Checking variant $(PHASE):$(VARIANT)"
	$(PYTHON) mlops4ofp/tools/traceability.py validate-variant --phase $(PHASE) --variant $(VARIANT)
	@echo "==> Adding the variant files to DVC"
	@for ext in $(PUBLISH_EXTS); do \
	  dvc add $(VARIANTS_DIR)/$(VARIANT)/*.$$ext || true; \
	done
	@for d in $(PUBLISH_DIRS); do \
	  dvc add $(VARIANTS_DIR)/$(VARIANT)/$$d || true; \
	done
	@git add -f $(VARIANTS_DIR)/$(VARIANT)/*.dvc || true
	@git add $(VARIANTS_DIR)/variants.yaml || true
	@git commit -m "publish variant: $(PHASE) $(VARIANT)" || true
	@# The DVC remote 'storage' must exist (local folder .dvc_storage by default)
	@if ! $(DVC) remote list 2>/dev/null | grep -q "^storage"; then \
		echo "[ERROR] DVC remote 'storage' is not configured. Run make setup"; exit 1; \
	fi
	@# A git remote 'publish' is only used in the lecturer's remote configuration;
	@# in local mode (git.mode=none) the commit stays local.
	@MODE=$$($(PYTHON) scripts/check_publish_mode.py); \
	if [ "$$MODE" = "publish" ]; then \
		echo "[INFO] Git remote 'publish' found: pushing"; \
		git push publish HEAD:main || echo "[WARN] git push publish failed"; \
	elif [ "$$MODE" = "none" ]; then \
		echo "[INFO] Local mode: the commit stays in the local git repository"; \
	else \
		echo "[ERROR] No git remote 'publish' and the setup is not in local mode. Run make setup"; exit 1; \
	fi
	@# Finally, copy the data to the DVC storage (local folder or remote)
	@$(DVC) push -r storage || (echo "[WARN] dvc push failed (credentials or access); the phase results are not affected"; exit 1)
	@echo "[OK] Variant $(PHASE):$(VARIANT) published"

remove-generic: check-variant-format
	@echo "==> Checking that variant $(PHASE):$(VARIANT) has no children…"
	$(PYTHON) mlops4ofp/tools/traceability.py can-delete --phase $(PHASE) --variant $(VARIANT)
	@echo "==> Removing the variant folder"
	rm -rf $(VARIANTS_DIR)/$(VARIANT)
	@echo "==> Updating the variant registry"
	$(PYTHON) mlops4ofp/tools/params_manager.py delete-variant --phase $(PHASE) --variant $(VARIANT)
	@echo "==> Local git commit of the removal"
	@git add -A $(VARIANTS_DIR)
	@git commit -m "remove variant: $(PHASE) $(VARIANT)" -- $(VARIANTS_DIR) || true
	@# The git remote 'publish' is only used in the lecturer's remote configuration
	@MODE=$$($(PYTHON) scripts/check_publish_mode.py); \
	if [ "$$MODE" = "publish" ]; then \
		git push publish HEAD:main || echo "[WARN] git push publish failed"; \
	elif [ "$$MODE" = "none" ]; then \
		echo "[INFO] Local mode: the commit stays in the local git repository"; \
	else \
		echo "[ERROR] No git remote 'publish' and the setup is not in local mode. Run make setup"; exit 1; \
	fi
	@echo "[OK] Variant $(PHASE):$(VARIANT) removed."

check-dvc-generic:
	@echo "===== CHECKING DVC STATUS ($(PHASE)) ====="
	@echo "[Checking local DVC...]"
	@$(DVC) status --cloud 2>/dev/null && echo "[OK] Local DVC clean" || echo "[WARN] Local DVC has changes"
	@echo "[Checking remote DVC (storage)...]"
	@$(DVC) status -r storage -c 2>/dev/null && echo "[OK] Remote up to date" || echo "[WARN] Remote missing data"
	@echo "================================"

check-results-generic: check-variant-format
	@test -n "$(PHASE)" || (echo "[ERROR] PHASE not defined"; exit 1)
	@test -n "$(VARIANTS_DIR)" || (echo "[ERROR] VARIANTS_DIR not defined"; exit 1)
	@test -n "$(VARIANT)" || (echo "[ERROR] VARIANT not defined"; exit 1)
	@test -n "$(CHECK_FILES)" || (echo "[ERROR] CHECK_FILES not defined"; exit 1)
	@echo "===== CHECKING $(PHASE) results ($(VARIANT)) ====="
	@MISSING=0; \
	for f in $(CHECK_FILES); do \
	  if [ -f $(VARIANTS_DIR)/$(VARIANT)/$$f ]; then \
	    echo "[OK] $$f"; \
	  else \
	    echo "[FAIL] Missing $$f"; \
	    MISSING=1; \
	  fi; \
	done; \
	echo "================================"; \
	if [ $$MISSING -eq 1 ]; then echo "[ERROR] Some files missing"; exit 1; fi
	@if [ -f $(VARIANTS_DIR)/$(VARIANT)/$(PHASE)_summary.json ]; then \
	  $(PYTHON) mlops4ofp/tools/report.py check --phase $(PHASE) --variant $(VARIANT); \
	fi

# Deletes every variant of a phase and its registry, without checking children
# (use removeN for a single variant). Asks for confirmation; CONFIRM=yes skips it.
clean-phase-generic:
	@echo "This deletes ALL the variants of $(PHASE) and their results (children in later phases are not checked)."
	@if [ "$(CONFIRM)" != "yes" ]; then \
		printf "Type yes to continue: "; read answer; \
		[ "$$answer" = "yes" ] || { echo "Cancelled: nothing was removed."; exit 1; }; \
	fi
	rm -rf $(VARIANTS_DIR)/v*
	rm -f $(VARIANTS_DIR)/variants.yaml
	@echo "[OK] All variants of $(PHASE) removed"

export-generic: check-variant-format
	@test -n "$(PHASE)" || (echo "[ERROR] PHASE not defined"; exit 1)
	@test -n "$(VARIANTS_DIR)" || (echo "[ERROR] VARIANTS_DIR not defined"; exit 1)
	@test -n "$(VARIANT)" || (echo "[ERROR] VARIANT not defined"; exit 1)
	@echo "==> Exporting artifacts of $(PHASE):$(VARIANT)"
	@mkdir -p $(EXPORT_DIR)
	@for f in $(EXPORT_FILES); do \
	  if [ -f $(VARIANTS_DIR)/$(VARIANT)/$$f ]; then \
	    cp $(VARIANTS_DIR)/$(VARIANT)/$$f $(EXPORT_DIR)/; \
	    echo "[OK] Copied $$f"; \
	  else \
	    echo "[WARN] Not found $$f"; \
	  fi; \
	done
	@echo "[OK] Export completed: $(EXPORT_DIR)/"


remove-phase-all:
	@echo "==> Removing ALL the variants of phase $(PHASE) (SAFE mode)"
	@test -d "$(VARIANTS_DIR)" || \
	  (echo "[INFO] $(VARIANTS_DIR) does not exist. Nothing to remove."; exit 0)

	@for v in $$(ls $(VARIANTS_DIR) | grep '^v[0-9]\{3\}$$'); do \
	  echo "----> Removing $(PHASE):$$v"; \
	  $(MAKE) remove-generic PHASE=$(PHASE) VARIANTS_DIR=$(VARIANTS_DIR) VARIANT=$$v || exit 1; \
	done

	@echo "[OK] Phase $(PHASE) completely removed (safe mode)"




##########################################
# DVC REMOTE MANAGEMENT
##########################################

switch-remote-local:
	$(PYTHON) setup/switch_remote_local.py

switch-remote-public:
	$(PYTHON) setup/switch_remote_dagshub_public.py

switch-remote-private:
	$(PYTHON) setup/switch_remote_dagshub_private.py

check-remotes:
	$(PYTHON) setup/check_remotes.py

############################################
# P01 — EXPLORE
############################################

PHASE1=01_explore
SCRIPT1=scripts/01_explore.py

# Folder of the variants of this phase
VARIANTS_DIR_01 = executions/$(PHASE1)

############################################
# VARIANT NAME FORMAT: vNNN (all phases)
############################################
# Usage: make <target> VARIANT=vNNN

check-variant-format:
	@test -n "$(VARIANT)" || (echo "[ERROR] Give VARIANT=vNNN"; exit 1)
	@if ! echo $(VARIANT) | grep -Eq '^v[0-9]{3}$$'; then \
	    echo "[ERROR] Wrong VARIANT format: $(VARIANT)"; \
	    echo "        It must be vNNN (e.g. v101, v102)"; \
	    exit 1; \
	fi

############################################
# 1. CREATE A P01 VARIANT
############################################
# Usage:
#   make variant1 VARIANT=vNNN RAW=data/raw.csv \
#        [CLEANING_STRATEGY=none|basic|full] \
#        [NAN_VALUES='[-999999]'] \
#        [ERROR_VALUES='{"Outlet_Temperature": [-52.5]}']

variant1: check-variant-format
	@test -n "$(RAW)" || (echo "[ERROR] Give RAW=<dataset file>, e.g. RAW=data/raw.csv"; exit 1)
	@$(eval SET_LIST := )
	@$(if $(strip $(CLEANING_STRATEGY)),$(eval SET_LIST += --set cleaning_strategy='$(CLEANING_STRATEGY)'))
	@$(if $(strip $(NAN_VALUES)),$(eval SET_LIST += --set nan_values='$(NAN_VALUES)'))
	@$(if $(strip $(ERROR_VALUES)),$(eval SET_LIST += --set error_values_by_column='$(strip $(ERROR_VALUES))'))
	@$(MAKE) variant-generic PHASE=$(PHASE1) VARIANT=$(VARIANT) RAW=$(RAW) EXTRA_SET_FLAGS="$(SET_LIST)"

############################################
# 2. RUN THE PHASE
############################################
script1-run:
	$(MAKE) script-run-generic PHASE=$(PHASE1) SCRIPT=$(SCRIPT1) VARIANT=$(VARIANT)

############################################
# 3. CHECK THE RESULTS
############################################
# Files present + status and validity checks of the last run
script1-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE1) VARIANTS_DIR=$(VARIANTS_DIR_01) \
		VARIANT=$(VARIANT) CHECK_FILES="01_explore_dataset.parquet \
		01_explore_metadata.json 01_explore_params.json 01_explore_summary.json 01_explore_report.html"

script1-check-dvc:
	$(MAKE) check-dvc-generic PHASE=$(PHASE1)

############################################
# 4. PUBLISH A VARIANT (local DVC + git)
############################################
# Usage: make publish1 VARIANT=v101

publish1: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE1) VARIANTS_DIR=$(VARIANTS_DIR_01) \
		PUBLISH_EXTS="parquet json html" VARIANT=$(VARIANT)

############################################
# 5. REMOVE A VARIANT (only if it has no children)
############################################
# Usage: make remove1 VARIANT=v101

remove1: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE1) VARIANTS_DIR=$(VARIANTS_DIR_01) VARIANT=$(VARIANT)

############################################
# 6. CLEAN THE WHOLE PHASE
############################################
clean1-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE1) VARIANTS_DIR=$(VARIANTS_DIR_01)

remove1-all:
	$(MAKE) remove-phase-all PHASE=$(PHASE1) VARIANTS_DIR=$(VARIANTS_DIR_01)

tag1-stage-ready:
	git tag stage-ready-fase01
	git push origin stage-ready-fase01

tag1-script-ready:
	git tag script-ready-fase01
	git push origin script-ready-fase01

tag1-stable:
	git tag stable-fase01
	git push origin stable-fase01

############################################
# 7. HELP
############################################

help1:
	@echo "==============================================="
	@echo " P01 — EXPLORE (CRISP-DM: Data Understanding)"
	@echo "==============================================="
	@echo ""
	@echo " 1. CREATE A VARIANT (P01 has no parent):"
	@echo "   make variant1 VARIANT=v101 RAW=data/raw.csv \\"
	@echo "       [CLEANING_STRATEGY=none|basic|full] [NAN_VALUES='[-999999]'] \\"
	@echo "       [ERROR_VALUES='{\"Outlet_Temperature\": [-52.5]}']"
	@echo "     none   keep every value (the report shows the invalid values found)"
	@echo "     basic  values in NAN_VALUES become missing"
	@echo "     full   basic + ERROR_VALUES per variable; rows with every variable missing are dropped"
	@echo ""
	@echo " 2. RUN:"
	@echo "   make script1-run VARIANT=v101"
	@echo "     Report: executions/01_explore/v101/01_explore_report.html"
	@echo ""
	@echo " 3. CHECK:"
	@echo "   make script1-check-results VARIANT=v101   # files, status and validity checks"
	@echo "   make script1-check-dvc                    # DVC status"
	@echo ""
	@echo " 4. PUBLISH (local DVC + git commit):"
	@echo "   make publish1 VARIANT=v101"
	@echo ""
	@echo " REMOVE / CLEAN:"
	@echo "   make remove1 VARIANT=v101                 # only if it has no P02 children"
	@echo "   make clean1-all                           # all P01 variants"
	@echo ""
	@echo "==============================================="

# ==========================================
# P02 — PREPARE EVENTS
# ==========================================

PHASE2=02_prepareeventsds
VARIANTS_DIR_02 = executions/$(PHASE2)
SCRIPT2=scripts/02_prepareeventsds.py

############################################
# 1. CREATE A P02 VARIANT (parent: a P01 variant)
############################################
# Usage:
#   make variant2 VARIANT=vNNN PARENT=v1NN BANDS="40 60 80" \
#        NAN=keep|discard [STRATEGY=transitions|levels|both] [TU=<seconds>]

variant2: check-variant-format
	@test -n "$(PARENT)" || (echo "[ERROR] Give PARENT=vNNN (a P01 variant)"; exit 1)
	@test -n "$(BANDS)" || (echo "[ERROR] Give BANDS=\"40 60 80\" (band limits, % of [min, max] of each variable)"; exit 1)
	@test -n "$(NAN)" || (echo "[ERROR] Give NAN=keep|discard"; exit 1)
	@$(eval BANDS_YAML := [$(shell echo $(BANDS) | sed 's/ /, /g')] )
	@$(eval SET_TU := $(if $(strip $(TU)),--set Tu=$(TU),))
	@$(eval SET_LIST := --set band_thresholds_pct='$(BANDS_YAML)' \
		$(if $(strip $(STRATEGY)),--set event_strategy=$(STRATEGY),) \
		--set nan_handling=$(NAN) \
		--set parent_variant=$(PARENT) $(SET_TU))
	@$(MAKE) variant-generic PHASE=$(PHASE2) VARIANT=$(VARIANT) EXTRA_SET_FLAGS="$(SET_LIST)"

############################################
# 2. RUN THE PHASE
############################################
script2-run: check-variant-format
	$(MAKE) script-run-generic PHASE=$(PHASE2) SCRIPT=$(SCRIPT2) VARIANT=$(VARIANT)

############################################
# 3. CHECK THE RESULTS
############################################
script2-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE2) VARIANTS_DIR=$(VARIANTS_DIR_02) \
		VARIANT=$(VARIANT) CHECK_FILES="02_prepareeventsds_dataset.parquet \
		02_prepareeventsds_bands.json 02_prepareeventsds_event_catalog.json \
		02_prepareeventsds_metadata.json 02_prepareeventsds_params.json \
		02_prepareeventsds_summary.json 02_prepareeventsds_report.html"

script2-check-dvc:
	$(MAKE) check-dvc-generic PHASE=$(PHASE2)

############################################
# 4. PUBLISH / REMOVE / CLEAN
############################################
publish2: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE2) VARIANTS_DIR=$(VARIANTS_DIR_02) \
		PUBLISH_EXTS="parquet json html" VARIANT=$(VARIANT)

remove2: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE2) VARIANTS_DIR=$(VARIANTS_DIR_02) VARIANT=$(VARIANT)

clean2-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE2) VARIANTS_DIR=$(VARIANTS_DIR_02)

remove2-all:
	$(MAKE) remove-phase-all PHASE=$(PHASE2) VARIANTS_DIR=$(VARIANTS_DIR_02)

tag2-stage-ready:
	git tag stage-ready-fase02
	git push origin stage-ready-fase02

tag2-script-ready:
	git tag script-ready-fase02
	git push origin script-ready-fase02

tag2-stable:
	git tag stable-fase02
	git push origin stable-fase02

# push2-stable (lecturer, remote configuration only): push the current branch
# and the tag stable-fase02 to the remote 'origin'
push2-stable:
	@git diff --quiet || (echo "[ERROR] There are uncommitted changes: commit or stash them first."; exit 1)
	@git diff --cached --quiet || (echo "[ERROR] There are staged changes not committed."; exit 1)
	@CURRENT_BRANCH=$$(git rev-parse --abbrev-ref HEAD); \
	echo "[INFO] Pushing branch '$$CURRENT_BRANCH' to origin..."; \
	git push origin $$CURRENT_BRANCH || exit 1
	@git tag -f stable-fase02
	@git push -f origin stable-fase02
	@echo "[OK] Branch and tag 'stable-fase02' pushed"

############################################
# 5. HELP
############################################

help2:
	@echo "==============================================="
	@echo " P02 — PREPARE EVENTS (CRISP-DM: Data Preparation)"
	@echo "==============================================="
	@echo ""
	@echo " 1. CREATE A VARIANT (parent: a P01 variant):"
	@echo "   make variant2 VARIANT=v201 PARENT=v101 BANDS=\"40 60 80\" \\"
	@echo "       NAN=keep [STRATEGY=transitions] [TU=<seconds>]"
	@echo "     BANDS     band limits as % of [min, max] of each variable (value ranges,"
	@echo "               not percentiles): \"40 60 80\" gives bands 0_40 40_60 60_80 80_100."
	@echo "               They name the events of every later phase of the lineage."
	@echo "     STRATEGY  transitions (default): an event when the value moves to another band."
	@echo "               levels (band of every observation) or both: one event per observation"
	@echo "               and variable, too much memory for the full dataset"
	@echo "     NAN       keep (an event <variable>_NaN_NaN per missing value) or discard"
	@echo "     TU        sampling interval in seconds; if not given, inherited from P01"
	@echo ""
	@echo " 2. RUN:"
	@echo "   make script2-run VARIANT=v201"
	@echo "     Report: executions/02_prepareeventsds/v201/02_prepareeventsds_report.html"
	@echo "     Event names for P04: executions/02_prepareeventsds/v201/02_prepareeventsds_event_catalog.json"
	@echo ""
	@echo " 3. CHECK:"
	@echo "   make script2-check-results VARIANT=v201   # files, status and validity checks"
	@echo ""
	@echo " 4. PUBLISH (local DVC + git commit):"
	@echo "   make publish2 VARIANT=v201"
	@echo ""
	@echo " REMOVE / CLEAN:"
	@echo "   make remove2 VARIANT=v201                 # only if it has no P03 children"
	@echo "   make clean2-all                           # all P02 variants"
	@echo ""
	@echo "==============================================="

# ==========================================
# P03 — PREPARE WINDOWS
# ==========================================

PHASE3=03_preparewindowsds
VARIANTS_DIR_03 = executions/$(PHASE3)
SCRIPT3=scripts/03_preparewindowsds.py

############################################
# 1. CREATE A P03 VARIANT (parent: a P02 variant)
############################################
# Usage (OW, LT, PW and STRIDE in units of Tu):
#   make variant3 VARIANT=vNNN PARENT=v2NN OW=600 LT=300 PW=200 \
#        WS=synchro|asynOW|withinPW|asynPW NAN=preserve|discard [STRIDE=1] [TU=<seconds>]

variant3: check-variant-format
	@test -n "$(PARENT)" || (echo "[ERROR] Give PARENT=vNNN (a P02 variant)"; exit 1)
	@test -n "$(OW)" || (echo "[ERROR] Give OW=<observation window, units of Tu>"; exit 1)
	@test -n "$(LT)" || (echo "[ERROR] Give LT=<lead time, units of Tu>"; exit 1)
	@test -n "$(PW)" || (echo "[ERROR] Give PW=<prediction window, units of Tu>"; exit 1)
	@test -n "$(WS)" || (echo "[ERROR] Give WS=synchro|asynOW|withinPW|asynPW"; exit 1)
	@test -n "$(NAN)" || (echo "[ERROR] Give NAN=preserve|discard"; exit 1)
	@$(eval SET_LIST := --set parent_variant=$(PARENT) \
		--set OW=$(OW) \
		--set LT=$(LT) \
		--set PW=$(PW) \
		--set window_strategy=$(WS) \
		--set nan_strategy=$(NAN) \
		$(if $(strip $(STRIDE)),--set stride=$(STRIDE),) \
		$(if $(strip $(TU)),--set Tu=$(TU),) )
	@$(MAKE) variant-generic PHASE=$(PHASE3) VARIANT=$(VARIANT) EXTRA_SET_FLAGS="$(SET_LIST)"

############################################
# 2. RUN THE PHASE
############################################
script3-run: check-variant-format
	$(MAKE) script-run-generic PHASE=$(PHASE3) SCRIPT=$(SCRIPT3) VARIANT=$(VARIANT)

############################################
# 3. CHECK THE RESULTS
############################################
script3-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE3) VARIANTS_DIR=$(VARIANTS_DIR_03) \
		VARIANT=$(VARIANT) CHECK_FILES="03_preparewindowsds_dataset.parquet \
		03_preparewindowsds_metadata.json 03_preparewindowsds_params.json \
		03_preparewindowsds_summary.json 03_preparewindowsds_report.html"

script3-check-dvc:
	$(MAKE) check-dvc-generic PHASE=$(PHASE3)

############################################
# 4. PUBLISH / REMOVE / CLEAN
############################################
publish3: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE3) VARIANTS_DIR=$(VARIANTS_DIR_03) \
		PUBLISH_EXTS="parquet json html" VARIANT=$(VARIANT)

remove3: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE3) VARIANTS_DIR=$(VARIANTS_DIR_03) VARIANT=$(VARIANT)

remove3-all:
	$(MAKE) remove-phase-all PHASE=$(PHASE3) VARIANTS_DIR=$(VARIANTS_DIR_03)

clean3-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE3) VARIANTS_DIR=$(VARIANTS_DIR_03)

############################################
# 5. EXPORT (dataset + metadata + P02 event catalog + README)
############################################
export3: check-variant-format
	@test -n "$(PARENT)" || (echo "[ERROR] Give PARENT=vNNN (the P02 variant of this P03 variant)"; exit 1)
	@mkdir -p exports/03_preparewindowsds/$(VARIANT)
	@cp executions/03_preparewindowsds/$(VARIANT)/03_preparewindowsds_dataset.parquet \
	    exports/03_preparewindowsds/$(VARIANT)/ && echo "[OK] dataset"
	@cp executions/03_preparewindowsds/$(VARIANT)/03_preparewindowsds_metadata.json \
	    exports/03_preparewindowsds/$(VARIANT)/ && echo "[OK] metadata"
	@cp executions/02_prepareeventsds/$(PARENT)/02_prepareeventsds_event_catalog.json \
	    exports/03_preparewindowsds/$(VARIANT)/ && echo "[OK] P02 event catalog"
	@cp READMEs/README_dataset.md exports/03_preparewindowsds/$(VARIANT)/README.md && echo "[OK] README"
	@echo "[OK] Exported to exports/03_preparewindowsds/$(VARIANT)/"

############################################
# 6. HELP
############################################
help3:
	@echo "==============================================="
	@echo " P03 — PREPARE WINDOWS (CRISP-DM: Data Preparation)"
	@echo "==============================================="
	@echo ""
	@echo " A window:  | OW: observation | LT: lead time | PW: prediction |   (lengths in units of Tu)"
	@echo "   OFP terms: OW = data window Δt_d, LT = lead time Δt_l (>= warning time Δt_w), PW = prediction period Δt_p"
	@echo ""
	@echo " 1. CREATE A VARIANT (parent: a P02 variant):"
	@echo "   make variant3 VARIANT=v301 PARENT=v201 OW=600 LT=300 PW=200 \\"
	@echo "       WS=synchro NAN=discard [STRIDE=1] [TU=<seconds>]"
	@echo "     OW, LT, PW  lengths in units of Tu (with Tu = 10 s, OW=600 is 100 min)"
	@echo "     STRIDE      a candidate window every STRIDE Tu (default 1)"
	@echo "     WS          synchro (OW or PW has events), asynOW (OW starts with an event),"
	@echo "                 withinPW (PW has events), asynPW (PW starts with an event)"
	@echo "     NAN         preserve or discard the windows with NaN events"
	@echo "     TU          sampling interval in seconds; if not given, inherited from P02"
	@echo ""
	@echo " 2. RUN:"
	@echo "   make script3-run VARIANT=v301"
	@echo "     Report: executions/03_preparewindowsds/v301/03_preparewindowsds_report.html"
	@echo ""
	@echo " 3. CHECK:"
	@echo "   make script3-check-results VARIANT=v301   # files, status and validity checks"
	@echo ""
	@echo " 4. PUBLISH (local DVC + git commit) / EXPORT:"
	@echo "   make publish3 VARIANT=v301"
	@echo "   make export3 VARIANT=v301 PARENT=v201     # copy to exports/ with the event catalog"
	@echo ""
	@echo " REMOVE / CLEAN:"
	@echo "   make remove3 VARIANT=v301                 # only if it has no P04 children"
	@echo "   make clean3-all                           # all P03 variants"
	@echo ""
	@echo "==============================================="

############################################
# P04 — TARGET ENGINEERING
############################################

PHASE4=04_targetengineering
VARIANTS_DIR_04 = executions/$(PHASE4)
SCRIPT4=scripts/04_targetengineering.py

############################################
# 1. CREATE A P04 VARIANT (parent: a P03 variant)
############################################
# Usage:
#   make variant4 VARIANT=vNNN PARENT=v3NN PREDICTION_NAME=<name> \
#        OBJECTIVE="{operator: OR, events: [<event name>, <event name>]}"
# Event names: executions/02_prepareeventsds/<P02 variant>/02_prepareeventsds_event_catalog.json

variant4: check-variant-format
	@test -n "$(PARENT)" || (echo "[ERROR] Give PARENT=vNNN (a P03 variant)"; exit 1)
	@test -n "$(PREDICTION_NAME)" || (echo "[ERROR] Give PREDICTION_NAME=<name of the prediction target>"; exit 1)
	@test -n "$(OBJECTIVE)" || (echo "[ERROR] Give OBJECTIVE=\"{operator: OR, events: [...]}\""; exit 1)
	@$(eval SET_LIST := \
		--set parent_variant=$(PARENT) \
		--set prediction_name=$(PREDICTION_NAME) \
		--set prediction_objective='$(OBJECTIVE)' )
	@$(MAKE) variant-generic PHASE=$(PHASE4) VARIANT=$(VARIANT) EXTRA_SET_FLAGS="$(SET_LIST)"

############################################
# 2. RUN THE PHASE
############################################
script4-run: check-variant-format
	$(MAKE) script-run-generic PHASE=$(PHASE4) SCRIPT=$(SCRIPT4) VARIANT=$(VARIANT)

############################################
# 3. CHECK THE RESULTS
############################################
script4-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE4) VARIANTS_DIR=$(VARIANTS_DIR_04) \
		VARIANT=$(VARIANT) CHECK_FILES="04_targetengineering_dataset.parquet \
		04_targetengineering_metadata.json 04_targetengineering_params.json \
		04_targetengineering_summary.json 04_targetengineering_report.html"

script4-check-dvc:
	$(MAKE) check-dvc-generic PHASE=$(PHASE4)

############################################
# 4. PUBLISH / REMOVE / CLEAN
############################################
publish4: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE4) VARIANTS_DIR=$(VARIANTS_DIR_04) \
		PUBLISH_EXTS="parquet json html" VARIANT=$(VARIANT)

remove4: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE4) VARIANTS_DIR=$(VARIANTS_DIR_04) VARIANT=$(VARIANT)

clean4-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE4) VARIANTS_DIR=$(VARIANTS_DIR_04)

remove4-all:
	$(MAKE) remove-phase-all PHASE=$(PHASE4) VARIANTS_DIR=$(VARIANTS_DIR_04)

############################################
# 5. HELP
############################################
help4:
	@echo "==============================================="
	@echo " P04 — TARGET ENGINEERING (CRISP-DM: Data Preparation, target definition)"
	@echo "==============================================="
	@echo ""
	@echo " 1. CREATE A VARIANT (parent: a P03 variant):"
	@echo "   make variant4 VARIANT=v401 PARENT=v301 \\"
	@echo "       PREDICTION_NAME=Battery_Active_Power_any-to-80_100 \\"
	@echo "       OBJECTIVE=\"{operator: OR, events: [Battery_Active_Power_0_40-to-80_100, ...]}\""
	@echo "     PREDICTION_NAME  name of the prediction target, shown in the reports from P04 to P07"
	@echo "     OBJECTIVE        a window is positive if its PW contains ANY of the events (OR);"
	@echo "                      exact names from the P02 event catalog (or table D6 of the P02 report)"
	@echo ""
	@echo " 2. RUN:"
	@echo "   make script4-run VARIANT=v401"
	@echo "     Report: executions/04_targetengineering/v401/04_targetengineering_report.html"
	@echo ""
	@echo " 3. CHECK:"
	@echo "   make script4-check-results VARIANT=v401   # files, status and validity checks"
	@echo ""
	@echo " 4. PUBLISH (local DVC + git commit):"
	@echo "   make publish4 VARIANT=v401"
	@echo ""
	@echo " REMOVE / CLEAN:"
	@echo "   make remove4 VARIANT=v401                 # only if it has no P05 children"
	@echo "   make clean4-all                           # all P04 variants"
	@echo ""
	@echo "==============================================="


############################################
# P05 — MODELING
############################################

PHASE5=05_modeling
VARIANTS_DIR_05 = executions/$(PHASE5)
SCRIPT5=scripts/05_modeling.py

############################################
# 1. CREATE A P05 VARIANT (parent: a P04 variant)
############################################
# Usage:
#   make variant5 VARIANT=vNNN PARENT=v4NN MODEL_FAMILY=dense_bow|sequence_embedding|cnn1d \
#        [IMBALANCE_STRATEGY=none|auto|rare_events] [IMBALANCE_MAX_MAJ=<n>] [EPOCHS=<n>] [TRIALS=<n>]

variant5: check-variant-format
	@test -n "$(PARENT)" || (echo "[ERROR] Give PARENT=vNNN (a P04 variant)"; exit 1)
	@test -n "$(MODEL_FAMILY)" || (echo "[ERROR] Give MODEL_FAMILY=dense_bow|sequence_embedding|cnn1d"; exit 1)
	@$(eval SET_LIST := --set parent_variant=$(PARENT) --set model_family=$(MODEL_FAMILY) \
		$(if $(strip $(IMBALANCE_STRATEGY)),--set imbalance_strategy=$(IMBALANCE_STRATEGY),) \
		$(if $(strip $(IMBALANCE_MAX_MAJ)),--set imbalance_max_majority=$(IMBALANCE_MAX_MAJ),) \
		$(if $(strip $(EPOCHS)),--set epochs=$(EPOCHS),) \
		$(if $(strip $(TRIALS)),--set max_trials=$(TRIALS),) \
		$(if $(strip $(EPISODE_GAP)),--set episode_gap=$(EPISODE_GAP),) )
	@$(MAKE) variant-generic PHASE=$(PHASE5) VARIANT=$(VARIANT) EXTRA_SET_FLAGS="$(SET_LIST)"

############################################
# 2. RUN THE PHASE (the run is recorded in MLflow by the script)
############################################
script5-run: check-variant-format
	$(MAKE) script-run-generic PHASE=$(PHASE5) SCRIPT=$(SCRIPT5) VARIANT=$(VARIANT)

############################################
# 3. CHECK THE RESULTS
############################################
script5-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE5) VARIANTS_DIR=$(VARIANTS_DIR_05) \
		VARIANT=$(VARIANT) CHECK_FILES="05_modeling_splits.parquet \
		05_modeling_metadata.json 05_modeling_params.json \
		05_modeling_summary.json 05_modeling_report.html"

script5-check-dvc:
	$(MAKE) check-dvc-generic PHASE=$(PHASE5)

############################################
# 4. PUBLISH / REMOVE / CLEAN
############################################
publish5: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE5) VARIANTS_DIR=$(VARIANTS_DIR_05) \
		PUBLISH_EXTS="parquet json html" PUBLISH_DIRS="models" VARIANT=$(VARIANT)

remove5: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE5) VARIANTS_DIR=$(VARIANTS_DIR_05) VARIANT=$(VARIANT)

remove5-all:
	$(MAKE) remove-phase-all PHASE=$(PHASE5) VARIANTS_DIR=$(VARIANTS_DIR_05)

clean5-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE5) VARIANTS_DIR=$(VARIANTS_DIR_05)

############################################
# 5. HELP
############################################
help5:
	@echo "==============================================="
	@echo " P05 — MODELING (CRISP-DM: Modeling + Evaluation)"
	@echo "==============================================="
	@echo ""
	@echo " 1. CREATE A VARIANT (parent: a P04 variant):"
	@echo "   make variant5 VARIANT=v501 PARENT=v401 MODEL_FAMILY=dense_bow \\"
	@echo "       [IMBALANCE_STRATEGY=rare_events IMBALANCE_MAX_MAJ=20000] [EPOCHS=3] [TRIALS=3]"
	@echo "     MODEL_FAMILY        dense_bow (event counts) | sequence_embedding | cnn1d (events in order)"
	@echo "     IMBALANCE_STRATEGY  none | auto (class weights) | rare_events (all positives +"
	@echo "                         at most IMBALANCE_MAX_MAJ negatives); training partition only"
	@echo "     EPOCHS, TRIALS      training epochs; hyperparameter combinations tried"
	@echo "     EPISODE_GAP         incident separation for the evaluation, units of Tu (default 2160 = 6 h):"
	@echo "                         target events closer than this are the same incident (one failure)"
	@echo "     Fixed for the course: seed, split 70/15/15 in 7-day blocks, selection by"
	@echo "     validation PR-AUC, threshold with the best validation F1, search space"
	@echo ""
	@echo " 2. RUN:"
	@echo "   make script5-run VARIANT=v501"
	@echo "     Report: executions/05_modeling/v501/05_modeling_report.html"
	@echo ""
	@echo " 3. CHECK:"
	@echo "   make script5-check-results VARIANT=v501   # files, status and validity checks"
	@echo ""
	@echo " 4. PUBLISH (local DVC + git commit, model included):"
	@echo "   make publish5 VARIANT=v501"
	@echo ""
	@echo " REMOVE / CLEAN:"
	@echo "   make remove5 VARIANT=v501                 # only if no P06 package uses it"
	@echo "   make clean5-all                           # all P05 variants"
	@echo ""
	@echo "==============================================="


############################################
# P06 — PACKAGING
############################################

PHASE6=06_packaging
VARIANTS_DIR_06 = executions/$(PHASE6)
SCRIPT6=scripts/06_packaging.py

############################################
# 1. CREATE A P06 VARIANT (parents: one or more P05 variants)
############################################
# Usage: make variant6 VARIANT=vNNN PARENTS_F05="v501 v502"
# The bands (P02) and temporal regime (P03) are inherited and must be the same for all.

variant6: check-variant-format
	@test -n "$(PARENTS_F05)" || (echo "[ERROR] Give PARENTS_F05=\"v501 v502\" (P05 variants)"; exit 1)
	@$(eval PARENTS_YAML := [$(shell echo $(PARENTS_F05) | sed 's/ /, /g')] )
	@$(MAKE) variant-generic PHASE=$(PHASE6) VARIANT=$(VARIANT) \
		EXTRA_SET_FLAGS="--set parent_variants_f05='$(PARENTS_YAML)'"

############################################
# 2. RUN THE PHASE
############################################
script6-run: check-variant-format
	$(MAKE) script-run-generic PHASE=$(PHASE6) SCRIPT=$(SCRIPT6) VARIANT=$(VARIANT)

############################################
# 3. CHECK THE RESULTS
############################################
script6-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE6) VARIANTS_DIR=$(VARIANTS_DIR_06) \
		VARIANT=$(VARIANT) CHECK_FILES="package/manifest.json \
		06_packaging_metadata.json 06_packaging_params.json \
		06_packaging_summary.json 06_packaging_report.html"

############################################
# 4. PUBLISH / EXPORT / REMOVE / CLEAN
############################################
publish6: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE6) VARIANTS_DIR=$(VARIANTS_DIR_06) \
		PUBLISH_EXTS="json html" PUBLISH_DIRS="package" VARIANT=$(VARIANT)

# A .tar.gz of the package, to deliver it outside the project
export6: check-variant-format
	@test -d $(VARIANTS_DIR_06)/$(VARIANT)/package || (echo "[ERROR] Run make script6-run VARIANT=$(VARIANT) first"; exit 1)
	@mkdir -p exports/$(PHASE6)
	tar -czf exports/$(PHASE6)/$(PHASE6)_$(VARIANT).tar.gz -C $(VARIANTS_DIR_06)/$(VARIANT) package
	@echo "[OK] Exported to exports/$(PHASE6)/$(PHASE6)_$(VARIANT).tar.gz"

remove6: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE6) VARIANTS_DIR=$(VARIANTS_DIR_06) VARIANT=$(VARIANT)

clean6-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE6) VARIANTS_DIR=$(VARIANTS_DIR_06)

############################################
# 5. HELP
############################################
help6:
	@echo "==============================================="
	@echo " P06 — PACKAGING (CRISP-DM: Deployment, preparation)"
	@echo "==============================================="
	@echo ""
	@echo " Seals one or more P05 models into a package for deployment: models,"
	@echo " their test windows to validate them again once deployed (replay), their"
	@echo " offline results and a manifest with sha256 fingerprints. No training, no"
	@echo " evaluation. All the models must share the bands (P02) and the temporal"
	@echo " regime (P03) of their lineage; they may predict different targets."
	@echo ""
	@echo " 1. CREATE A VARIANT (parents: P05 variants):"
	@echo "   make variant6 VARIANT=v601 PARENTS_F05=\"v501 v502 v503\""
	@echo ""
	@echo " 2. RUN:"
	@echo "   make script6-run VARIANT=v601"
	@echo "     Report: executions/06_packaging/v601/06_packaging_report.html"
	@echo "     Package: executions/06_packaging/v601/package/"
	@echo ""
	@echo " 3. CHECK:"
	@echo "   make script6-check-results VARIANT=v601   # files, status and validity checks"
	@echo ""
	@echo " 4. PUBLISH (local DVC + git commit) / EXPORT (.tar.gz in exports/):"
	@echo "   make publish6 VARIANT=v601"
	@echo "   make export6 VARIANT=v601"
	@echo ""
	@echo " REMOVE / CLEAN:"
	@echo "   make remove6 VARIANT=v601"
	@echo "   make clean6-all                           # all P06 variants"
	@echo ""
	@echo "==============================================="


############################################
# P07 — DEPLOY-RUN
############################################

PHASE7=07_deployrun
VARIANTS_DIR_07 = executions/$(PHASE7)
SCRIPT7=scripts/07_deployrun.py
SERVE_PORT ?= 8000

############################################
# 1. CREATE A P07 VARIANT (parent: a P06 variant)
############################################
# Usage:
#   make variant7 VARIANT=vNNN PARENT=v6NN [PERIOD=test_incidents|test|all|range FROM=… TO=…] \
#        [CHUNK=1] [TU_REAL=0.01] [TRANSPORT=http|memory]

variant7: check-variant-format
	@test -n "$(PARENT)" || (echo "[ERROR] Give PARENT=vNNN (a P06 variant)"; exit 1)
	@$(eval SET_LIST := --set parent_variant=$(PARENT) \
		$(if $(strip $(PERIOD)),--set period=$(PERIOD),) \
		$(if $(strip $(FROM)),--set period_from='$(FROM)',) \
		$(if $(strip $(TO)),--set period_to='$(TO)',) \
		$(if $(strip $(CHUNK)),--set chunk=$(CHUNK),) \
		$(if $(strip $(TU_REAL)),--set tu_real=$(TU_REAL),) \
		$(if $(strip $(TRANSPORT)),--set transport=$(TRANSPORT),) )
	@$(MAKE) variant-generic PHASE=$(PHASE7) VARIANT=$(VARIANT) EXTRA_SET_FLAGS="$(SET_LIST)"

############################################
# 2. RUN THE PHASE (starts the service, replays, stops it, writes the report)
############################################
script7-run: check-variant-format
	$(MAKE) script-run-generic PHASE=$(PHASE7) SCRIPT=$(SCRIPT7) VARIANT=$(VARIANT)

# Evaluate a replay made from outside (e.g. scripts/stream_with_curl.sh): LOG=<file of responses>
evaluate7: check-variant-format
	@test -n "$(LOG)" || (echo "[ERROR] Give LOG=<replay log written by the curl client>"; exit 1)
	P07_EXTERNAL_LOG=$(LOG) $(MAKE) script-run-generic PHASE=$(PHASE7) SCRIPT=$(SCRIPT7) VARIANT=$(VARIANT)

############################################
# 3. THE SERVICE ALONE (demo): port $(SERVE_PORT), reachable from the computer
############################################
# Open the container with published ports:  docker compose run --rm --service-ports mlops
serve7: check-variant-format
	@P06=$$($(PYTHON) -c "import yaml; print(yaml.safe_load(open('$(VARIANTS_DIR_07)/$(VARIANT)/params.yaml'))['parent_variant'])"); \
	echo "==> Serving executions/06_packaging/$$P06/package on port $(SERVE_PORT)"; \
	echo "    From the computer:  curl http://localhost:$(SERVE_PORT)/models"; \
	echo "    Stream rows:        scripts/stream_with_curl.sh <rows.csv> http://localhost:$(SERVE_PORT) 0.01 replay_log.jsonl"; \
	$(PYTHON) -m mlops4ofp.serving.app --package executions/06_packaging/$$P06/package --host 0.0.0.0 --port $(SERVE_PORT)

############################################
# 4. CHECK / PUBLISH / REMOVE / CLEAN
############################################
script7-check-results: check-variant-format
	$(MAKE) check-results-generic PHASE=$(PHASE7) VARIANTS_DIR=$(VARIANTS_DIR_07) \
		VARIANT=$(VARIANT) CHECK_FILES="07_deployrun_predictions.parquet \
		07_deployrun_metadata.json 07_deployrun_params.json \
		07_deployrun_summary.json 07_deployrun_report.html"

publish7: check-variant-format
	$(MAKE) publish-generic PHASE=$(PHASE7) VARIANTS_DIR=$(VARIANTS_DIR_07) \
		PUBLISH_EXTS="parquet json html gz" VARIANT=$(VARIANT)

remove7: check-variant-format
	$(MAKE) remove-generic PHASE=$(PHASE7) VARIANTS_DIR=$(VARIANTS_DIR_07) VARIANT=$(VARIANT)

clean7-all:
	$(MAKE) clean-phase-generic PHASE=$(PHASE7) VARIANTS_DIR=$(VARIANTS_DIR_07)

############################################
# 5. HELP
############################################
help7:
	@echo "==============================================="
	@echo " P07 — DEPLOY-RUN (CRISP-DM: Deployment, serving and validation)"
	@echo "==============================================="
	@echo ""
	@echo " Serves the P06 package with a Flask service that receives raw measurements"
	@echo " (one row per Tu, as the sensors send them), builds the windows, runs the models"
	@echo " and answers with named predictions; the replay is compared with P05."
	@echo ""
	@echo " 1. CREATE A VARIANT (parent: a P06 variant):"
	@echo "   make variant7 VARIANT=v701 PARENT=v601 [PERIOD=test_incidents|test|all|range FROM=… TO=…] \\"
	@echo "       [CHUNK=1] [TU_REAL=0.01] [TRANSPORT=http|memory]"
	@echo "     PERIOD     test_incidents (test blocks of P05 with incidents), test, all (whole dataset),"
	@echo "                or range FROM-TO (FROM=2022-11-15 TO=\"2022-11-15 06:00:00\")"
	@echo "     CHUNK      rows per request (1 = real sensor stream)"
	@echo "     TU_REAL    real seconds per Tu (0.01: one week of data in about 10 min; 0: no pause)"
	@echo "     TRANSPORT  http (network, as a real client) or memory (direct call, same predictions)"
	@echo ""
	@echo " 2. RUN (automatic: start the service, replay, stop it, report):"
	@echo "   make script7-run VARIANT=v701"
	@echo "     Report: executions/07_deployrun/v701/07_deployrun_report.html"
	@echo ""
	@echo " 3. DEMO WITH CURL (container opened with: docker compose run --rm --service-ports mlops):"
	@echo "   make serve7 VARIANT=v701                  # service on http://localhost:$(SERVE_PORT)"
	@echo "   (on the computer) scripts/stream_with_curl.sh rows.csv http://localhost:$(SERVE_PORT) 0.01 log.jsonl"
	@echo "   make evaluate7 VARIANT=v701 LOG=log.jsonl # metrics of the curl replay"
	@echo ""
	@echo " 4. CHECK / PUBLISH:"
	@echo "   make script7-check-results VARIANT=v701"
	@echo "   make publish7 VARIANT=v701"
	@echo ""
	@echo "==============================================="


# ==========================================
# AYUDA GLOBAL
# ==========================================

############################################
# Unified UI (MLflow + DVC)
############################################

############################################
# Unified UI (portable)
############################################

# MLflow UI on port 5000 of the container, reachable from the computer at http://localhost:5050
# (compose.yaml maps 5050 -> 5000: port 5000 of macOS is taken by AirPlay Receiver)
# (open the container with published ports: docker compose run --rm --service-ports mlops)
ui:
	@test -f .mlops4ofp/setup.yaml || (echo "[ERROR] Run make setup first"; exit 1)
	@echo "==> MLflow UI at http://localhost:5050  (stop it with Ctrl-C)"
	@echo "    If the page does not open, leave the container and open it with:"
	@echo "    docker compose run --rm --service-ports mlops"
	@. .mlops4ofp/env.sh && $(PYTHON) -m mlflow ui --host 0.0.0.0 --port 5000







clean-all-all:
	@echo "==> Cleaning every phase"
	$(MAKE) clean7-all
	$(MAKE) clean6-all
	$(MAKE) clean5-all
	$(MAKE) clean4-all
	$(MAKE) clean3-all
	$(MAKE) clean2-all
	$(MAKE) clean1-all
	@echo "[OK] Every phase cleaned (parameters and variants only)"

help:
	@echo "==============================================="
	@echo " MLOps4OFP — workflow phases"
	@echo "==============================================="
	@echo ""
	@echo " Each phase: make variantN -> make scriptN-run -> make scriptN-check-results -> make publishN"
	@echo "   (details and parameters: make helpN)"
	@echo ""
	@echo " P01  Explore              make help1"
	@echo " P02  Prepare events       make help2"
	@echo " P03  Prepare windows      make help3"
	@echo " P04  Target engineering   make help4"
	@echo " P05  Modeling             make help5"
	@echo " P06  Packaging            make help6"
	@echo " P07  Deploy-run           make help7"
	@echo ""
	@echo " SETUP AND MAINTENANCE:"
	@echo "   make help-setup          # project setup (once), check-setup, data"
	@echo "   make ui                  # MLflow UI at http://localhost:5050 (container opened with --service-ports)"
	@echo "   make test                # automated tests of the platform"
	@echo "   make clean-all-all       # clean all phases"
	@echo ""
	@echo "==============================================="

.PHONY: \
	setup setup-native check-setup clean-setup help-setup data test lock \
	script-run-generic publish-generic remove-generic check-dvc-generic check-results-generic clean-phase-generic export-generic \
	script1-run script1-check-results script1-check-dvc script2-run script2-check-results script2-check-dvc script3-run script3-check-results script3-check-dvc \
	script4-run \
	variant1 variant2 variant3 variant4 variant-generic check-variant-format \
	publish1 publish2 publish3 publish4\
	remove1 remove2 remove3 remove4 \
	export3 \
	clean1-all clean2-all clean3-all clean4-all clean-all-all \
	tag1-stage-ready tag1-script-ready tag1-stable tag2-stage-ready tag2-script-ready tag2-stable \
	help1 help2 help3 help4 help \
	switch-remote-local switch-remote-public switch-remote-private check-remotes
