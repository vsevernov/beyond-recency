# Yambda release, optional objective and compute device. See "make help".
SIZE ?= 50m
DATASET ?= yambda-$(SIZE)
OBJECTIVE ?=
DEVICE ?=
MODEL ?= $(RUN_ID)

.NOTPARALLEL:
.PHONY: help data train inference run interest-study interest-report
help:
	@echo "make data       Download and prepare Yambda or Taobao (Kaggle)"
	@echo "make train      Train and evaluate on the prepared split"
	@echo "make inference  Export track and user vectors from trained models"
	@echo "make run        Run all three stages"
	@echo "make interest-study  Compare single vs multi-vector models on the selected dataset"
	@echo "make interest-report  Recompute the study metrics from saved rankings"
	@echo "Options: DATASET=taobao  SIZE=500m  OBJECTIVE=daa  DEVICE=cuda  MODEL=<model directory>"

stage = $@
run: stage = all
interest-study: stage = study
interest-report: stage = study-report
data train inference run interest-study interest-report:
	@./bin/beyond-recency run "$(DATASET)" --stage "$(stage)" $(if $(OBJECTIVE),--objective "$(OBJECTIVE)") $(if $(DEVICE),--device "$(DEVICE)") $(if $(MODEL),--run-id "$(MODEL)")
