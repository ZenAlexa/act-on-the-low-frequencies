.DEFAULT_GOAL := reproduce

PYTHON ?= uv run --frozen python
OUT ?= reproduced
CODE := experiments
RESULTS := results
RECORDED := $(RESULTS)/decision-adaptive-successive-refinement
shards = $(foreach dir,$(2),$(addprefix $(1) ,$(sort $(wildcard $(RECORDED)/$(dir)/*.json))))

OFFICIAL_SHARDS := $(sort $(wildcard $(RECORDED)/official-scale-openvla-oft-shards-20260922/*.json))
FREQUENCY_SHARDS := $(sort $(wildcard $(RECORDED)/official-scale-openvla-oft-frequency-shards-20260924/*.json))
LADDER_MATRICES := $(addprefix $(RECORDED)/independent-continuation-v1-,10.json goal.json object.json spatial.json)
REPLICATE_MATRICES := $(RECORDED)/independent-continuation-replicate-shards*/*.json
HARD_ROOT_PANEL := $(sort $(wildcard $(RECORDED)/independent-continuation-hard-root-shards-20260923/*.json))
LARA_ROOTS := $(sort $(wildcard $(RESULTS)/spectral-depth-s4-v1/lara-root[0-9][0-9].json))
PAIRED_PANEL := $(RESULTS)/fresh-method-comparison-v1.json
EXTENSION_DIRS := openvla-oft-every-chunk-extensions-shards openvla-oft-equal-bit-codes-shards \
	openvla-oft-second-seed-shards openvla-oft-goal-third-seed-shards \
	openvla-oft-libero10-coded-equal-bits-shards openvla-oft-libero10-three-bit-binning-shards
RATE_DIRS := openvla-oft-rate-success-curves-shards openvla-oft-every-chunk-extensions-shards \
	openvla-oft-equal-bit-codes-shards openvla-oft-second-seed-shards \
	openvla-oft-libero10-three-bit-binning-shards openvla-oft-libero10-coded-equal-bits-shards

.PHONY: reproduce every-chunk precision-prefix certificates spectral-depth libero10-panel \
	extensions pi05 replay-heldout certificate-banks fast-prices compare clean spectral-figure

reproduce: every-chunk precision-prefix certificates spectral-depth libero10-panel extensions pi05
	@$(MAKE) --no-print-directory compare

$(OUT):
	mkdir -p $(OUT)

every-chunk: | $(OUT)
	$(PYTHON) $(CODE)/analyze_openvla_oft_official_scale.py \
	  $(addprefix --shard ,$(OFFICIAL_SHARDS)) --output $(OUT)/official-scale-openvla-oft-v1.json \
	  $(addprefix --frequency-shard ,$(FREQUENCY_SHARDS)) \
	  --frequency-output $(OUT)/openvla-oft-frequency-truncation-v1.json

precision-prefix: | $(OUT)
	$(PYTHON) $(CODE)/analyze_openvla_oft_official_scale.py \
	  --precision-protocol $(CODE)/protocols/openvla-oft-precision-prefix-protocol-20261002.json \
	  $(addprefix --precision-shard ,$(sort $(wildcard $(RECORDED)/openvla-oft-precision-prefix-shards-20261002/*.json))) \
	  --output $(OUT)/openvla-oft-precision-prefix-v1.json

certificates: | $(OUT)
	$(PYTHON) $(CODE)/analyze_depth_certificate.py --panel $(PAIRED_PANEL) --depth-calibration pooled \
	  --prefix-bits 560 --full-bits 1328 --output $(OUT)/depth-certificate-v1.json
	$(PYTHON) $(CODE)/analyze_variance_adaptive_paired_certificates.py --panel $(PAIRED_PANEL) \
	  --output $(OUT)/variance-adaptive-paired-certificates-v1.json
	$(PYTHON) $(CODE)/analyze_relation_discordance.py \
	  --panel main $(LADDER_MATRICES) '$(REPLICATE_MATRICES)' --panel hard $(HARD_ROOT_PANEL) \
	  --output $(OUT)/relation-discordance-v1.json

spectral-depth: | $(OUT)
	$(PYTHON) $(CODE)/analyze_spectral_depth.py $(addprefix --new-result ,$(LARA_ROOTS)) \
	  --output $(OUT)/lara-analysis.json > /dev/null

libero10-panel: | $(OUT)
	$(PYTHON) $(CODE)/libero10_panel_counts.py --shards $(RECORDED)/libero10-depth-panel-e3-shards \
	  --output $(OUT)/libero10-panel-counts.json

# OpenVLA-OFT on LIBERO-Object, further seeds, codes of matched size, time truncation on LIBERO-10 and the
# rate-success curves
extensions: | $(OUT)
	$(PYTHON) $(CODE)/analyze_openvla_oft_official_scale.py $(call shards,--extension-shard,$(EXTENSION_DIRS)) \
	  --reported-goal-result $(RECORDED)/openvla-oft-frequency-truncation-v1.json \
	  --output $(OUT)/openvla-oft-every-chunk-extensions-v1.json
	$(PYTHON) $(CODE)/analyze_openvla_oft_official_scale.py \
	  $(call shards,--second-seed-shard,openvla-oft-second-seed-shards) \
	  $(call shards,--second-seed-reference-shard,official-scale-openvla-oft-frequency-shards-20260924 openvla-oft-libero10-every-chunk-shards-20260924) \
	  --output $(OUT)/openvla-oft-second-seed-v1.json
	$(PYTHON) $(CODE)/analyze_openvla_oft_official_scale.py \
	  $(call shards,--libero10-reference-shard,openvla-oft-libero10-every-chunk-shards-20260924) \
	  $(call shards,--libero10-time-shard,openvla-oft-libero10-time-truncation-shards-20261025) \
	  --output $(OUT)/openvla-oft-libero10-time-truncation-v1.json
	$(PYTHON) $(CODE)/analyze_rate_success_curves.py $(addprefix --shard-dir $(RECORDED)/,$(RATE_DIRS)) \
	  --output $(OUT)/openvla-oft-rate-success-curves-v1.json > /dev/null

# pi0.5 on the four LIBERO suites at seeds 7 and 8
pi05: | $(OUT)
	$(PYTHON) $(CODE)/analyze_pi05_every_chunk.py --shard-dir $(RECORDED)/pi05-every-chunk-shards \
	  --output $(OUT)/pi05-every-chunk-v1.json
	$(PYTHON) $(CODE)/analyze_pi05_every_chunk.py --shard-dir $(RECORDED)/pi05-every-chunk-seed8-shards --seed 8 \
	  --pooled-with $(RECORDED)/pi05-every-chunk-shards --output $(OUT)/pi05-every-chunk-seed8-v1.json

BANK_FLAGS := --depth-calibration pooled --prefix-bits 720 --full-bits 1328 --tolerance 0.1 0.15 0.2
HELDOUT_RULES := first_candidate uniform pairgap_witness pairgap_paired_gap pairgap_unpaired_gap \
	paired_elimination unpaired_elimination lucb ugape successive_elimination sequential_halving grad varde

replay-heldout: | $(OUT)
	$(PYTHON) $(CODE)/replay_held_out_selection.py \
	  $(addprefix --outcomes ,$(LADDER_MATRICES) $(wildcard $(REPLICATE_MATRICES))) \
	  $(addprefix --rule ,$(HELDOUT_RULES)) --budget 32 --budget 64 --budget 96 --splits 20 --seed 7 \
	  --output $(OUT)/held-out-selection-replay-v1.json
	@$(PYTHON) $(CODE)/compare_records.py \
	  $(OUT)/held-out-selection-replay-v1.json:$(RECORDED)/held-out-selection-replay-v1.json

# Recorded file each analysis reproduces, as produced-name:recorded-path
REPRODUCE_PAIRS := \
	  openvla-oft-precision-prefix-v1.json:$(RECORDED)/openvla-oft-precision-prefix-v1.json \
	  official-scale-openvla-oft-v1.json:$(RECORDED)/official-scale-openvla-oft-v1.json \
	  openvla-oft-frequency-truncation-v1.json:$(RECORDED)/openvla-oft-frequency-truncation-v1.json \
	  depth-certificate-v1.json:$(RECORDED)/depth-certificate-v1.json \
	  variance-adaptive-paired-certificates-v1.json:$(RECORDED)/variance-adaptive-paired-certificates-v1.json \
	  relation-discordance-v1.json:$(RECORDED)/relation-discordance-v1.json \
	  lara-analysis.json:$(RESULTS)/spectral-depth-s4-v1/lara-analysis.json \
	  libero10-panel-counts.json:$(RECORDED)/libero10-panel-counts.json \
	  openvla-oft-every-chunk-extensions-v1.json:$(RECORDED)/openvla-oft-every-chunk-extensions-v1.json \
	  openvla-oft-second-seed-v1.json:$(RECORDED)/openvla-oft-second-seed-v1.json \
	  openvla-oft-libero10-time-truncation-v1.json:$(RECORDED)/openvla-oft-libero10-time-truncation-v1.json \
	  openvla-oft-rate-success-curves-v1.json:$(RECORDED)/openvla-oft-rate-success-curves-v1.json \
	  pi05-every-chunk-v1.json:$(RECORDED)/pi05-every-chunk-v1.json \
	  pi05-every-chunk-seed8-v1.json:$(RECORDED)/pi05-every-chunk-seed8-v1.json
BANK_PAIRS := \
	  depth-certificate-flexpi-libero10-k1-v1.json:$(RECORDED)/depth-certificate-flexpi-libero10-k1-v1.json \
	  depth-certificate-openvla-oft-relational-full-v1.json:$(RECORDED)/depth-certificate-openvla-oft-relational-full-v1.json \
	  depth-certificate-openvla-oft-relational-full-k1-v1.json:$(RECORDED)/depth-certificate-openvla-oft-relational-full-k1-v1.json
PAIRS = $(REPRODUCE_PAIRS)

compare:
	@$(PYTHON) $(CODE)/compare_records.py $(addprefix $(OUT)/,$(PAIRS))

# Certificate banks of Table 13 that the released panels regenerate: the one-candidate Flex-pi LIBERO-10 bank and
# both Gaussian OpenVLA-OFT Goal banks
certificate-banks: | $(OUT)
	$(PYTHON) $(CODE)/analyze_depth_certificate.py --depth-panel $(RECORDED)/libero10-depth-panel-e3-shards \
	  --candidates 1 $(BANK_FLAGS) --output $(OUT)/depth-certificate-flexpi-libero10-k1-v1.json
	$(PYTHON) $(CODE)/analyze_depth_certificate.py --depth-panel $(RECORDED)/openvla-oft-relational-panel-full-shards \
	  $(BANK_FLAGS) --output $(OUT)/depth-certificate-openvla-oft-relational-full-v1.json
	$(PYTHON) $(CODE)/analyze_depth_certificate.py --depth-panel $(RECORDED)/openvla-oft-relational-panel-full-shards \
	  --candidates 1 $(BANK_FLAGS) --output $(OUT)/depth-certificate-openvla-oft-relational-full-k1-v1.json
	@$(MAKE) --no-print-directory compare PAIRS='$(BANK_PAIRS)'

# FAST+ prices of the LaRA-VLA and Flex-pi chunks (Figures 8 and 9, Table 10) with the public FAST+ processor
fast-prices: | $(OUT)
	uv run --frozen --with transformers==5.17.0 --with scipy python $(CODE)/analyze_fast_row_prices.py \
	  --analysis-commit $$(git rev-parse HEAD) --output $(OUT)/fast-row-prices-v1.json > /dev/null

clean:
	rm -rf $(OUT)

spectral-figure:
	uv run --frozen --extra figures python figures/spectral_tasks.py
