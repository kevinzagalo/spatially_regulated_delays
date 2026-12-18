PYTHON ?= python3
PDFLATEX ?= pdflatex
JOBS ?= 1

source_1 = sic_bis
source_2 = tau
source_3 = cellular_delay
source_4 = fast_delay
source_5 = cf_delay
source_6 = mrc_bisector
figures = 1 2 3 4 5 6

# Keep earlier plots available without replacing the current numbered PDFs.
source_legacy_5 = cellular_delay_50dB
source_legacy_6 = srinr_cdf
source_7 = cf_delay_static
source_8 = mrc_bisector

.PHONY: all data check reproduce legacy data-legacy check-legacy \
        data-3 check-3 reproduce-3 data-4 check-4 reproduce-4 \
        data-5 check-5 reproduce-5

all: $(foreach n,$(figures),build/Figure_$(n).pdf)

build/Figure_%.pdf: figure.tex Makefile $(wildcard figures/*.tex figures/*.csv)
	@mkdir -p build
	$(PDFLATEX) -no-shell-escape -halt-on-error -interaction=nonstopmode \
	  -output-directory=build -jobname=Figure_$* \
	  '\def\FigureFile{$(source_$*)}\input{figure.tex}'

data-3:
	$(PYTHON) scripts/simulate_cellular_delay.py

check-3:
	$(PYTHON) scripts/check_cellular_delay.py

reproduce-3: data-3
	$(MAKE) check-3
	$(MAKE) build/Figure_3.pdf

data-4:
	$(PYTHON) scripts/simulate_fast_fading.py --jobs $(JOBS)

check-4:
	$(PYTHON) scripts/check_fast_fading.py
	$(PYTHON) scripts/fast_fading_bounds.py

reproduce-4: data-4
	$(MAKE) check-4
	$(MAKE) build/Figure_4.pdf

data-5:
	$(PYTHON) scripts/simulate_cf_delay.py
	$(PYTHON) scripts/simulate_cf_fast.py --jobs $(JOBS)

check-5:
	$(PYTHON) scripts/check_cf_delay.py
	$(PYTHON) scripts/check_cf_fast.py
	$(PYTHON) scripts/check_cf_fast_bound.py
	$(PYTHON) scripts/check_cf_schedule.py
	$(PYTHON) scripts/check_mrc_bound.py

reproduce-5: data-5
	$(MAKE) check-5
	$(MAKE) build/Figure_5.pdf

data: data-3 data-4 data-5
	$(PYTHON) scripts/generate_bounds.py

check: check-3 check-4 check-5

reproduce: data
	$(MAKE) check
	$(MAKE) all

legacy: build/Figure_legacy_5.pdf build/Figure_legacy_6.pdf build/Figure_7.pdf build/Figure_8.pdf

data-legacy:
	$(PYTHON) scripts/simulate_srinr_cdf.py --tex-plots

check-legacy:
	$(PYTHON) scripts/srinr_cdf_bounds.py
