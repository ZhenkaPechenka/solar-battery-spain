# One-command workflow:  make all   (Windows without make: python -m solarnpv.pipeline all)
PY ?= python
export PYTHONPATH := src

.PHONY: help setup data forecast explain case heatmap figures all test app notebook clean

help:      ## list targets
	@grep -E '^[a-z]+:.*##' Makefile | sed 's/:.*##/ -/'

setup:     ## install dependencies and the package
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:      ## download + cache REE, MIBGAS, Open-Meteo, GISCO (no API keys needed)
	$(PY) -m solarnpv.pipeline geo data

forecast:  ## price model: time-series CV, baselines, 2027-2031 projections
	$(PY) -m solarnpv.pipeline forecast

explain:   ## Shapley & Banzhaf of price drivers from one shared coalition cache
	$(PY) -m solarnpv.pipeline explain

case:      ## case study: battery options, NPV attribution game, Monte Carlo, tornado, verdict
	$(PY) -m solarnpv.pipeline case

heatmap:   ## NPV/IRR for every province (Spain map)
	$(PY) -m solarnpv.pipeline heatmap

figures:   ## README figures
	$(PY) -m solarnpv.pipeline figures

all:       ## full pipeline
	$(PY) -m solarnpv.pipeline all

test:      ## unit + consistency tests
	$(PY) -m pytest -q

notebook:  ## execute the analysis notebook in place
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb

app:       ## Streamlit dashboard
	streamlit run app/streamlit_app.py

clean:     ## remove derived outputs (keeps the raw API cache)
	rm -rf data/interim/* data/processed/* reports/figures/*
