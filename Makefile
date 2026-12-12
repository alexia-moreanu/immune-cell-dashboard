PYTHON := $(shell command -v python 2>/dev/null || command -v python3)

.PHONY: setup pipeline dashboard test clean

setup:
	$(PYTHON) -m pip install -r requirements.txt

pipeline:
	$(PYTHON) run_pipeline.py

dashboard:
	$(PYTHON) -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf clinical_trial.db clinical_trial.db-* outputs/
