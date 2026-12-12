PYTHON ?= python

.PHONY: install data run eval test clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) data/generate_data.py

run:
	$(PYTHON) -m app.run --input data/sample_cases.jsonl --output out/

eval:
	$(PYTHON) -m eval.run_eval

test:
	$(PYTHON) -m pytest -q tests

clean:
	rm -rf out out_eval
