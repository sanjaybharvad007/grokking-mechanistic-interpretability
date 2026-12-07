.PHONY: help install test lint train analyze report all explorer explorer-test clean

help:
	@echo "make install        install Python dependencies"
	@echo "make test           run the Python test suite (trains a small model; about one minute)"
	@echo "make lint           pyflakes over the package and tests"
	@echo "make train          train all 16 runs (cached; about 40 minutes on 2 cores)"
	@echo "make analyze        run the ten experiments over the trained runs"
	@echo "make report         regenerate figures, tables and explorer data"
	@echo "make all            train + analyze + report"
	@echo "make explorer       build the interactive explorer and serve it on :8000"
	@echo "make explorer-test  type-check and test the explorer"

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	python -m pyflakes grokking tests

train:
	python -m grokking train

analyze:
	python -m grokking analyze

report:
	python -m grokking report

all:
	python -m grokking all

explorer:
	cd explorer && npm install && npm run data && npm run build && python -m http.server 8000

explorer-test:
	cd explorer && npm install && npm test

clean:
	rm -rf runs explorer/dist explorer/node_modules .pytest_cache
