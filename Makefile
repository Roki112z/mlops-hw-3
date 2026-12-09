CONFIG ?= baseline
CONCURRENCY ?= 4
COMPOSE = CONFIG=$(CONFIG) docker compose
RUN = $(COMPOSE) exec -T app
PYTHON ?= python3
.PHONY: up seed health test eval load down clean check demo

up:
	$(PYTHON) tools/bootstrap.py
	$(PYTHON) -m tools.model
	$(COMPOSE) build app
	$(COMPOSE) up -d --wait db
	$(COMPOSE) run --rm --no-deps app python -m nimbus.cli init
	$(COMPOSE) up -d
	$(MAKE) seed

seed:
	$(RUN) python -m nimbus.cli seed

health:
	$(RUN) python -m nimbus.cli health

test:
	$(RUN) python tools/validate_data.py
	$(RUN) python -m pytest -q tests

eval:
	$(RUN) python -m tools.evaluate --config $(CONFIG)

load:
	$(RUN) python -m tools.load --config $(CONFIG) --level $(CONCURRENCY)

demo:
	$(RUN) python -m tools.demo

check: test
	$(RUN) python -m tools.gate --config $(CONFIG)

down:
	$(COMPOSE) down

clean:
	$(COMPOSE) down --volumes --remove-orphans
