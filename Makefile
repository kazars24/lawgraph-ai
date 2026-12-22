COMPOSE = docker compose -f infra/compose.yaml
STACK = $(COMPOSE) -f infra/vllm.yaml
.PHONY: validate prepare build up lite demo test judge down check bench

validate:
	python3 scripts/keys.py
	python3 scripts/preflight.py

prepare: validate
	cd scripts && python3 -c 'from models import require_server; require_server()'
	$(STACK) pull llm
	python3 scripts/preflight.py --gpu
	python3 scripts/models.py --download

build:
	docker build -t lawgraph:text -f infra/Dockerfile .

up: validate
	python3 scripts/preflight.py --gpu
	python3 scripts/models.py
	$(STACK) up --no-build --pull never --wait --wait-timeout 840

lite:
	python3 scripts/keys.py
	$(COMPOSE) up --no-build --pull never --wait --wait-timeout 120

demo:
	python3 scripts/demo.py

check:
	python3 scripts/check_http.py

test:
	cd backend && uv run --locked pytest -q

judge:
	$(COMPOSE) exec -T api python - < scripts/judge.py

bench:
	python3 scripts/load.py --mode llm-select --workers 1 --count 120 > docs/results/gpu-1.json
	python3 scripts/load.py --mode llm-select --workers 4 --count 240 > docs/results/gpu-4.json
	cat docs/results/gpu-1.json docs/results/gpu-4.json

down:
	$(STACK) down
