.DEFAULT_GOAL := all

.PHONY: .uv
.uv: ## Check that uv is installed
	@uv --version || echo 'Please install uv: https://docs.astral.sh/uv/getting-started/installation/'

# `install`, `install-all-python` and `sync` reinstall `griffelib`: `griffe` 1.x installs over `griffelib`'s `griffe/`
# files, so syncing `griffe` 1.x away deletes them, and uv does not notice they are missing.
.PHONY: install
install: .uv ## Install the package, dependencies, and pre-commit for local development
	uv sync --frozen --all-extras --all-packages --group lint --reinstall-package griffelib
	@if command -v pre-commit >/dev/null 2>&1; then \
		pre-commit install --install-hooks; \
	else \
		uv tool install pre-commit && "$$(uv tool dir --bin)/pre-commit" install --install-hooks; \
	fi

.PHONY: install-all-python
install-all-python: ## Install and synchronize an interpreter for every python version
	UV_PROJECT_ENVIRONMENT=.venv311 uv sync --python 3.11 --frozen --all-extras --all-packages --group lint --reinstall-package griffelib
	UV_PROJECT_ENVIRONMENT=.venv312 uv sync --python 3.12 --frozen --all-extras --all-packages --group lint --reinstall-package griffelib
	UV_PROJECT_ENVIRONMENT=.venv313 uv sync --python 3.13 --frozen --all-extras --all-packages --group lint --reinstall-package griffelib
	UV_PROJECT_ENVIRONMENT=.venv314 uv sync --python 3.14 --frozen --all-extras --all-packages --group lint --reinstall-package griffelib
	UV_PROJECT_ENVIRONMENT=.venv315 uv sync --python 3.15 --frozen --all-extras --all-packages --group lint --reinstall-package griffelib

.PHONY: sync
sync: .uv ## Update local packages and uv.lock
	uv sync --all-extras --all-packages --group lint --reinstall-package griffelib

.PHONY: format
format: ## Format the code
	uv run ruff format
	uv run ruff check --fix --fix-only

.PHONY: lint
lint: ## Lint the code
	uv run ruff format --check
	uv run ruff check

# Worker processes for pyright's check phase, all producing identical output. Unset is pyright's own
# single-process check, and so is 1; 'auto' is up to one worker per logical core and a positive
# integer caps them. Anything else pyright cannot read as a positive integer, 0 and 'off' included,
# means 'auto' -- pyright's parseThreadsArgValue: https://github.com/microsoft/pyright/blob/1.1.411/packages/pyright-internal/src/pyright.ts#L1366-L1377
# See docs/contributing.md for when the workers pay for themselves.
PYRIGHT_THREADS ?=

# Runs that check the root project one after the other, each over a consecutive slice of pyright's file
# list, so that no single process holds the whole project's types. Unset is one run. CI's merge groups
# and `main` pushes use 2; see `check_in_parts` in scripts/typecheck_changed.py and docs/contributing.md.
PYRIGHT_PARTS ?=

# The command that runs pyright. CI's `pull_request` runs set it to pyright-rs, a port of pyright's
# command-line check; see the `Type-check with pyright-rs` step in .github/workflows/ci.yml.
PYRIGHT ?= uv run pyright

.PHONY: typecheck-pyright
typecheck-pyright:
	@# To typecheck for a specific version of python, run 'make install-all-python' then set environment variable PYRIGHT_PYTHON=3.11 or similar
	@# PYRIGHT_PYTHON_IGNORE_WARNINGS avoids the overhead of making a request to github on every invocation
	PYRIGHT_PYTHON_IGNORE_WARNINGS=1 $(if $(PYRIGHT_PARTS),uv run python scripts/typecheck_changed.py --parts $(PYRIGHT_PARTS)) $(PYRIGHT) $(if $(PYRIGHT_THREADS),--threads $(PYRIGHT_THREADS)) $(if $(PYRIGHT_PYTHON),--pythonversion $(PYRIGHT_PYTHON))
	@# Pyright skips everything under a dot directory, so `.github/scripts` is a project of its own
	PYRIGHT_PYTHON_IGNORE_WARNINGS=1 $(PYRIGHT) -p .github/scripts $(if $(PYRIGHT_THREADS),--threads $(PYRIGHT_THREADS)) $(if $(PYRIGHT_PYTHON),--pythonversion $(PYRIGHT_PYTHON))

.PHONY: typecheck-changed
typecheck-changed: ## Run static type checking on the files reached by changes since it last passed
	@# CI's Pyright entry point. Locally, whenever the narrowed set is not provably the same answer, it
	@# runs pyright over every tracked file it reports on, minus the unchanged `tests/` files. Only `CI`, an
	@# interpreter older than 3.11 and a pyright configuration it cannot reproduce hand the whole project to
	@# `typecheck-pyright`; see scripts/typecheck_changed.py
	uv run python scripts/typecheck_changed.py

.PHONY: typecheck-mypy
typecheck-mypy:
	uv run mypy

.PHONY: typecheck
typecheck: typecheck-pyright ## Run static type checking

.PHONY: typecheck-both  ## Run static type checking with both Pyright and Mypy
typecheck-both: typecheck-pyright typecheck-mypy

.PHONY: test
test: ## Run tests without coverage (fast, for local dev)
	@# To test using a specific version of python, run 'make install-all-python' then set environment variable PYTEST_PYTHON=3.11 or similar
	COLUMNS=150 $(if $(PYTEST_PYTHON),UV_PROJECT_ENVIRONMENT=.venv$(subst .,,$(PYTEST_PYTHON))) uv run $(if $(PYTEST_PYTHON),--python $(PYTEST_PYTHON)) pytest -n auto --dist=loadgroup --durations=20

.PHONY: test-all-python
test-all-python: ## Run tests on Python 3.11 to 3.15
	COLUMNS=150 UV_PROJECT_ENVIRONMENT=.venv311 uv run --python 3.11 --all-extras --all-packages coverage run -p -m pytest
	COLUMNS=150 UV_PROJECT_ENVIRONMENT=.venv312 uv run --python 3.12 --all-extras --all-packages coverage run -p -m pytest
	COLUMNS=150 UV_PROJECT_ENVIRONMENT=.venv313 uv run --python 3.13 --all-extras --all-packages coverage run -p -m pytest
	COLUMNS=150 UV_PROJECT_ENVIRONMENT=.venv314 uv run --python 3.14 --all-extras --all-packages coverage run -p -m pytest
	COLUMNS=150 UV_PROJECT_ENVIRONMENT=.venv315 uv run --python 3.15 --all-extras --all-packages coverage run -p -m pytest
	@uv run coverage combine
	@uv run coverage report

.PHONY: testcov
testcov: ## Run tests with coverage and generate an HTML report
	@# To test using a specific version of python, run 'make install-all-python' then set environment variable PYTEST_PYTHON=3.11 or similar
	COLUMNS=150 $(if $(PYTEST_PYTHON),UV_PROJECT_ENVIRONMENT=.venv$(subst .,,$(PYTEST_PYTHON))) uv run $(if $(PYTEST_PYTHON),--python $(PYTEST_PYTHON)) coverage run -m pytest -n auto --dist=loadgroup --durations=20
	@uv run coverage combine
	@uv run coverage report
	@echo "building coverage html"
	@uv run coverage html

.PHONY: integration-localstack
integration-localstack: ## Run the harness LocalStack tests (needs Docker and LOCALSTACK_AUTH_TOKEN)
	uv run --all-packages --all-extras pytest src/pydantic_ai_harness/integration_tests/localstack

.PHONY: integration-mongodb
integration-mongodb: ## Run the harness MongoDB tests (`docker run -d -p 27017:27017 mongo:8`, or set MONGODB_TEST_URL)
	uv run --all-packages --all-extras pytest src/pydantic_ai_harness/integration_tests/mongodb

.PHONY: integration-postgres
integration-postgres: ## Run the harness Postgres tests (`docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres postgres:17`, or set POSTGRES_TEST_URL)
	uv run --all-packages --all-extras pytest src/pydantic_ai_harness/integration_tests/postgres

.PHONY: integration-redis
integration-redis: ## Run the harness Redis tests (`docker run -d -p 6379:6379 redis:8.10.3`, or set REDIS_TEST_URL)
	uv run --all-packages --all-extras pytest src/pydantic_ai_harness/integration_tests/redis

.PHONY: integration-azure-durable-task
integration-azure-durable-task: ## Run the harness Azure Durable Task tests (`docker run -d -p 8080:8080 -p 8082:8082 mcr.microsoft.com/dts/dts-emulator:v0.0.9`, or set AZURE_DURABLE_TASK_TEST_ENDPOINT)
	uv run --all-packages --all-extras pytest src/pydantic_ai_harness/integration_tests/azure_durable_task

.PHONY: integration-bubblewrap
integration-bubblewrap: ## Run the harness BubblewrapWorkspace tests, those that need a working `bwrap` included (set BWRAP_REQUIRE_LIVE=1 to fail rather than skip them without one)
	uv run --all-packages --all-extras pytest tests/harness/bubblewrap_sandbox
.PHONY: integration-kubernetes
integration-kubernetes: ## Run the harness Kubernetes sandbox tests against real sandboxd (`GOBIN=$$PWD/.bin go install sigs.k8s.io/agent-sandbox/packages/sandboxd/cmd/sandboxd@v1.0.7`, then set SANDBOXD_BIN)
	uv run --all-packages --all-extras pytest src/pydantic_ai_harness/integration_tests/kubernetes/test_live_sandboxd.py

# The cluster's credentials go to their own file, even when KUBECONFIG is set, so the current kubectl context is never touched.
KUBERNETES_LIVE_KUBECONFIG ?= $(HOME)/.kube/pydantic-ai-live

.PHONY: integration-kubernetes-cluster
integration-kubernetes-cluster: ## Run the harness Kubernetes sandbox live tier on a kind cluster it creates or reuses, with agent-sandbox's newest release and staging sandboxd (needs Docker, kind and kubectl; delete it with `kind delete cluster --name pydantic-ai-live`)
	KUBECONFIG="$(KUBERNETES_LIVE_KUBECONFIG)" tests/harness/kubernetes_sandbox/cluster/up.sh
	KUBECONFIG="$(KUBERNETES_LIVE_KUBECONFIG)" PYDANTIC_AI_HARNESS_KUBERNETES_LIVE=1 uv run --all-packages --all-extras pytest -m kubernetes_live tests/harness/kubernetes_sandbox

.PHONY: integration-logfire-platform
integration-logfire-platform: ## Run the live Harness Agent Control conformance suite (see its README first)
	uv run --all-packages --all-extras --no-extra mcp-tasks pytest src/pydantic_ai_harness/integration_tests/logfire_platform

.PHONY: update-examples
update-examples: ## Update documentation examples
	uv run -m pytest --update-examples tests/test_examples.py

.PHONY: update-vcr-tests
update-vcr-tests: ## Update tests using VCR that hit LLM APIs; note you'll need to set API keys as appropriate
	uv run -m pytest --record-mode=rewrite tests

.PHONY: all
all: format lint typecheck testcov ## Run code formatting, linting, static type checks, and tests with coverage report generation

.PHONY: help
help: ## Show this help (usage: make help)
	@echo "Usage: make [recipe]"
	@echo "Recipes:"
	@awk '/^[a-zA-Z0-9_-]+:.*?##/ { \
		helpMessage = match($$0, /## (.*)/); \
		if (helpMessage) { \
			recipe = $$1; \
			sub(/:/, "", recipe); \
			printf "  \033[36m%-20s\033[0m %s\n", recipe, substr($$0, RSTART + 3, RLENGTH); \
		} \
	}' $(MAKEFILE_LIST)
