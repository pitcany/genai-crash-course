.PHONY: help bootstrap fmt lint test sync-notion gen-from-manifest run-lesson clean install dev-install

# Variables
PYTHON := python3
UV := uv
MODULE ?= day-01-what-genai-actually-is
LESSON ?= lab

# Colors for output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[1;33m
NC := \033[0m # No Color

help:  ## Show this help message
	@echo "$(BLUE)Generative AI Crash Course - Makefile Commands$(NC)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(YELLOW)Examples:$(NC)"
	@echo "  make bootstrap"
	@echo "  make run-lesson MODULE=day-01-what-genai-actually-is LESSON=token-inspection"
	@echo "  make sync-notion"

bootstrap:  ## Set up development environment (macOS)
	@echo "$(BLUE)Bootstrapping development environment...$(NC)"
	@bash scripts/bootstrap_macos.sh

install:  ## Install dependencies with uv
	@echo "$(BLUE)Installing dependencies...$(NC)"
	@command -v $(UV) >/dev/null 2>&1 || { echo "$(YELLOW)Installing uv...$(NC)"; curl -LsSf https://astral.sh/uv/install.sh | sh; }
	$(UV) pip install -e .

dev-install:  ## Install with development dependencies
	@echo "$(BLUE)Installing development dependencies...$(NC)"
	@command -v $(UV) >/dev/null 2>&1 || { echo "$(YELLOW)Installing uv...$(NC)"; curl -LsSf https://astral.sh/uv/install.sh | sh; }
	$(UV) pip install -e ".[dev]"

fmt:  ## Format code with black and ruff
	@echo "$(BLUE)Formatting code...$(NC)"
	black src/ tests/ scripts/
	ruff check --fix src/ tests/ scripts/

lint:  ## Run linters (ruff, black check, mypy)
	@echo "$(BLUE)Running linters...$(NC)"
	ruff check src/ tests/ scripts/
	black --check src/ tests/ scripts/
	@echo "$(GREEN)✓ Linting passed$(NC)"

test:  ## Run tests with pytest
	@echo "$(BLUE)Running tests...$(NC)"
	pytest tests/ -v

test-cov:  ## Run tests with coverage report
	@echo "$(BLUE)Running tests with coverage...$(NC)"
	pytest tests/ -v --cov=genai_crash_course --cov-report=html --cov-report=term

sync-notion:  ## Sync content from Notion
	@echo "$(BLUE)Syncing from Notion...$(NC)"
	$(PYTHON) scripts/sync_from_notion.py

gen-from-manifest:  ## Generate lesson files from manifest.json
	@echo "$(BLUE)Generating lessons from manifest...$(NC)"
	$(PYTHON) scripts/generate_from_manifest.py

run-lesson:  ## Run a specific lesson (make run-lesson MODULE=day-01 LESSON=lab)
	@echo "$(BLUE)Running lesson: $(MODULE)/$(LESSON)$(NC)"
	@if [ -f "lessons/$(MODULE)/$(LESSON).py" ]; then \
		$(PYTHON) lessons/$(MODULE)/$(LESSON).py; \
	else \
		echo "$(YELLOW)Lesson file not found: lessons/$(MODULE)/$(LESSON).py$(NC)"; \
		echo "Available lessons in $(MODULE):"; \
		ls -1 lessons/$(MODULE)/*.py 2>/dev/null || echo "  No Python files found"; \
	fi

clean:  ## Clean build artifacts and cache
	@echo "$(BLUE)Cleaning build artifacts...$(NC)"
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete
	find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.ruff_cache' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.mypy_cache' -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage
	@echo "$(GREEN)✓ Cleaned$(NC)"

clean-models:  ## Remove downloaded models (frees up space)
	@echo "$(YELLOW)Warning: This will delete all downloaded models$(NC)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		rm -rf models/ ~/.cache/huggingface/hub/; \
		echo "$(GREEN)✓ Models cleaned$(NC)"; \
	fi

jupyter:  ## Start Jupyter Lab
	@echo "$(BLUE)Starting Jupyter Lab...$(NC)"
	jupyter lab

check:  ## Run health check script
	@echo "$(BLUE)Running health checks...$(NC)"
	@bash scripts/check.sh

pre-commit:  ## Install pre-commit hooks
	@echo "$(BLUE)Installing pre-commit hooks...$(NC)"
	pre-commit install

list-lessons:  ## List all available lessons
	@echo "$(BLUE)Available lessons:$(NC)"
	@find lessons -name "README.md" | sed 's|lessons/||;s|/README.md||' | sort

# Development helpers
watch-test:  ## Watch tests (requires pytest-watch)
	@echo "$(BLUE)Watching tests...$(NC)"
	ptw tests/ -- -v

notebook-convert:  ## Convert notebooks to Python scripts
	@echo "$(BLUE)Converting notebooks to Python...$(NC)"
	jupyter nbconvert --to script notebooks/*.ipynb --output-dir=lessons/

# Deployment helpers (for future use)
docker-build:  ## Build Docker image
	@echo "$(BLUE)Building Docker image...$(NC)"
	docker build -t genai-crash-course:latest .

docker-run:  ## Run Docker container
	@echo "$(BLUE)Running Docker container...$(NC)"
	docker run -it --rm genai-crash-course:latest
