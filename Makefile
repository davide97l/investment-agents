.PHONY: install test lint format analyze

install:
	uv sync --dev

test:
	uv run pytest

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests

# Usage: make analyze COMPANY="OpenAI"
analyze:
	uv run company-agent analyze "$(COMPANY)"
