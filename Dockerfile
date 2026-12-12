FROM python:3.11-slim
LABEL org.opencontainers.image.source=https://github.com/hamzaallen/batch-scoring-lab

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) dependencies only: this layer is cached until uv.lock changes
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) code: changes often, so it comes last
COPY src ./src

# 3) run as a normal user with the same uid as you, so mounted folders stay writable
RUN useradd --uid 1000 --create-home app \
 && mkdir -p data models && chown app data models
USER app

ENTRYPOINT ["uv", "run", "--no-sync", "python", "-u", "src/bsl/cycle.py"]
