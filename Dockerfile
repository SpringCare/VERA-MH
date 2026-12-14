FROM python:3.15-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Run as a regular user, not root. Switching before the installs below means
# the files they create already belong to this user, with no chown layer.
RUN useradd --create-home vera && chown vera /app
USER vera

# Dependencies first, so this layer is cached until uv.lock changes.
# --no-dev: the image only runs `vera`; tests and linters run in CI, not here.
COPY --chown=vera pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Then the project itself, which installs the `vera` command
COPY --chown=vera . .
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
CMD ["vera", "--help"]
