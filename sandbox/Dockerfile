# Image TestPilot runs generated tests in.
# Built automatically on first use:  docker build -t testpilot-sandbox:3 sandbox
FROM python:3.12-slim

RUN pip install --no-cache-dir \
        "pytest>=8,<10" \
        "pytest-json-report>=1.5,<2" \
        "pytest-cov>=5,<8" \
        "pytest-timeout>=2.3,<3" \
        "mutmut==3.10.0"

# Run as an unprivileged user, never root.
RUN useradd --create-home --uid 1000 runner
USER runner
WORKDIR /repo
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
