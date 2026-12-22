# GECX → LangSmith export as a container, for a scheduled job (Cloud Run job, cron).
# Build from the repository root:
#   docker build -f providers/gecx/Dockerfile -t gecx-export .
# Settings come from the environment at run time (see providers/gecx/README.md); nothing
# secret is copied into the image. Only the GECX provider is copied in.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN pip install \
      "requests>=2.32,<3" \
      "google-auth>=2.40,<3" \
      "google-cloud-bigquery>=3.30,<4" \
      "opentelemetry-sdk>=1.46.1,<2" \
      "opentelemetry-exporter-otlp-proto-http>=1.46.1,<2"
COPY providers/gecx providers/gecx
RUN useradd --create-home exporter
USER exporter

# One pass from the saved position, then exit; the scheduler starts the next one.
ENTRYPOINT ["python", "-m", "providers.gecx.main", "--loop", "--max-passes", "1"]
