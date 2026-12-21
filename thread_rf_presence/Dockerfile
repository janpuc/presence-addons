ARG BUILD_FROM=python:3.12-slim-bookworm
FROM ${BUILD_FROM}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    iputils-ping \
    iproute2 \
    jq \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY host/pyproject.toml ./host/
COPY host/src ./host/src
COPY default_config.yaml /app/default_config.yaml
COPY run.sh /app/run.sh

RUN pip install --no-cache-dir ./host && chmod +x /app/run.sh

EXPOSE 8080/tcp 5515/udp

CMD ["/app/run.sh"]
