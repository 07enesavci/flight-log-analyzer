# flight-log-analyzer — web arayüzü, REST API ve CLI tek imajda
#   docker build -t fla .
#   docker run --rm -p 8501:8501 fla                                   # web → http://localhost:8501
#   docker run --rm -p 8000:8000 fla fla api --host 0.0.0.0            # API → http://localhost:8000/docs
#   docker run --rm -v "$PWD:/data" fla fla analyze /data/ucus.bin     # CLI
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir build && python -m build --wheel --outdir /dist

FROM python:3.12-slim
LABEL org.opencontainers.image.title="flight-log-analyzer" \
      org.opencontainers.image.description="İHA uçuş logu analiz aracı (ArduPilot/PX4)" \
      org.opencontainers.image.licenses="MIT"
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    MPLBACKEND=Agg \
    FLA_CACHE_DIR=/cache/parquet \
    FLA_MODEL_DIR=/cache/models
COPY --from=build /dist/*.whl /tmp/
RUN WHL=$(ls /tmp/*.whl) && pip install --no-cache-dir "${WHL}[web,api]" && rm -f /tmp/*.whl \
    && useradd --create-home --uid 1000 fla && mkdir -p /cache /data && chown fla:fla /cache /data
USER fla
WORKDIR /data
VOLUME ["/cache"]
EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1
CMD ["fla", "web", "--host", "0.0.0.0", "--headless"]
