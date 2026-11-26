# --- Étape de build : installe les dépendances dans un venv isolé ---
FROM python:3.12-slim AS build
WORKDIR /app
RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# --- Image d'entraînement (MLflow en plus) : docker compose --profile train run --rm trainer ---
FROM build AS train
# Roue PyTorch CPU (~200 Mo) au lieu de la version CUDA par défaut (plusieurs Go).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir ".[ml,dl]"
WORKDIR /work
ENTRYPOINT ["python", "-m", "copilote.ml.train"]

# --- Image finale : légère, utilisateur non root ---
FROM python:3.12-slim AS api
RUN useradd --create-home --uid 1000 app
COPY --from=build /venv /venv
ENV PATH="/venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
WORKDIR /home/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# Le port n'est publié que sur 127.0.0.1 (seul Apache y accède) : on peut faire confiance à
# l'en-tête X-Forwarded-For quelle que soit l'IP du pont Docker, pour avoir l'IP réelle du client.
CMD ["uvicorn", "copilote.api.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
