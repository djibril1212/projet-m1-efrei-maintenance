# Dockerfile pour l'API FastAPI de maintenance prédictive
# Build :  docker build -t predictive-maintenance-api .
# Run   :  docker run -p 8000:8000 predictive-maintenance-api

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dépendances système minimales (libgomp pour scikit-learn, gcc pour shap si compile)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        && rm -rf /var/lib/apt/lists/*

# Installer les deps en premier pour bénéficier du cache Docker
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copier le code et les artefacts
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

# Utilisateur non-root (sécurité)
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
