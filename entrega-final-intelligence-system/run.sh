#!/usr/bin/env bash
# Levanta todo el sistema (Redis Stack, Phoenix y la API) con una sola instrucción: ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Se creó el archivo .env a partir de .env.example."
  echo "Completá las API keys (LLM_PROVIDER, la key del proveedor y PINECONE_API_KEY) y volvé a correr ./run.sh"
  exit 1
fi

docker compose up -d --build

echo "Esperando a que la API esté lista (la primera vez descarga el modelo de embeddings, unos minutos)..."
until curl -sf http://localhost:8000/health > /dev/null; do
  if ! docker compose ps --status running --services | grep -q '^app$'; then
    echo "La API se detuvo. Revisá los logs con: docker compose logs app"
    exit 1
  fi
  sleep 3
done

echo
echo "Listo."
echo "  API y documentación: http://localhost:8000/docs"
echo "  Trazas (Phoenix):    http://localhost:6006"
echo "  Pruebas del sistema: python scripts/system_tests.py"
