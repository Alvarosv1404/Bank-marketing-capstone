FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Instala las dependencias primero para que Docker pueda reutilizar esta capa.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia solo lo que el servicio necesita en tiempo de ejecución.
COPY app.py .
COPY model/ ./model/

EXPOSE 9696

# La mayoría de plataformas entregan $PORT; localmente se usa 9696 por defecto.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT:-9696}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-9696} --workers 2 --timeout 60 app:app"]
