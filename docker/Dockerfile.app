FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home appuser

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY . /app
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8501

CMD [
  "streamlit",
  "run",
  "app/main.py",
  "--server.port=8501",
  "--server.address=0.0.0.0",
  "--browser.gatherUsageStats=false"
]
