FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg ANONYMIZED_TELEMETRY=False
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY app.py .
COPY data/ data/
COPY gold/ gold/
COPY index/ index/
COPY replay/ replay/
COPY outputs/ outputs/
# Check only the packaged runtime assets; a fresh full-pipeline manifest is not required for replay mode.
RUN python - <<'PY'
from pathlib import Path

required = [
    Path('app.py'),
    Path('outputs/app_config.json'),
    Path('outputs/frozen_prompt.json'),
    Path('index/chroma.sqlite3'),
    Path('index/energy_large_manifest.json'),
    Path('index/energy_small_manifest.json'),
    Path('data/cleaned/indexed_large.json'),
    Path('data/cleaned/indexed_small.json'),
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit('Missing Docker runtime asset(s): ' + ', '.join(missing))
if not list(Path('replay/requests').glob('*.json')):
    raise SystemExit('No genuine replay requests were packaged.')
if not list(Path('replay/answers').glob('*.json')):
    raise SystemExit('No genuine replay answers were packaged.')
print('Docker runtime assets verified; replay mode does not require a fresh run manifest.')
PY
ENV OLLAMA_HOST=http://host.docker.internal:11434 CHAT_MODEL=qwen2.5:3b EMBED_MODEL=nomic-embed-text USE_RECORDED=1
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
