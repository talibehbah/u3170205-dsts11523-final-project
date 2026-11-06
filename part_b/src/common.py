"""Shared settings and small file helpers."""
import hashlib  # Fingerprints identify the exact inputs.
import json  # JSON stores configuration and results.
import os  # Environment variables hold local settings.
from pathlib import Path  # Paths work across operating systems.
ROOT = Path(__file__).resolve().parents[1]  # Resolve paths from Part B.
ACTIVE_GOLD_PATH = ROOT / 'gold/questions_corrected.json'  # Use the automatically verified references for current evaluation.
SEED = 3170205  # Keep model requests reproducible.
def read_json(path):  # Load a UTF-8 JSON file.
    return json.loads(Path(path).read_text(encoding='utf-8'))  # Read saved JSON.
def write_json(path, value):  # Save formatted JSON and create its folder.
    path = Path(path)  # Accept strings or Path objects.
    path.parent.mkdir(parents=True, exist_ok=True)  # Create the destination.
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')  # Save readable JSON.
def fingerprint(value):  # Create a stable hash for saved-input comparisons.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()  # Hash a stable representation.
def settings():  # Read model and replay settings from the environment.
    return {'host': os.getenv('OLLAMA_HOST', 'http://localhost:11434').rstrip('/'), 'chat_model': os.getenv('CHAT_MODEL', 'qwen2.5:3b'), 'embed_model': os.getenv('EMBED_MODEL', 'nomic-embed-text'), 'recorded': os.getenv('USE_RECORDED', '1').lower() in {'1', 'true', 'yes'}, 'seed': SEED}  # Keep deployment settings in the environment.
