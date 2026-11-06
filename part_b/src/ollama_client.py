"""Use real local Ollama responses, or replay those exact requests."""
import json  # Store the original response envelopes.
import time  # Measure live request latency.
import re  # Read the model parameter count.
import requests  # Call the local Ollama HTTP API.
from src.common import ROOT, fingerprint, settings, write_json  # Share configuration and request hashing.
class MissingRecording(RuntimeError):  # Signal that replay data is unavailable.
    pass  # Missing replay data must never become a fabricated reply.
class OllamaClient:  # Manage local model requests and recordings.
    def __init__(self, recorded=None, cache_dir=None, force_fresh=False):  # Load settings and select replay mode.
        self.config = settings()  # Read environment variables at startup.
        self.recorded = self.config['recorded'] if recorded is None else recorded  # Tests can choose the mode explicitly.
        self.cache_dir = cache_dir or ROOT / 'replay/requests'  # Keep assignment-specific recordings.
        self.force_fresh = force_fresh  # Live diagnostic runs can bypass an old matching recording.
        self.cache_dir.mkdir(parents=True, exist_ok=True)  # Create the local cache folder.
        self.model_info = None  # Record the checked model once.
    def check_models(self):  # Check models.
        if self.recorded:  # Replay only a matching saved request.
            return  # Replay uses the provenance stored with each request.
        response = requests.post(self.config['host'] + '/api/show', json={'model': self.config['chat_model']}, timeout=30)  # Ask Ollama about the selected chat model.
        response.raise_for_status()  # Stop if the model is not installed.
        info = response.json()  # Read the model details.
        count = info.get('details', {}).get('parameter_size', '')  # Ollama reports sizes such as 3.1B.
        match = re.fullmatch(r'([0-9.]+)\s*([BM])', count.upper())  # Parse billions or millions.
        if not match or float(match[1]) * (1 if match[2] == 'B' else 0.001) > 4:  # Enforce the four-billion-parameter limit.
            raise ValueError(f'Use a chat model of at most 4B parameters; Ollama reports {count!r}.')  # Enforce the assignment limit.
        self.model_info = {'model': self.config['chat_model'], 'parameter_size': count, 'digest': fingerprint(info)}  # Save reproducibility details.
        write_json(ROOT / 'replay/model_info.json', self.model_info)  # Package the checked model identity.
    def request(self, endpoint, payload):  # Request.
        key = fingerprint({'endpoint': endpoint, 'payload': payload})  # Exact prompts and schemas define a recording.
        path = self.cache_dir / f'{key}.json'  # Keep responses independent for safe interrupted runs.
        if path.exists() and not self.force_fresh:  # Validate an existing recording before using it.
            record = json.loads(path.read_text())  # Reuse identical requests during a resumed run.
            if record.get('origin') != 'ollama_live' or record.get('request') != payload or record.get('endpoint') != endpoint:  # Reject mismatched provenance.
                raise ValueError('Replay provenance or request mismatch.')  # Reject stale or synthetic recordings.
            return record['response'], record['seconds'], True  # Preserve the measured live latency.
        if self.recorded:  # Do not call Ollama in replay mode.
            raise MissingRecording(f'No recording for this request ({key[:12]}). Run the pipeline in live mode first.')  # Never fall back to made-up answers.
        started = time.perf_counter()  # Start the request timer.
        response = requests.post(self.config['host'] + endpoint, json=payload, timeout=(10, 600))  # Allow local generation time.
        response.raise_for_status()  # Keep server failures visible.
        envelope = response.json()  # Store the full original Ollama reply.
        seconds = time.perf_counter() - started  # Measure wall time including HTTP transfer.
        record = {'origin': 'ollama_live', 'endpoint': endpoint, 'request': payload, 'response': envelope, 'seconds': seconds, 'model_info': self.model_info}  # Preserve evidence for replay.
        write_json(path, record)  # Save only successful real responses.
        return envelope, seconds, False  # Report a live request.
    def chat(self, messages, schema):  # Request a schema-constrained model response.
        output_budget = 450 if schema.__name__ == 'Route' else 900  # Reserve enough tokens for answers while bounding router output.
        payload = {'model': self.config['chat_model'], 'messages': messages, 'format': schema.model_json_schema(), 'stream': False, 'options': {'temperature': 0, 'seed': self.config['seed'], 'num_ctx': 8192, 'num_predict': output_budget}}  # Ask for structured JSON deterministically.
        response, seconds, replayed = self.request('/api/chat', payload)  # Use the same path for live and replay.
        return {'raw': response['message']['content'], 'seconds': seconds, 'prompt_tokens': response.get('prompt_eval_count', 0), 'replayed': replayed}  # Retain observed tokens and timing.
    def embed(self, texts, query=False):  # Request Nomic vectors in bounded batches.
        prefix = 'search_query: ' if query else 'search_document: '  # Nomic uses task prefixes.
        output = []  # Preserve input order across batches.
        for start in range(0, len(texts), 32):  # Send embeddings in bounded batches.
            batch = texts[start:start + 32]  # Bound local memory use.
            payload = {'model': self.config['embed_model'], 'input': [prefix + t for t in batch], 'truncate': False}  # Reject silently truncated input.
            response, _, _ = self.request('/api/embed', payload)  # Save genuine Nomic embeddings for replay.
            vectors = response['embeddings']  # Get one vector per input.
            if len(vectors) != len(batch):  # Require one vector for every input text.
                raise ValueError('Ollama returned the wrong number of embeddings.')  # Prevent source/vector misalignment.
            output.extend(vectors)  # Retain one vector for every passage.
        return output  # Chroma receives explicit embeddings.
