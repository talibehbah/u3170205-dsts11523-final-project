# Recorded local model requests

The live pipeline writes original Ollama request and response envelopes under `requests/`. Request hashes include the endpoint, model, prompt, schema and options. Complete checked answers and their measured elapsed time are saved under `answers/`. The demo conversation is recorded after evaluation.

The repository contains genuine Ollama request and answer recordings for the saved metadata, retrieval and answer experiments. Replay raises an explicit missing-recording error for a question or history that is not recorded; it never invents a reply or borrows tutorial data. A current full-run manifest is not present, so live execution and Docker packaging still require local verification.
