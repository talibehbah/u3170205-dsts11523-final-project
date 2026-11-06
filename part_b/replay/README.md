# Recorded local model requests

The live pipeline writes original Ollama request and response envelopes under `requests/`. Request hashes include the endpoint, model, prompt, schema and options. Complete checked answers and their measured elapsed time are saved under `answers/`. The demo conversation is recorded after evaluation.

No energy-model recordings are supplied from this environment because Ollama was unavailable. The client raises an explicit missing-recording error rather than inventing a reply or borrowing the tutorial’s data. Run the live pipeline locally to create the recordings before building the final Docker image.
