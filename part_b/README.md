# Part B: Australian Household Energy Q&A

**Student ID: 3170205**

This assistant helps renters, homeowners and students find household-energy information in six Australian and ACT Government publications. Answers are checked against quoted source passages. The corpus has 55 PDF pages and 133,488 cleaned characters.

## Quick start

For the complete local workflow, use Python 3.11 from the repository root:

```bash
cd part_b
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_pipeline.py --prepare-only
```

Start Ollama in a separate terminal, then return to `part_b/`:

```bash
ollama serve
```

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python src/run_pipeline.py --live
USE_RECORDED=0 streamlit run app.py
```

For the prepared Docker app instead:

```bash
cd part_b
docker build --tag 3170205-part-b:v1.0 .
docker compose up
```

Open http://localhost:8501. Docker Compose uses replay mode by default; set `USE_RECORDED=0` for live Ollama responses. The detailed setup, staged pipeline, notebook, evaluation and Docker instructions follow below.

Typical questions include:

- How much household energy is used for hot water?
- What winter thermostat settings do the guides suggest?
- What should a Canberra household check when choosing a reverse-cycle system?
- How can appliance running costs be compared?
- What does the Australian Energy Statistics dataset contain?

RAG makes the source visible and lets the app say when the documents do not answer a question. The guides include historical advice; they cannot establish current tariffs, future rebates or a personal energy bill.

## Local setup details

Run these commands from the repository root. The first command changes into `part_b/`; the remaining local commands run there. Use Python 3.11 and a virtual environment. On Windows, use `py -3.11` if that is how Python 3.11 is installed.

```bash
cd part_b
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/WSL:

```bash
source .venv/bin/activate
```

Install the packages:

```bash
python -m pip install -r requirements.txt
```

Install and start Ollama on the computer, then download the local models:

```bash
ollama serve
```

Leave that server running, open a second terminal in `part_b/`, activate the virtual environment and download the local models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

The chat model is checked through Ollama before the full run and must have at most 4B parameters. No paid or cloud model API is used.

## Prepare the documents

```bash
python src/run_pipeline.py --prepare-only
```

This checks PDF hashes and page counts, validates each page, cleans whitespace, creates both chunk settings, verifies every gold quote and runs the BM25 baseline. I also checked all 15 metadata reference entries against their assigned source chunks. All source records and licences are in [data/SOURCES.md](data/SOURCES.md).

| Item | Measured result |
|---|---:|
| Documents | 6 |
| PDF pages | 55 |
| Characters before cleaning | 136,058 |
| Characters after cleaning | 133,488 |
| 800-character chunks / 150 overlap | 224 |
| 400-character chunks / 80 overlap | 448 |
| Answerable / unanswerable questions | 24 / 6 |
| Metadata reference sections | 15 |

The active evaluation set is `gold/questions_corrected.json`, which contains the three quotation corrections and records `human_reviewed: true` for every question. Automated review remains separate from human review. The corrected references are Q30, Q32 and Q50; each quotation was checked against the cleaned page and its source PDF, and the active file records both review states. The 15 metadata entries in `gold/metadata_sections.json` have been checked against their assigned chunks, including the appliance entry at `energy_002_p02_01276`.

Three complete quotations cross chunk boundaries: Q30 in the large setting, and Q32 and Q50 in the small setting. The corrected references remain full exact quotations from the cleaned source pages. A strict single-chunk quote check can therefore count a retrieval miss even when the retrieved passages contain relevant parts of the quotation; the scoring and chunking are unchanged.

## Run the full pipeline and record replies

With Ollama running:

```bash
python src/run_pipeline.py --live
```

The `--live` command is the complete model workflow. It requires the Ollama server and both local models to be available before it starts. The preparation-only command does not require Ollama.

The metadata stage compares V1, V2 and V3 on the same 15 reviewed development sections. The final isolated comparison selects V3 by macro-F1, then all-check rate and prompt cost. The production prompt and provenance are saved as `outputs/frozen_prompt.json` and `outputs/metadata_final_provenance.json`, with the same prompt hash as `src/metadata.py`. The original experiment files remain unchanged in the support archive for comparison. A later full run uses the shared prompt in `src/metadata.py` for corpus extraction, indexing and evaluation.

The standard production selection is now the verified V3 record in `outputs/frozen_prompt.json`, with the same prompt hash as `src/metadata.py`. The historical prompt is preserved in the development diagnostic archive. After the prepared chunk files and local Ollama model are available, extract full-corpus metadata without embeddings or retrieval evaluation with:

```bash
python src/run_pipeline.py --metadata-only --live
```

This command uses the standard frozen prompt and saves checked metadata for both chunk settings. It does not rerun prompt selection or start downstream indexing and evaluation.

After that stage has completed, build only the Nomic embeddings and Chroma collections with:

```bash
python src/run_pipeline.py --index-only --live
```

This requires `data/cleaned/indexed_large.json` and `indexed_small.json`. It does not extract metadata, evaluate retrieval or run the app.

After the indexes exist, evaluate answers only with the selected retrieval configuration and active corrected references:

```bash
python src/run_pipeline.py --answers-only --live
```

This reuses the existing index and does not extract metadata, build embeddings or rerun retrieval selection. Use `--answers-only --replay` only when matching answer recordings already exist.

Results are saved under `outputs/`; the Chroma database is in `index/`; genuine Ollama replies are in `replay/`. An interrupted run can resume using identical recorded requests. No tutorial embeddings or replies are reused for the energy corpus.

The saved `outputs/tables/five_answer_reviews.csv` records five manual answer reviews with reviewer ID, correctness and notes. Quote matching alone cannot make that judgement. The five unused metadata checks in the diagnostic folder are separate checks, not gold labels.

## Open the app

For live mode on the local computer, set the mode and start Streamlit.

Windows PowerShell:

```powershell
$env:USE_RECORDED="0"
streamlit run app.py
```

Linux/WSL:

```bash
USE_RECORDED=0 streamlit run app.py
```

Open http://localhost:8501. The model chooses **From the documents**, **General**, **Chat** or **Clarify**. Household-energy questions use checked document evidence; general replies are labelled separately from the documents; greetings use Chat; and genuinely unclear questions use Clarify. Document replies show checked quotes, source links, PDF pages and elapsed time, and only the last three turns are passed back to the model.

The sidebar switches between live and replay modes. Replay uses exact recorded requests, including conversation history. The optional **Next recorded demo message** button appears only when a genuine demo conversation recording is present. An unrecorded question produces a clear message instead of a guessed answer. Replay timing is shown separately from the original recorded response time.

Before the full live run, the app provides a source-text preview and explains how to create the model index. That preview is not presented as an evaluated RAG answer.

## Run with Docker

Run the Docker commands from `part_b/`.

The image packages the prepared Chroma index, source text and genuine replay files already in this repository. Its build check verifies those runtime assets; it does not claim that a new full pipeline run has completed.

```bash
docker build --tag 3170205-part-b:v1.0 .
docker compose up
```

Open http://localhost:8501. Compose uses WSL host networking so the container can reach Ollama on `localhost:11434`, and defaults to replay mode. The image uses `python:3.11-slim`, includes the documents, index and replay files, and excludes `.env`, notebooks and Ollama model weights.

To run replay directly with Docker:

```bash
docker run --rm -p 8501:8501 -e USE_RECORDED=1 3170205-part-b:v1.0
```

To run live mode through Docker on this WSL setup, start Ollama and use:

```bash
USE_RECORDED=0 docker compose up --build
```

The app's `OLLAMA_HOST` selects the server address; it does not change Ollama's listening interface. Compose uses host networking because Ollama is listening on the WSL host loopback interface.

For a direct live container run, use host networking as well:

```bash
docker run --rm --network host -e USE_RECORDED=0 -e OLLAMA_HOST=http://localhost:11434 3170205-part-b:v1.0
```

The host-network form uses port 8501 directly. If Ollama is instead configured to listen on a Docker-accessible non-loopback interface, you can override `OLLAMA_HOST` and use bridge networking with an explicit host mapping.

`.env.example` lists the settings used by Compose. Copy it to `.env` for private overrides. Keep `.env` out of Git and the image.

## Results

These are the measured BM25 results from preparation, using 24 answerable questions:

| Chunk setting | Jurisdiction filter | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---:|---:|---:|---:|
| 800 / 150 | No | 0.4583 | 0.6667 | 0.7500 | 0.5831 |
| 800 / 150 | Yes | 0.5000 | 0.7083 | 0.7917 | 0.6201 |
| 400 / 80 | No | 0.4167 | 0.5833 | 0.6667 | 0.5248 |
| 400 / 80 | Yes | 0.4167 | 0.6667 | 0.7500 | 0.5466 |

The larger chunks retrieve the reference evidence more often in this baseline. The filter uses the question text, not the gold source. Filtering can still exclude useful cross-jurisdiction advice. Repeated advice in several guides can also answer a question while failing its specific reference-source check.

The original run creates `metadata_summary.csv`, `retrieval_summary.csv`, `improvement_summary.csv` and `answer_checks.csv` under `outputs/tables/`, plus `answer_summary.json`. The final metadata comparison is kept separately in `metadata_final_summary.csv` and its per-class tables. The saved retrieval selection compares all 12 configurations by MRR, then hit@5, hit@3 and hit@1, with deterministic tie-breaks. It selects large chunks, dense retrieval and the jurisdiction filter. Three incomplete gold quotations were corrected and the recalculated tables are saved as `retrieval_corrected_summary.csv` and `improvement_corrected_summary.csv`; the original results remain unchanged. Corrected MRR is 0.6563 without expansion and 0.6597 with expansion, so expansion remains enabled. The saved requirement check records Docker as configured, while a fresh full-pipeline Docker run is not claimed by the repository outputs. The five-answer review export remains separate from the question-reference review.

The latest answer-only run records 41.67% accepted-and-gold-cited answers among the 24 answerable questions and 83.33% insufficient-evidence responses among the six unanswerable questions. Every supplied citation must validate against its retrieved chunk; an unsupported extra citation now fails acceptance instead of being ignored. The earlier answer results are preserved in the support archive. The five-answer review export remains available for the recorded manual decisions.

## Notebook and checks

The [Part B notebook](notebooks/part_b_energy_analysis.ipynb) contains the B1–B10 explanation, tables, plots and analysis. It uses the same source functions as the app and runner. Open it in VS Code or JupyterLab. Setting `RUN_LIVE=1` enables the full model experiment when running it locally.

From `part_b/`, open it in JupyterLab with:

```bash
jupyter lab notebooks/part_b_energy_analysis.ipynb
```

Install the additional notebook and test packages, then run the checks:

```bash
python -m pip install -r requirements-dev.txt
python src/check_project.py
```

The requirement report distinguishes tested preparation and keyword retrieval from model experiments requiring Ollama. It also keeps human reviews separate from automated checks. The assignment workflow does not require development-support files outside this repository.

## Design choices and limits

- Pages remain separate and chunks retain exact text offsets so every citation can be traced to a PDF page.
- Metadata is checked in order: JSON, schema, exact evidence, then list values present in the text. An empty terms list is allowed; an empty string is not a term and fails schema validation. Invalid metadata is stored as `unknown`.
- Dense retrieval uses Nomic embeddings; BM25 uses words; hybrid retrieval combines their ranks with RRF, k = 60.
- A jurisdiction filter assigned from the publisher is more predictable than an LLM topic, which can be wrong despite quoting real text.
- Each quote is verified against its own cited chunk. The checker tries exact, relaxed, cleaned and matched checks. A matched quote is replaced with the actual source sentence and must preserve numeric values.
- The improvement adds a small, fixed synonym vocabulary. The saved comparison uses the selected large/dense/jurisdiction-filter configuration on the same questions and enables it only because MRR improves.
- The same questions guide configuration selection, so the results are development-set results. The checked metadata labels and a separate final test set would give stronger evidence.

## Sources and assistance

The implementation follows the concepts in Weeks 10–11: structured outputs, validation, hybrid retrieval, quote checks and replay. The energy corpus contains no tutorial documents. The code is written for this project rather than copying tutorial recordings.

Technical references: [Ollama chat](https://docs.ollama.com/api/chat), [Ollama embeddings](https://docs.ollama.com/api/embed), [Chroma](https://docs.trychroma.com/), [Streamlit](https://docs.streamlit.io/) and [Pydantic](https://docs.pydantic.dev/).
