"""Print requirement evidence without marking unavailable tests as passed."""
import argparse  # Select a stricter pre-Docker check.
import json  # Print a machine-readable report.
import sys  # Resolve imports from the script's location.
from pathlib import Path  # Keep commands portable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Find the shared source package.
from src.common import ROOT, ACTIVE_GOLD_PATH, read_json, write_json, fingerprint  # Reuse project files.
def audit():  # Report available evidence for each requirement.
    pages = read_json(ROOT / 'data/cleaned/pages.json')  # Read actual prepared data.
    gold = read_json(ACTIVE_GOLD_PATH)  # Check the active automatically verified references.
    labels = read_json(ROOT / 'gold/metadata_sections.json')  # Check the reviewed metadata reference set.
    manifest_path = ROOT / 'outputs/run_manifest.json'  # Check whether the completed run matches these current inputs.
    manifest = read_json(manifest_path) if manifest_path.exists() else {}  # A missing run cannot be called evaluated.
    live = all(manifest.get(key) == fingerprint(value) for key,value in [('corpus_hash',pages),('gold_hash',gold),('metadata_labels_hash',labels)])  # A completed full run writes its manifest last.
    rows = [{'task':'B1','state':'implemented','evidence':'README problem, users and five questions'}, {'task':'B2','state':'tested','evidence':f'{len(pages)} pages; {sum(len(p["text"]) for p in pages)} cleaned characters; exact gold quote audit'}, {'task':'B3','state':'tested','evidence':'Two page-bounded chunk settings and chunk_comparison.csv'}, {'task':'B4','state':'evaluated' if live else 'needs_local_Ollama','evidence':'Three prompts, validation, field scores, class scores, confusion matrices and frozen prompt implemented'}, {'task':'B5','state':'evaluated' if live else 'needs_local_Ollama','evidence':'Nomic embeddings, Chroma persistence and both filter examples implemented'}, {'task':'B6','state':'evaluated' if live else 'BM25_tested_dense_hybrid_need_Ollama','evidence':'BM25, dense and RRF(k=60) implementations'}, {'task':'B7','state':'evaluated' if live else 'BM25_measured_full_grid_needs_Ollama','evidence':f'{sum(q["answerable"] for q in gold)} answerable and {sum(not q["answerable"] for q in gold)} unanswerable questions'}, {'task':'B8','state':'implemented','evidence':'Model routing, four reply labels, checked citations, three-turn memory and strict replay'}, {'task':'B9','state':'measured_needs_human_review' if live else 'needs_local_Ollama_and_human_review','evidence':'Answer evaluator and five-answer review export implemented'}, {'task':'B10','state':'configured_not_Docker_tested','evidence':'python:3.11-slim, port 8501, corpus/index/replay COPY rules, no .env or model weights'}]  # Distinguish source coverage from executed evidence.
    report = {'requirements':rows, 'active_reference_path':str(ACTIVE_GOLD_PATH.relative_to(ROOT)), 'human_question_review_complete':all(q['human_reviewed'] for q in gold), 'human_metadata_review_complete':all(q['human_reviewed'] for q in labels), 'full_pipeline_recordings_present':live, 'docker_execution_tested_here':False}  # Record the active set without requiring archived source copies.
    write_json(ROOT / 'outputs/requirement_check.json', report)  # Package the evidence with the implementation.
    return report  # Print the same report locally and in the notebook.
if __name__ == '__main__':  # Run the report only when called as a script.
    parser=argparse.ArgumentParser()  # Expose the optional live-assets gate.
    parser.add_argument('--require-live',action='store_true')  # Gate packaging on real index and recordings.
    args=parser.parse_args()  # Read the requested check.
    result=audit()  # Inspect current evidence.
    print(json.dumps(result,indent=2))  # Show the actual state in the terminal.
    if args.require_live:  # Enforce the final-image prerequisites when requested.
        ready=result['full_pipeline_recordings_present'] and (ROOT/'index/chroma.sqlite3').exists() and any((ROOT/'replay/requests').glob('*.json'))  # Require real packaged assets.
        if not ready:  # Stop instead of packaging an incomplete live image.
            raise SystemExit('Run python src/run_pipeline.py --live before building the final Docker image.')  # Stop an incomplete submission image.
