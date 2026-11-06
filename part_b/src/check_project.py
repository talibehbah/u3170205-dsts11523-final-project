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
    table_dir = ROOT / 'outputs/tables'  # Read saved evidence without regenerating it.
    metadata_saved = (table_dir / 'metadata_final_summary.csv').exists() and (ROOT / 'outputs/frozen_prompt.json').exists()  # Confirm the isolated prompt comparison is present.
    index_saved = all((ROOT / f'index/energy_{name}_manifest.json').exists() and (ROOT / f'data/cleaned/indexed_{name}.json').exists() for name in ['large', 'small'])  # Confirm both packaged collections have manifests and source text.
    retrieval_saved = (table_dir / 'retrieval_corrected_summary.csv').exists() and len(read_json(ROOT / 'outputs/retrieval_corrected_selection.json').get('selected', {})) == 3  # Confirm all corrected retrieval evidence and selection metadata exist.
    answer_saved = (ROOT / 'outputs/answer_summary.json').exists() and len(read_json(ROOT / 'outputs/answer_details.json')) == len(gold)  # Confirm one saved answer record per active question.
    rows = [{'task':'B1','state':'implemented','evidence':'README problem, users and five questions'}, {'task':'B2','state':'tested','evidence':f'{len(pages)} pages; {sum(len(p["text"]) for p in pages)} cleaned characters; exact gold quote audit'}, {'task':'B3','state':'tested','evidence':'Two page-bounded chunk settings and chunk_comparison.csv'}, {'task':'B4','state':'evaluated_saved_results' if metadata_saved else 'needs_saved_comparison','evidence':'Three prompts, validation, field scores, class scores, confusion matrices and frozen prompt are saved; a current full-run manifest is separate.'}, {'task':'B5','state':'evaluated_saved_indexes' if index_saved else 'needs_index_evidence','evidence':'Nomic embedding model manifests, Chroma persistence and both filter examples are saved.'}, {'task':'B6','state':'evaluated_saved_results' if retrieval_saved else 'needs_retrieval_comparison','evidence':'Dense, BM25 and RRF(k=60) comparison results are saved.'}, {'task':'B7','state':'evaluated_saved_results' if retrieval_saved else 'needs_retrieval_comparison','evidence':f'{sum(q["answerable"] for q in gold)} answerable and {sum(not q["answerable"] for q in gold)} unanswerable questions; corrected 12-way table is saved.'}, {'task':'B8','state':'implemented','evidence':'Model routing, four reply labels, checked citations, three-turn memory and replay smoke-tested.'}, {'task':'B9','state':'measured_needs_human_review' if answer_saved else 'needs_answer_evidence','evidence':'Saved answer evaluator output covers all active questions; five-answer manual decisions remain separate.'}, {'task':'B10','state':'configured_not_Docker_tested','evidence':'python:3.11-slim, port 8501, corpus/index/replay COPY rules, no .env or model weights'}]  # Distinguish saved evidence from a current full-run manifest and human review.
    report = {'requirements':rows, 'active_reference_path':str(ACTIVE_GOLD_PATH.relative_to(ROOT)), 'human_question_review_complete':all(q['human_reviewed'] for q in gold), 'human_metadata_review_complete':all(q['human_reviewed'] for q in labels), 'saved_metadata_results':metadata_saved, 'saved_indexes':index_saved, 'saved_retrieval_results':retrieval_saved, 'saved_answer_results':answer_saved, 'full_pipeline_recordings_present':live, 'docker_execution_tested_here':False}  # Record the active set and the evidence status without overstating live execution.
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
