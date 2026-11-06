"""Run preparation, evaluation and recording from one command."""
import argparse  # Select preparation or the complete workflow.
import json  # Write readable console summaries.
import sys  # Make imports independent of the current working directory.
from pathlib import Path  # Locate Part B from this script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Allow python src/run_pipeline.py.
from src.common import ROOT, ACTIVE_GOLD_PATH, fingerprint, read_json, write_json, settings  # Share paths and settings.
from src.corpus import prepare, verify_gold, SETTINGS  # Reuse the notebook's preparation steps.
from src.retrieval import SearchIndex, make_collection  # Reuse the app's retrieval implementation.
from src.metadata import PROMPTS, ask_metadata, check_metadata  # Keep extraction and evaluation consistent.
from src.evaluation import save_table, metadata_experiment, evaluate_search, select_retrieval_configuration, evaluate_improvement, evaluate_answers  # Save all requested metrics.
from src.ollama_client import OllamaClient  # Never substitute simulated LLM results.
from src.answers import EnergyAssistant  # Evaluate the same answering engine as Streamlit.
def prepare_workflow():  # Prepare workflow.
    pages, audit = prepare()  # Read and validate the six PDFs.
    gold = read_json(ACTIVE_GOLD_PATH)  # Use the automatically verified references for evaluation.
    checks = verify_gold(pages, gold)  # Prove exact quote preservation.
    save_table('corpus_audit', audit)  # Show character counts before and after cleaning.
    save_table('gold_quote_preservation', checks)  # Keep a check for every question.
    indexes, chunk_rows = {}, []  # Build the local keyword baseline for both settings.
    for name, (size, overlap) in SETTINGS.items():  # Build the index for each chunk setting.
        chunks = read_json(ROOT / f'data/cleaned/chunks_{name}.json')  # Reuse the prepared text.
        indexes[name] = SearchIndex(chunks)  # BM25 requires no model server.
        lengths = [len(c['text']) for c in chunks]  # Measure actual rather than requested sizes.
        chunk_rows.append({'setting': name, 'size': size, 'overlap': overlap, 'chunks': len(chunks), 'min_chars': min(lengths), 'max_chars': max(lengths), 'mean_chars': sum(lengths)/len(lengths)})  # Compare storage and context costs.
    save_table('chunk_comparison', chunk_rows)  # Export the two-setting table.
    per_question, summary = evaluate_search(indexes, gold, methods=('bm25',), output_prefix='bm25_retrieval')  # Run the genuine offline baseline.
    failures = []  # Analyse three observed keyword failures.
    for row in per_question[(per_question.method == 'bm25') & (~per_question.filtered) & (per_question['hit@3'] == 0)].to_dict('records'):  # Keep the first unfiltered BM25 misses.
        q = next(q for q in gold if q['id'] == row['id'])  # Recover the expected quote for review.
        top_ids = json.loads(row['retrieved'])  # Inspect the actual first result for this miss.
        first = indexes[row['setting']].lookup[top_ids[0]] if top_ids else None  # Keep the observed result rather than infer one.
        explanations = {'Q10': 'BM25 ranks other draught-proofing advice above the specific Seniors guide quote. Similar savings claims appear in several guides, and a different source may answer this broadly worded question. This exposes a limitation of the single-reference source metric.', 'Q19': 'The exact efficiency range is present, but other reverse-cycle passages rank higher. The query asks for an efficiency range while the quoted sentence uses efficiencies and numerical values. The basic tokenizer does not stem those variants.', 'Q24': 'The query asks about duct insulation, but general insulation advice and other ducting passages rank above the ACT sentence with R1.5. Shared words retrieve related material without guaranteeing that the specific recommended value is in the top three.'}  # Describe three observed keyword failures.
        finding = 'The exact reference quote crosses a chunk boundary.' if not row['gold_chunk_exists'] else explanations.get(q['id'], 'The exact quote exists, but other passages rank higher in BM25. Inspect the saved first result and reference wording before changing retrieval.')  # Avoid claiming a missing chunk when it exists.
        failures.append({'id':row['id'],'setting':row['setting'],'question':q['question'],'gold_quote':q['gold_quote'],'rank':row['rank'],'retrieved':row['retrieved'],'first_result':first['text'] if first else '', 'finding':finding,'response':'Compare the dense and hybrid ranks, and check whether an alternative retrieved source also supports the answer.'})  # Keep source-specific interpretation separate from answer correctness.
        if len(failures) == 3:  # Apply this condition before continuing.
            break  # Keep three traceable cases.
    save_table('three_search_failures', failures)  # Use genuine measured misses.
    return pages, gold, indexes, summary  # Let the notebook reuse all objects.
def full_workflow(recorded=None, force_fresh=False):  # Full workflow.
    pages, gold, lexical, _ = prepare_workflow()  # Every full run begins with the data checks.
    client = OllamaClient(recorded=recorded, force_fresh=force_fresh)  # Choose live or strict replay.
    print('Checking the local Ollama models…', flush=True)  # Show progress before model requests.
    client.check_models()  # Verify that the chat model has at most 4B parameters.
    labelled = read_json(ROOT / 'gold/metadata_sections.json')  # Reference labels stay outside prompts.
    large = lexical['large'].chunks  # Evaluate all three prompts on the same 15 sections.
    print('Comparing metadata prompts on 15 sections…', flush=True)  # This stage records 45 prompt trials.
    frozen = metadata_experiment(client, labelled, large)  # Select and freeze before extracting the complete corpus.
    indexes, metadata_rows = {}, []  # Keep both chunk configurations.
    for name in SETTINGS:  # Evaluate each prepared chunk setting.
        chunks = read_json(ROOT / f'data/cleaned/chunks_{name}.json')  # Load the exact chunk text evaluated later.
        print(f'Extracting {name} metadata for {len(chunks)} chunks…', flush=True)  # Show the current chunk configuration.
        for number, chunk in enumerate(chunks, 1):  # Extract metadata for each chunk.
            run = ask_metadata(client, chunk['text'], frozen['version'])  # Use the frozen prompt everywhere.
            checked = check_metadata(run['raw'], chunk['text'])  # Invalid output remains invalid.
            chunk['topic'] = checked.get('topic', 'unknown') if checked['all_checks'] else 'unknown'  # Avoid storing unsupported metadata as fact.
            if number % 25 == 0:  # Apply this condition before continuing.
                print(f'  {name}: {number}/{len(chunks)}', flush=True)  # Report progress during longer local runs.
            metadata_rows.append({'setting': name, 'chunk_id': chunk['chunk_id'], **checked, **run})  # Save all-section validity rates.
        write_json(ROOT / f'data/cleaned/indexed_{name}.json', chunks)  # Store the exact texts and checked metadata used by the app.
        collection = make_collection(chunks, client, f'energy_{name}')  # Build real Nomic/Chroma indexes.
        indexes[name] = SearchIndex(chunks, client, collection)  # Share retrieval across evaluation and app.
    write_json(ROOT / 'outputs/metadata_all_sections.json', metadata_rows)  # Preserve all replies and checks.
    save_table('metadata_all_sections_summary', [{'setting': name, 'n': sum(r['setting']==name for r in metadata_rows), 'invalid_rate': sum(r['setting']==name and not r['all_checks'] for r in metadata_rows)/sum(r['setting']==name for r in metadata_rows)} for name in SETTINGS])  # Report the frozen prompt's corpus-wide invalid rate.
    print('Evaluating dense, BM25 and hybrid search…', flush=True)  # Run all twelve retrieval configurations.
    _, summary = evaluate_search(indexes, gold)  # Run dense/BM25/hybrid × two settings × two filter states.
    selected = select_retrieval_configuration(summary)  # Compare all twelve measured configurations fairly.
    setting = selected['setting']  # Use the selected chunk setting for the app and answer checks.
    rewrite = evaluate_improvement(indexes[setting], gold, setting, selected['method'], selected['filtered'])  # Measure expansion without changing the selected retrieval settings.
    config = {**selected, 'rewrite': rewrite, 'corpus_hash': fingerprint(pages), 'gold_hash': fingerprint(gold), 'metadata_prompt_hash': frozen['prompt_hash'], 'embed_model': client.config['embed_model'], 'chat_model': client.config['chat_model']}  # Bind the app to the evaluated configuration.
    write_json(ROOT / 'outputs/app_config.json', config)  # Package the chosen configuration.
    index = indexes[setting]  # Use the same collection in the app and answer checks.
    code_hits = index.search('Which system is suitable for a Canberra winter?', where={'jurisdiction':'ACT'})  # Demonstrate a code-computed filter.
    llm_hits = index.search('How can appliances save energy?', where={'topic':'appliances'})  # Demonstrate a checked LLM-extracted filter.
    write_json(ROOT / 'outputs/filter_examples.json', {'code_filter': {'where': {'jurisdiction':'ACT'}, 'ids': [h['chunk_id'] for h in code_hits]}, 'llm_filter': {'where': {'topic':'appliances'}, 'ids': [h['chunk_id'] for h in llm_hits]}})  # Keep both demonstrations.
    assistant = EnergyAssistant(client, index, method=selected['method'], rewrite=rewrite, filtered=selected['filtered'])  # Use the selected settings.
    print('Checking all 30 app answers…', flush=True)  # Report the answer evaluation stage.
    answers = evaluate_answers(assistant, gold)  # Run all 30 questions through the production engine.
    history, conversation = [], []  # Record a genuine multi-turn demo separately from single-question evaluation.
    demo = ['Hi', 'What proportion of an average household energy bill can hot water represent?', 'Can you explain that more simply?', 'What is my exact electricity bill for next month?', 'What is a kilowatt-hour?', 'Thanks']  # Cover greeting, evidence, follow-up, unknown and general reply.
    for question in demo:  # Record each demo question and answer.
        result = assistant.ask(question, history)  # Save the exact history-conditioned requests for replay.
        conversation.append({'question': question, 'result': result})  # Retain actual model outputs.
        history.extend([{'role':'user','content':question}, {'role':'assistant','content':result['answer']}])  # Keep the last three turns only.
        history = history[-6:]  # Bound memory consistently with the app.
    write_json(ROOT / 'replay/demo_conversation.json', conversation)  # Replay must use these exact responses.
    from src.plots import model_plots  # Plot only after all measured tables exist.
    model_plots()  # Save metadata confusion matrices and full retrieval comparison.
    write_json(ROOT / 'outputs/run_manifest.json', {'status':'pipeline_completed', 'mode':'replay' if client.recorded else 'live', 'settings':client.config, 'corpus_hash':fingerprint(pages), 'gold_hash':fingerprint(gold), 'metadata_labels_hash':fingerprint(labelled), 'human_gold_review_complete':all(q['human_reviewed'] for q in gold), 'human_metadata_review_complete':all(q['human_reviewed'] for q in labelled), 'five_answer_reviews_complete':False})  # Separate automated completion from human judgement.
    return answers  # Print real answer metrics in the CLI and notebook.
def metadata_only_workflow(recorded=None, force_fresh=False):  # Extract metadata without selection, embeddings or retrieval evaluation.
    frozen = read_json(ROOT / 'outputs/frozen_prompt.json')  # Use the verified production selection.
    if frozen.get('version') not in PROMPTS or frozen.get('prompt_hash') != fingerprint(PROMPTS[frozen['version']]):  # Reject stale prompt provenance.
        raise ValueError('outputs/frozen_prompt.json does not match the shared metadata prompt source.')  # Prevent extraction with an unverified prompt.
    client = OllamaClient(recorded=recorded, force_fresh=force_fresh)  # Choose live or strict replay.
    client.check_models()  # Check the local chat model before extraction.
    metadata_rows = []  # Keep every response and validation result.
    for name in SETTINGS:  # Extract both prepared chunk settings.
        chunks = read_json(ROOT / f'data/cleaned/chunks_{name}.json')  # Use prepared source text without rebuilding retrieval indexes.
        for number, chunk in enumerate(chunks, 1):  # Process every chunk once.
            run = ask_metadata(client, chunk['text'], frozen['version'])  # Use the verified shared prompt.
            checked = check_metadata(run['raw'], chunk['text'])  # Keep invalid responses invalid.
            chunk['topic'] = checked.get('topic', 'unknown') if checked['all_checks'] else 'unknown'  # Store only fully grounded topics.
            metadata_rows.append({'setting': name, 'chunk_id': chunk['chunk_id'], **checked, **run})  # Preserve the complete extraction record.
            if number % 25 == 0:  # Report progress during the longer local run.
                print(f'  {name}: {number}/{len(chunks)}', flush=True)  # Make progress visible without changing results.
        write_json(ROOT / f'data/cleaned/indexed_{name}.json', chunks)  # Save chunks with checked metadata for later indexing.
    write_json(ROOT / 'outputs/metadata_all_sections.json', metadata_rows)  # Save all responses and checks.
    save_table('metadata_all_sections_summary', [{'setting': name, 'n': sum(r['setting'] == name for r in metadata_rows), 'invalid_rate': sum(r['setting'] == name and not r['all_checks'] for r in metadata_rows) / sum(r['setting'] == name for r in metadata_rows)} for name in SETTINGS])  # Summarise extraction validity only.
    return {'prompt_version': frozen['version'], 'prompt_hash': frozen['prompt_hash'], 'rows': len(metadata_rows)}  # Report the extraction provenance.
def index_only_workflow(recorded=None, force_fresh=False):  # Build Chroma collections from saved metadata without extraction or evaluation.
    client = OllamaClient(recorded=recorded, force_fresh=force_fresh)  # Choose live or strict replay for embeddings.
    client.check_models()  # Check the local chat model before using the Ollama service.
    collections = {}  # Report the collections created from saved chunks.
    for name in SETTINGS:  # Build both prepared chunk indexes.
        path = ROOT / f'data/cleaned/indexed_{name}.json'  # Require the completed metadata stage.
        if not path.exists():  # Stop rather than extracting metadata implicitly.
            raise FileNotFoundError(f'Missing {path}; run --metadata-only first.')  # Keep stages explicit.
        chunks = read_json(path)  # Reuse source text and checked metadata exactly as saved.
        collection = make_collection(chunks, client, f'energy_{name}')  # Request Nomic vectors and persist the Chroma collection.
        collections[name] = collection.count()  # Record the stored chunk count.
    return {'collections': collections, 'stage': 'embeddings_and_chroma_only'}  # Do not start retrieval evaluation or answering.
def answers_only_workflow(recorded=None, force_fresh=False):  # Evaluate answers with saved indexes and the selected configuration only.
    config = read_json(ROOT / 'outputs/app_config.json')  # Reuse the measured retrieval and expansion settings.
    gold = read_json(ACTIVE_GOLD_PATH)  # Evaluate against the active automatically verified references.
    if config.get('gold_hash') != fingerprint(gold):  # Reject stale configuration provenance.
        raise ValueError('outputs/app_config.json does not match the active corrected question references.')  # Keep references and scores aligned.
    client = OllamaClient(recorded=recorded, force_fresh=force_fresh)  # Use live requests or strict recordings explicitly.
    client.check_models()  # Check the local models before answer evaluation.
    chunks = read_json(ROOT / f"data/cleaned/indexed_{config['setting']}.json")  # Load the existing selected index data.
    collection = make_collection(chunks, client, f"energy_{config['setting']}")  # Reopen the selected Chroma collection.
    index = SearchIndex(chunks, client, collection)  # Share the normal retrieval implementation.
    assistant = EnergyAssistant(client, index, method=config['method'], rewrite=config['rewrite'], filtered=config['filtered'])  # Apply every saved setting.
    return evaluate_answers(assistant, gold)  # Run only the answer-evaluation stage.
def main():  # Run the selected command-line workflow.
    parser = argparse.ArgumentParser(description='Prepare or run Part B.')  # Keep the command line simple.
    parser.add_argument('--prepare-only', action='store_true')  # Run extraction, chunks and BM25 without Ollama.
    parser.add_argument('--live', action='store_true')  # Record real local model calls.
    parser.add_argument('--replay', action='store_true')  # Reuse exact recorded calls only.
    parser.add_argument('--metadata-only', action='store_true')  # Extract full-corpus metadata without downstream stages.
    parser.add_argument('--index-only', action='store_true')  # Build Nomic and Chroma indexes from saved metadata.
    parser.add_argument('--answers-only', action='store_true')  # Evaluate answers using saved indexes and configuration.
    args = parser.parse_args()  # Read explicit mode flags.
    if args.live and args.replay:  # Apply this condition before continuing.
        parser.error('Choose --live or --replay, not both.')  # Avoid an ambiguous connection mode.
    if args.prepare_only and (args.live or args.replay or args.metadata_only or args.index_only or args.answers_only):  # Keep preparation separate from model workflows.
        parser.error('--prepare-only cannot be combined with another workflow mode.')  # Avoid an ambiguous workflow.
    if sum(bool(value) for value in (args.metadata_only, args.index_only, args.answers_only)) > 1:  # Keep stage commands separate.
        parser.error('--metadata-only, --index-only and --answers-only are separate stages.')  # Avoid implicit downstream work.
    try:  # Keep a failed external operation visible.
        if args.prepare_only:  # Apply this condition before continuing.
            pages, gold, _, summary = prepare_workflow()  # Produce only evidence measured without a model.
            print(f'Prepared 6 documents, {len(pages)} pages, {sum(len(p["text"]) for p in pages):,} cleaned characters.')  # Show the actual corpus size.
            print(summary.to_string(index=False))  # Print real keyword retrieval metrics.
        elif args.metadata_only:  # Handle metadata extraction without downstream evaluation.
            print(json.dumps(metadata_only_workflow(False if args.live else True if args.replay else None, force_fresh=args.live), indent=2))  # Use the standard final prompt without rerunning selection.
        elif args.index_only:  # Handle embedding and storage without evaluation.
            print(json.dumps(index_only_workflow(False if args.live else True if args.replay else None, force_fresh=args.live), indent=2))  # Use saved metadata only.
        elif args.answers_only:  # Handle answer evaluation without extraction or indexing.
            print(json.dumps(answers_only_workflow(False if args.live else True if args.replay else None, force_fresh=args.live), indent=2))  # Use saved indexes and references only.
        else:  # Handle the alternative case.
            print(json.dumps(full_workflow(False if args.live else True if args.replay else None, force_fresh=args.live), indent=2))  # Live mode starts fresh; replay remains strict.
    except Exception as error:  # Handle this specific failure.
        print(f'Part B stopped: {error}', file=sys.stderr)  # Show a useful failure without claiming success.
        raise SystemExit(1)  # Keep automation failures detectable.
if __name__ == '__main__':  # Apply this condition before continuing.
    main()  # Support local and Docker pipeline runs.
