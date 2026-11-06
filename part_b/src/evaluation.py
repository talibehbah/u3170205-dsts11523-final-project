"""Measure metadata, retrieval and checked answers without dropping failures."""
import json  # Store lists in CSV fields.
import statistics  # Summarise observed times and copy ratios.
import pandas as pd  # Save readable metric tables.
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix  # Report every main-label class.
from src.common import ROOT, fingerprint, write_json  # Save reproducible evaluation evidence.
from src.metadata import PROMPTS, ask_metadata, check_metadata  # Reuse the production metadata checker.
from src.retrieval import infer_filter  # Query-derived filters avoid gold leakage.
LABELS = ['heating_cooling', 'hot_water', 'appliances', 'statistics', 'other']  # Fix class order in tables and figures.
def save_table(name, rows):  # Save table.
    path = ROOT / 'outputs/tables' / f'{name}.csv'  # Keep all metric tables together.
    path.parent.mkdir(parents=True, exist_ok=True)  # Create output folders on a first run.
    pd.DataFrame(rows).to_csv(path, index=False)  # Preserve every question or section row.
    return pd.DataFrame(rows)  # Let the notebook display the same values.
def select_retrieval_configuration(summary):  # Select one application configuration from all measured rows.
    frame = summary.copy()  # Keep the saved twelve-way comparison unchanged.
    frame['_setting_order'] = frame['setting'].map({'large': 0, 'small': 1})  # Prefer the larger context only after metric ties.
    frame['_method_order'] = frame['method'].map({'dense': 0, 'bm25': 1, 'hybrid': 2})  # Resolve method ties reproducibly.
    frame['_filter_order'] = (~frame['filtered']).astype(int)  # Prefer a filtered result only after all measured metrics tie.
    selected = frame.sort_values(['MRR', 'hit@5', 'hit@3', 'hit@1', '_setting_order', '_method_order', '_filter_order'], ascending=[False] * 7).iloc[0]  # Apply the documented metric order.
    return {'setting': selected['setting'], 'method': selected['method'], 'filtered': bool(selected['filtered']), 'selection_rule': 'highest MRR, then hit@5, hit@3 and hit@1; ties prefer large chunks, dense then BM25 then hybrid, then filtered'}  # Save every selected setting.
def metadata_experiment(client, labelled, chunks):  # Metadata experiment.
    lookup = {c['chunk_id']: c for c in chunks}  # Gold labels refer to fixed chunk IDs.
    runs, summaries = [], []  # Keep raw outputs and all denominators.
    for version in PROMPTS:  # Score each frozen metadata prompt.
        selected = []  # One version uses the same labelled sections.
        for gold in labelled:  # Compare every response with its reference label.
            chunk = lookup[gold['chunk_id']]  # Do not feed expected labels to the LLM.
            result = ask_metadata(client, chunk['text'], version)  # Run the selected prompt.
            checked = check_metadata(result['raw'], chunk['text'])  # Apply the four checks in order.
            valid = checked['all_checks']  # Invalid predictions count as wrong for every field.
            predicted_terms, true_terms = set(checked.get('terms', [])), set(gold['terms'])  # Compare term sets, not order.
            row = {'version': version, 'chunk_id': chunk['chunk_id'], **result, **checked, 'gold_topic': gold['topic'], 'pred_topic': checked.get('topic') if valid else 'invalid', 'topic_correct': valid and checked.get('topic') == gold['topic'], 'terms_exact_match': valid and predicted_terms == true_terms, 'terms_jaccard': len(predicted_terms & true_terms) / len(predicted_terms | true_terms) if valid and predicted_terms | true_terms else float(valid), 'evidence_exact_match': valid and checked.get('evidence') == gold['evidence']}  # Record strict field scores.
            if valid and not all([row['topic_correct'], row['terms_exact_match'], row['evidence_exact_match']]):  # Record field-level failures separately.
                row['failure_type'] = 'wrong value'  # Distinguish valid but gold-disagreeing output.
            selected.append(row)  # Retain every section, including invalid output.
        frame = pd.DataFrame(selected)  # Summarise a fixed set of sections.
        metrics = {'version': version, 'n': len(frame)}  # Report the denominator.
        frame['diagnostic_topic_correct'] = frame['schema_valid'] & (frame['topic'] == frame['gold_topic'])  # Separate topic behaviour from strict grounding.
        frame['reference_disagreement'] = frame['all_checks'] & ~(frame['topic_correct'] & frame['terms_exact_match'] & frame['evidence_exact_match'])  # Keep valid alternate extractions visible.
        for column in ['valid_json', 'schema_valid', 'evidence_exact', 'terms_exact', 'all_checks', 'topic_correct', 'diagnostic_topic_correct', 'terms_exact_match', 'terms_jaccard', 'evidence_exact_match', 'reference_disagreement']:  # Export validation and reference-comparison metrics.
            metrics[column] = float(frame[column].mean())  # Invalid field values already count as zero.
        metrics.update(mean_seconds=float(frame.seconds.mean()), mean_prompt_tokens=float(frame.prompt_tokens.mean()), invalid_rate=1-float(frame.all_checks.mean()))  # Use measured request statistics.
        precision, recall, f1, support = precision_recall_fscore_support(frame.gold_topic, frame.pred_topic, labels=LABELS, zero_division=0)  # Include invalids as missed true classes.
        metrics['macro_f1'] = float(f1.mean())  # Average over all five predeclared classes.
        save_table(f'metadata_{version}_classes', [{'topic': label, 'precision': p, 'recall': r, 'F1': f, 'support': int(n)} for label, p, r, f, n in zip(LABELS, precision, recall, f1, support)])  # Report all classes.
        matrix = pd.crosstab(pd.Categorical(frame.gold_topic, categories=LABELS), pd.Categorical(frame.pred_topic, categories=LABELS + ['invalid']), dropna=False)  # Keep an explicit invalid column.
        matrix.to_csv(ROOT / f'outputs/tables/metadata_{version}_confusion.csv', index_label='actual')  # Store counts rather than only a plot.
        summaries.append(metrics)  # Preserve one summary row per version.
        runs.extend(selected)  # Keep raw model replies for review.
    best = sorted(summaries, key=lambda r: (-r['macro_f1'], -r['all_checks'], r['mean_prompt_tokens'], r['version']))[0]['version']  # Select by main-label performance, validity and prompt cost.
    frozen = {'version': best, 'prompt': PROMPTS[best], 'prompt_hash': fingerprint(PROMPTS[best]), 'label_hash': fingerprint(labelled), 'selection': 'highest macro-F1, then all-check rate, then fewer prompt tokens'}  # Freeze before full-corpus metadata extraction.
    write_json(ROOT / 'outputs/frozen_prompt.json', frozen)  # Reuse this exact prompt thereafter.
    write_json(ROOT / 'outputs/metadata_raw.json', runs)  # Save original and checked replies.
    save_table('metadata_summary', summaries)  # Make the V1/V2/V3 table.
    save_table('metadata_failure_types', [{'version': v, 'failure_type': f, 'count': sum(r['version'] == v and r['failure_type'] == f for r in runs)} for v in PROMPTS for f in ['format failure', 'unsupported evidence', 'wrong value']])  # Count all three failure categories.
    return frozen  # Pass the frozen choice to the index builder.
def matching_gold(hits, question):  # Matching gold.
    return [i for i, h in enumerate(hits, 1) if h['doc_id'] == question['doc_id'] and h['page'] == question['page'] and question['gold_quote'] in h['text']]  # Multiple overlapping chunks may contain the same gold quote.
def evaluate_search(indexes, gold, methods=('dense', 'bm25', 'hybrid'), output_prefix='retrieval'):  # Evaluate search.
    rows = []  # Save all configurations for each question.
    for setting, index in indexes.items():  # Evaluate each chunk setting.
        for method in methods:  # Evaluate each retrieval method.
            for filtered in [False, True]:  # Compare filtered and unfiltered searches.
                for q in gold:  # Score each question.
                    if not q['answerable']:  # Exclude questions without reference evidence.
                        continue  # Retrieval hit rates use only questions with gold evidence.
                    where = infer_filter(q['question']) if filtered else None  # Never derive a filter from the expected source.
                    hits = index.search(q['question'], method=method, k=10, where=where)  # Retrieve the top ten for MRR.
                    ranks = matching_gold(hits, q)  # Find exact gold-containing chunks.
                    rank = min(ranks, default=0)  # A missing gold chunk has reciprocal rank zero.
                    rows.append({'setting': setting, 'method': method, 'filtered': filtered, 'id': q['id'], 'rank': rank, 'hit@1': int(0 < rank <= 1), 'hit@3': int(0 < rank <= 3), 'hit@5': int(0 < rank <= 5), 'MRR': 1/rank if rank else 0, 'retrieved': json.dumps([h['chunk_id'] for h in hits]), 'filter': json.dumps(where), 'gold_chunk_exists': any(q['gold_quote'] in c['text'] and c['doc_id'] == q['doc_id'] and c['page'] == q['page'] for c in index.chunks)})  # Keep chunk-boundary failures visible.
    frame = save_table(f'{output_prefix}_per_question', rows)  # Make failures traceable to actual searches.
    summary = frame.groupby(['setting', 'method', 'filtered'])[['hit@1', 'hit@3', 'hit@5', 'MRR']].mean().reset_index()  # Compare the required twelve configurations.
    summary['n'] = frame.groupby(['setting', 'method', 'filtered']).size().to_numpy()  # Show equal question counts.
    save_table(f'{output_prefix}_summary', summary.to_dict('records'))  # Save the comparison table.
    return frame, summary  # Reuse the measured values in analysis.
def evaluate_improvement(index, gold, setting, method, filtered):  # Evaluate query expansion for the selected configuration.
    rows = []  # Measure frozen query expansion on exactly the same questions.
    for enabled in [False, True]:  # Compare query expansion settings.
        for q in gold:  # Score each answerable question.
            if q['answerable']:  # Skip unanswerable questions for retrieval metrics.
                where = infer_filter(q['question']) if filtered else None  # Derive the same filter from the question in both trials.
                ranks = matching_gold(index.search(q['question'], method=method, k=10, where=where, rewrite=enabled), q)  # Change only the expansion rule.
                rank = min(ranks, default=0)  # Missing evidence remains a failure.
                rows.append({'setting': setting, 'method': method, 'filtered': filtered, 'id': q['id'], 'expanded': enabled, 'hit@1': int(0 < rank <= 1), 'hit@3': int(0 < rank <= 3), 'hit@5': int(0 < rank <= 5), 'MRR': 1/rank if rank else 0})  # Keep paired results.
    frame = save_table('improvement_per_question', rows)  # Allow question-by-question comparison.
    summary = frame.groupby(['setting', 'method', 'filtered', 'expanded'])[['hit@1', 'hit@3', 'hit@5', 'MRR']].mean().reset_index()  # Report improvements or regressions honestly.
    save_table('improvement_summary', summary.to_dict('records'))  # Do not assume expansion improves results.
    return bool(summary.set_index('expanded').loc[True, 'MRR'] > summary.set_index('expanded').loc[False, 'MRR'])  # Use expansion only if measured MRR improves.
def evaluate_answers(assistant, gold):  # Evaluate answers.
    rows, details = [], []  # Keep compact tables and complete evidence separately.
    for q in gold:  # Evaluate each question through the app engine.
        result = assistant.ask(q['question'])  # Use the real app path without giving it the gold answer.
        details.append({'id': q['id'], **result})  # Save the full checked response.
        gold_ids = {c['chunk_id'] for c in assistant.index.chunks if q['answerable'] and c['doc_id'] == q['doc_id'] and c['page'] == q['page'] and q['gold_quote'] in c['text']}  # Determine all valid gold chunks after answering.
        valid_citation_ids = {citation.get('chunk_id') for citation, check in zip(result.get('citations', []), result.get('checks', [])) if citation.get('chunk_id') and check.get('known_source', True) and check['type'] != 'not found'}  # Count only citations that passed source validation.
        rows.append({'id': q['id'], 'answerable': q['answerable'], 'status': result['status'], 'label': result['label'], 'accepted': result['accepted'], 'gold_retrieved': bool(gold_ids & set(result['retrieved'])), 'gold_cited': bool(gold_ids & valid_citation_ids), 'verification_types': json.dumps([c['type'] for c in result['checks']]), 'copy_ratio': result['copy_ratio'], 'seconds': result['seconds'], 'wall_seconds': result['wall_seconds'], 'replayed': result['replayed']})  # Separate evidence acceptance from the gold-source test.
    frame = save_table('answer_checks', rows)  # Report every gold question, including unanswerables.
    answerable, unknown = frame[frame.answerable], frame[~frame.answerable]  # Use the correct denominators.
    summary = {'answerable_n': len(answerable), 'unanswerable_n': len(unknown), 'answerable_accepted_gold_cited_percent': 100*float((answerable.accepted & answerable.gold_cited).mean()), 'unanswerable_insufficient_evidence_percent': 100*float((unknown.status == 'insufficient_evidence').mean()), 'median_copy_ratio': float(frame.copy_ratio.median()), 'median_model_seconds': float(frame.seconds.median()), 'median_wall_seconds': float(frame.wall_seconds.median()), 'verification_counts': {kind: sum(c['type'] == kind for d in details for c in d['checks']) for kind in ['exact', 'relaxed', 'cleaned', 'matched', 'not found']}}  # Keep every required answer metric.
    write_json(ROOT / 'outputs/answer_summary.json', summary)  # Use real results in the notebook.
    write_json(ROOT / 'outputs/answer_details.json', details)  # Retain evidence for five human checks.
    review_path = ROOT / 'outputs/tables/five_answer_reviews.csv'  # Preserve completed reviews across identical reruns.
    previous = pd.read_csv(review_path).fillna('').to_dict('records') if review_path.exists() else []  # Read only existing real review records.
    review_rows = []  # Keep five traceable answers for review.
    for detail in details[:5]:  # Match reviews to the exact answer and citations.
        row = {'id':detail['id'],'answer':detail['answer'],'citations':json.dumps(detail['citations'],ensure_ascii=False),'reviewer':'','correct_and_supported':'','notes':''}  # Start unreviewed for a new response.
        old = next((r for r in previous if all(r[k] == row[k] for k in ['id','answer','citations'])), None)  # A changed answer needs another review.
        if old:  # Keep a review only for an unchanged response.
            row.update({k:old[k] for k in ['reviewer','correct_and_supported','notes']})  # Never silently discard a person's notes.
        review_rows.append(row)  # Preserve the actual response order.
    save_table('five_answer_reviews',review_rows)  # Never prefill a human sign-off.
    return summary  # Do not fabricate manual sign-off.
