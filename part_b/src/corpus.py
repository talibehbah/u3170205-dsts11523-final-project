"""Extract the supplied PDFs and preserve page-level evidence."""
import hashlib  # Check that source PDFs remain unchanged.
import re  # Collapse whitespace without changing words.
from pypdf import PdfReader  # Read the supplied PDF text.
from src.common import ROOT, fingerprint, read_json, write_json  # Reuse file helpers.
from src.contracts import Document  # Validate every extracted page.
SETTINGS = {'large': (800, 150), 'small': (400, 80)}  # Compare two fixed settings.
def clean_text(text):  # Collapse whitespace without changing content.
    return re.sub(r'\s+', ' ', text).strip()  # Preserve wording and punctuation.
def prepare():  # Validate and extract the supplied corpus.
    pages, audit = [], []  # Collect validated pages and document counts.
    for source in read_json(ROOT / 'data/sources.json'):  # Validate and extract each supplied document.
        path = ROOT / 'data/raw' / source['file']  # Locate one supplied PDF.
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source['sha256'], f'Changed PDF: {path.name}'  # Protect source bytes.
        reader = PdfReader(path)  # Open the document once.
        assert len(reader.pages) == source['pages'], f'Page count changed: {path.name}'  # Check the source record.
        before, after = 0, 0  # Count characters before and after cleaning.
        for number, page in enumerate(reader.pages, 1):  # Preserve one record for each PDF page.
            raw = page.extract_text() or ''  # Keep extraction failures visible.
            text = clean_text(raw)  # Normalise whitespace only.
            item = Document(doc_id=source['doc_id'], title=source['title'], source_url=source['source_url'], page=number, text=text, jurisdiction=source['jurisdiction'])  # Validate the data contract.
            pages.append(item.model_dump(mode='json'))  # Store trusted source fields with the text.
            before += len(raw)  # Count PDF-extracted characters.
            after += len(text)  # Count cleaned characters.
        audit.append({'doc_id': source['doc_id'], 'pages': len(reader.pages), 'before_chars': before, 'after_chars': after})  # Report per-document sizes.
    assert 5 <= len(audit) <= 15 and 20 <= len(pages) <= 60  # Enforce the assignment's corpus limits.
    assert sum(x['after_chars'] for x in audit) <= 180000  # Enforce the cleaned-text limit.
    write_json(ROOT / 'data/cleaned/pages.json', pages)  # Save the cleaned corpus.
    write_json(ROOT / 'outputs/corpus_audit.json', audit)  # Save extraction evidence.
    for name, (size, overlap) in SETTINGS.items():  # Save chunks for each configured size.
        write_json(ROOT / f'data/cleaned/chunks_{name}.json', chunk_pages(pages, size, overlap))  # Save both chunk settings.
    return pages, audit  # The notebook reuses these objects.
def chunk_pages(pages, size, overlap):  # Chunk pages.
    assert 0 <= overlap < size  # Guarantee progress through the text.
    chunks = []  # Never join unrelated PDF pages.
    for page in pages:  # Keep chunks within their source page.
        start = 0  # Start at the first character of this page.
        while start < len(page['text']):  # Continue until the page has been covered.
            end = min(start + size, len(page['text']))  # Keep a hard size limit.
            if end < len(page['text']):  # Move an intermediate cut to a word boundary.
                boundary = page['text'].rfind(' ', start + size // 2, end)  # Avoid splitting a word where possible.
                if boundary > start:  # Use the boundary only when it leaves a non-empty chunk.
                    end = boundary  # Move the cut to the preceding word boundary.
            text = page['text'][start:end]  # Keep an exact slice of the cleaned page.
            key = f"{page['doc_id']}_p{page['page']:02d}_{start:05d}"  # Make IDs deterministic.
            chunks.append({**page, 'chunk_id': key, 'start': start, 'end': end, 'text': text, 'chunk_hash': fingerprint(text)})  # Preserve source offsets.
            if end == len(page['text']):  # Stop after the final page segment.
                break  # This page is complete.
            start = end - overlap  # Keep shared context between adjacent chunks.
            while start > 0 and page['text'][start - 1] != ' ':  # Back up to the next whole-word start.
                start -= 1  # Start the next chunk at a whole word.
    return chunks  # Both retrieval methods use identical chunk text.
def verify_gold(pages, gold):  # Verify gold.
    lookup = {(p['doc_id'], p['page']): p['text'] for p in pages}  # Verify against the named source page.
    rows = []  # Keep a result for every question.
    for q in gold:  # Check each question against its named source page.
        ok = not q['answerable'] or bool(q['gold_quote']) and q['gold_quote'] in lookup.get((q['doc_id'], q['page']), '')  # Never use approximate matching for gold preservation.
        rows.append({'id': q['id'], 'quote_preserved': ok})  # Save proof rather than a general claim.
    assert all(r['quote_preserved'] for r in rows), 'A gold quote was changed or assigned to the wrong page.'  # Stop before evaluating damaged evidence.
    return rows  # Export the audit in the runner.
