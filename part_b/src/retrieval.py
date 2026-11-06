"""Dense, keyword and reciprocal-rank searches share the same passages."""
import re  # Tokenise words consistently for queries and documents.
from collections import defaultdict  # Sum reciprocal ranks.
import numpy as np  # Sort keyword scores.
from rank_bm25 import BM25Okapi  # Implement the required keyword baseline.
from src.common import ROOT, fingerprint, write_json, read_json  # Keep index provenance.
def tokens(text):  # Tokens.
    return re.findall(r'[a-z0-9]+', text.lower())  # Keep years and numerical energy values.
def make_collection(chunks, client, name):  # Make collection.
    import chromadb  # Import Chroma only when vectors are needed.
    from chromadb.config import Settings  # Disable product telemetry.
    database = chromadb.PersistentClient(path=str(ROOT / 'index'), settings=Settings(anonymized_telemetry=False))  # Save the index for Docker.
    metadata = {'corpus_hash': fingerprint(chunks), 'embed_model': client.config['embed_model']}  # Detect stale indexes.
    try:  # Keep a failed external operation visible.
        collection = database.get_collection(name, embedding_function=None)  # Never download an automatic embedding model.
        if collection.count() == len(chunks) and all(collection.metadata.get(k) == v for k, v in metadata.items()):  # Reuse an index with matching metadata.
            return collection  # Reuse only an index with identical inputs.
        database.delete_collection(name)  # Rebuild an outdated collection explicitly.
    except chromadb.errors.NotFoundError:  # Handle this specific failure.
        pass  # A first run has no collection yet.
    vectors = client.embed([c['text'] for c in chunks])  # Use Nomic embeddings from local Ollama.
    collection = database.create_collection(name, embedding_function=None, metadata={**metadata, 'hnsw:space': 'cosine'})  # Rank by cosine distance.
    for start in range(0, len(chunks), 100):  # Add chunks to Chroma in bounded batches.
        batch = chunks[start:start + 100]  # Keep Chroma writes bounded.
        metadatas = [{k: c[k] for k in ['doc_id', 'title', 'source_url', 'page', 'jurisdiction', 'topic']} for c in batch]  # Store both code and LLM fields.
        collection.add(ids=[c['chunk_id'] for c in batch], documents=[c['text'] for c in batch], metadatas=metadatas, embeddings=vectors[start:start + len(batch)])  # Align IDs, texts, labels and vectors.
    write_json(ROOT / f'index/{name}_manifest.json', metadata)  # Include index provenance in the package.
    return collection  # Reuse this collection during evaluation and chat.
def rrf(rankings, constant=60):  # Rrf.
    scores = defaultdict(float)  # No score calibration is needed across search methods.
    for ranking in rankings:  # Combine each retrieval ranking.
        for rank, item in enumerate(ranking, 1):  # Add the reciprocal-rank score.
            scores[item] += 1 / (constant + rank)  # RRF uses one-based ranks and k=60.
    return sorted(scores, key=lambda key: (-scores[key], key))  # Break ties reproducibly.
class SearchIndex:  # Search chunks with BM25, dense or hybrid retrieval.
    def __init__(self, chunks, client=None, collection=None):  # Store chunks and optional embedding resources.
        self.chunks = chunks  # Keep a common ordering for keyword scores.
        self.lookup = {c['chunk_id']: c for c in chunks}  # Resolve results without changing source fields.
        self.client, self.collection = client, collection  # Dense search requires both.
        self.bm25 = BM25Okapi([tokens(c['text']) for c in chunks])  # Build the keyword index once.
    def search(self, query, method='hybrid', k=10, where=None, rewrite=False):  # Return ranked passages using the selected method.
        if rewrite:  # Expand the query with the fixed synonym vocabulary.
            query = expand_query(query)  # Apply the frozen improvement without gold labels.
        eligible = [i for i, c in enumerate(self.chunks) if not where or all(c.get(key) == val for key, val in where.items())]  # Apply the same filter to both methods.
        if not eligible:  # Return no results when the filter removes every chunk.
            return []  # An empty filter result is a valid retrieval failure.
        scores = self.bm25.get_scores(tokens(query))  # Score the entire corpus before selecting eligible rows.
        lexical = [self.chunks[i]['chunk_id'] for i in sorted(eligible, key=lambda i: (-scores[i], self.chunks[i]['chunk_id'])) if scores[i] > 0][:max(k, 30)]  # Exclude zero-evidence keyword hits.
        if method == 'bm25':  # Use the lexical ranking for BM25 requests.
            return [self.lookup[key] for key in lexical[:k]]  # The offline baseline needs no LLM.
        if self.client is None or self.collection is None:  # Require an index for dense retrieval.
            raise RuntimeError('Dense search needs a recorded or live Nomic index. Run the live pipeline first.')  # Do not substitute a different embedding model.
        vector = self.client.embed([query], query=True)[0]  # Reuse exact query embeddings in replay.
        result = self.collection.query(query_embeddings=[vector], n_results=min(max(k, 30), len(eligible)), where=where, include=['distances'])  # Ask Chroma for candidates.
        dense = result['ids'][0]  # Chroma already returns distance order.
        ranked = dense if method == 'dense' else rrf([dense, lexical])  # Fuse the two top-30 candidate lists.
        return [self.lookup[key] for key in ranked[:k]]  # Return passages with their source fields.
def infer_filter(question):  # Infer filter.
    return {'jurisdiction': 'ACT'} if re.search(r'\b(ACT|Canberra)\b', question, re.I) else {'jurisdiction': 'Australia'}  # Use a query-only rule, never the gold document ID.
def expand_query(query):  # Expand query.
    extra = []  # Expand a small, documented household-energy vocabulary.
    for pattern, words in [(r'\b(aircon|air con)\b', 'air conditioning cooling'), (r'\b(heater|heating)\b', 'reverse cycle thermostat'), (r'\b(draught|draft)\b', 'draught-proofing sealing gaps'), (r'\b(power bills?|electricity bills?)\b', 'energy costs household')]:  # Check each fixed synonym rule.
        if re.search(pattern, query, re.I):  # Add synonyms only for a matching phrase.
            extra.append(words)  # Add synonyms while preserving the original question.
    return query + (' ' + ' '.join(extra) if extra else '')  # Freeze this rule before measuring it.
