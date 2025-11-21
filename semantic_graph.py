import os
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial.distance import cosine as cosine_distance

from embedding import PreTrainedEmbeddings
from graph.graph import Graph
from graph.graphtext import TextGraph
from graph.eugraph import EuGraph
from graph.eutree import EuTree
from nltk.corpus import stopwords as nltk_stopwords

try:
    from natasha import (
        Segmenter,
        MorphVocab,
        NewsEmbedding,
        NewsMorphTagger,
        NewsNERTagger,
        Doc,
    )

    NATASHA_AVAILABLE = True
except ImportError:  # optional dependency
    NATASHA_AVAILABLE = False
    Segmenter = MorphVocab = NewsEmbedding = NewsMorphTagger = NewsNERTagger = Doc = None  # type: ignore


EMBEDDING_CANDIDATES = [
    "./data/tayga_1_2.csv",
    "./data/model.csv",
]

FEATURE_NAMES = [
    "num_nodes",
    "num_edges",
    "density",
    "wiener_graph",
    "wiener_eu",
    "normalized_wiener_eu",
]


STOPWORDS_RU = set(nltk_stopwords.words("russian"))


def find_embedding_file() -> str:
    """Return path to embeddings file (Tayga or model.csv), or raise."""
    for path in EMBEDDING_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Embedding file not found. Expected ./data/tayga_1_2.csv or ./data/model.csv"
    )


def load_default_embeddings(build_index: bool = False) -> PreTrainedEmbeddings:
    """Load Tayga/model embeddings using project conventions."""
    fname = find_embedding_file()
    base = os.path.splitext(os.path.basename(fname))[0]
    index_file = f"./indexes/index-{base}.bin"
    emb = PreTrainedEmbeddings.from_embeddings_file(
        fname,
        build_index=build_index,
        index_file=index_file,
    )
    return emb


def _word_vectors_for_units(
    units: List[str],
    unit_components: Dict[str, List[str]],
    emb: PreTrainedEmbeddings,
) -> np.ndarray:
    """Return matrix of shape (N, dim) with embeddings for semantic units.

    For simple words components = [word]. For entities components is
    the list of their internal token texts; we embed by averaging.
    """
    N = len(units)
    dim = emb.dim
    vectors = np.zeros((N, dim), dtype=float)

    for i, u in enumerate(units):
        comps = unit_components.get(u) or [u]
        vecs = []
        for token in comps:
            _, v = emb.get_word_vector(token)
            vecs.append(v)
        if vecs:
            vectors[i] = np.mean(vecs, axis=0)
        else:
            vectors[i] = np.random.rand(dim)
    return vectors


def _extract_units_with_ner(text: str) -> Tuple[List[str], List[List[str]], Dict[str, List[str]]]:
    """Extract semantic units using Natasha NER plus simple token normalization.

    Returns (units, sentences, unit_components):
      - units: list of unique unit labels (words or entities)
      - sentences: list of sentences as lists of unit labels
      - unit_components: mapping unit -> list of underlying token texts
    """
    assert NATASHA_AVAILABLE

    segmenter = Segmenter()
    news_emb = NewsEmbedding()
    morph_tagger = NewsMorphTagger(news_emb)
    ner_tagger = NewsNERTagger(news_emb)
    morph_vocab = MorphVocab()

    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_morph(morph_tagger)
    doc.tag_ner(ner_tagger)

    for span in doc.spans:
        span.normalize(morph_vocab)

    # Map tokens to entity spans (PER/ORG/LOC)
    token_to_span = {}
    for span in doc.spans:
        if span.type not in {"PER", "ORG", "LOC"}:
            continue
        for token in span.tokens:
            token_to_span[id(token)] = span

    sentences_units: List[List[str]] = []
    unit_components: Dict[str, List[str]] = {}

    for sent in doc.sents:
        units_in_sent: List[str] = []
        tokens = list(sent.tokens)
        i = 0
        while i < len(tokens):
            token = tokens[i]
            span = token_to_span.get(id(token))

            # entity span start
            if span is not None and token is list(span.tokens)[0]:
                label_base = span.normal or span.text
                label = f"{label_base.replace(' ', '_')}_{span.type}"
                units_in_sent.append(label)

                comps = [t.text for t in span.tokens]
                unit_components.setdefault(label, comps)

                span_len = len(list(span.tokens))
                i += span_len
                continue

            # regular token
            word = token.text.lower()
            if word in STOPWORDS_RU:
                i += 1
                continue
            if not any(ch.isalpha() for ch in word):
                i += 1
                continue

            units_in_sent.append(word)
            unit_components.setdefault(word, [word])
            i += 1

        if units_in_sent:
            sentences_units.append(units_in_sent)

    units = list(unit_components.keys())
    return units, sentences_units, unit_components


def _extract_units_basic(text: str) -> Tuple[List[str], List[List[str]], Dict[str, List[str]]]:
    """Fallback: use TextGraph (pymorphy2 + stopwords) without NER."""
    tg = TextGraph(text)
    units = tg.words
    sentences = tg.sentences
    components = {w: [w] for w in units}
    return units, sentences, components


def _extract_units(text: str) -> Tuple[List[str], List[List[str]], Dict[str, List[str]]]:
    """Top-level semantic unit extractor with optional Natasha NER."""
    if NATASHA_AVAILABLE:
        try:
            return _extract_units_with_ner(text)
        except Exception:
            # Fallback to simple behavior on any unexpected error
            pass
    return _extract_units_basic(text)


def build_semantic_graph(
    text: str,
    emb: PreTrainedEmbeddings,
    window_size: int = 2,
    min_cooccurrence: int = 1,
    min_cosine: float = 0.0,
) -> Tuple[Graph, EuGraph, List[str]]:
    """Build a weighted semantic graph using cooccurrence plus Tayga semantics.

    Returns (Graph, EuGraph, units):
      - Graph: vertices = semantic units (words or entities),
        edge weights = cooccurrence * positive cosine similarity
      - EuGraph: same vertices and edges, but weights = Euclidean distances
      - units: list of unit labels, index i corresponds to vertex i
    """
    units, sentences, unit_components = _extract_units(text)

    N = len(units)
    if N == 0:
        V: List[int] = []
        E: List[List[int]] = []
        return Graph(V, E), EuGraph(np.zeros((0, 0)), E), []

    word_to_index = {u: i for i, u in enumerate(units)}

    # embeddings for semantic units (Tayga/model)
    vectors = _word_vectors_for_units(units, unit_components, emb)
    # cosine similarities
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    normed = vectors / norms
    cosine_sim = normed @ normed.T  # (N, N)

    # local co-occurrence in a sliding window within sentences
    coocc = np.zeros((N, N), dtype=float)
    for sent in sentences:
        idxs = [word_to_index[w] for w in sent if w in word_to_index]
        L = len(idxs)
        for i in range(L):
            j_max = L if window_size <= 0 else min(L, i + window_size + 1)
            for j in range(i + 1, j_max):
                a = idxs[i]
                b = idxs[j]
                coocc[a, b] += 1.0
                coocc[b, a] += 1.0

    # combined weight: co-occurrence * positive cosine similarity
    pos_cos = np.maximum(cosine_sim, 0.0)
    weights = coocc * pos_cos

    # thresholds by co-occurrence and cosine
    mask = (coocc >= min_cooccurrence) & (pos_cos >= min_cosine)

    V = list(range(N))
    E: List[List[int]] = []
    W = np.zeros((N, N), dtype=float)

    for i in range(N):
        for j in range(i + 1, N):
            if mask[i, j] and weights[i, j] > 0.0:
                E.append([i, j])
                W[i, j] = weights[i, j]
                W[j, i] = weights[i, j]

    gr = Graph(V, E)
    gr.put_weights(W)

    # Euclidean graph over the same vertices and edges
    egr = EuGraph(vectors, E)

    return gr, egr, units


def compute_graph_features(gr: Graph, egr: EuGraph) -> Dict[str, float]:
    """Compute a small set of global features for a text graph."""
    N = len(gr.V)
    M = len(gr.E)
    density = 0.0
    if N > 1:
        density = (2.0 * M) / (N * (N - 1))

    # Wiener index on semantic-weighted graph
    wiener_graph = 0.0
    if N > 1 and len(gr.W) != 0:
        wiener_graph = float(gr.WienerIndex(factor=True))

    # Wiener / normalized Wiener on Euclidean graph
    wiener_eu = 0.0
    normalized_wiener_eu = 0.0
    if N > 1 and len(egr.W) != 0:
        wiener_eu = float(egr.WienerIndex(factor=True))
        normalized_wiener_eu = float(egr.NormalizedWienerIndex(factor=True))

    return {
        "num_nodes": float(N),
        "num_edges": float(M),
        "density": float(density),
        "wiener_graph": float(wiener_graph),
        "wiener_eu": float(wiener_eu),
        "normalized_wiener_eu": float(normalized_wiener_eu),
    }


def feature_vector_from_text(
    text: str,
    emb: PreTrainedEmbeddings,
    window_size: int = 2,
    min_cooccurrence: int = 1,
    min_cosine: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build semantic graph and return feature vector and dict."""
    gr, egr, _ = build_semantic_graph(
        text,
        emb,
        window_size=window_size,
        min_cooccurrence=min_cooccurrence,
        min_cosine=min_cosine,
    )
    feats = compute_graph_features(gr, egr)
    vec = np.array([feats[name] for name in FEATURE_NAMES], dtype=float)
    return vec, feats


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    if v1.ndim != 1 or v2.ndim != 1:
        raise ValueError("cosine_similarity expects 1D vectors")
    if np.allclose(v1, 0) or np.allclose(v2, 0):
        return 0.0
    return 1.0 - float(cosine_distance(v1, v2))


def edge_weights_from_graph(words: List[str], W: np.ndarray, eps: float = 1e-8) -> Dict[Tuple[str, str], float]:
    """Extract dict {(w1,w2): weight} from weighted graph matrix."""
    n = len(words)
    edges: Dict[Tuple[str, str], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            w = float(W[i, j])
            if abs(w) > eps:
                key = (words[i], words[j])
                edges[key] = w
    return edges


def compare_graphs_by_words(
    words1: List[str],
    W1: np.ndarray,
    words2: List[str],
    W2: np.ndarray,
    eps: float = 1e-8,
) -> Dict[str, Dict]:
    """Compare two word graphs by their weighted edges.

    Returns a dict with three fields:
      - only_1: edges (w1, w2) present only in the first graph
      - only_2: edges present only in the second graph
      - changed: common edges with noticeably different weights
    """
    edges1 = edge_weights_from_graph(words1, W1, eps=eps)
    edges2 = edge_weights_from_graph(words2, W2, eps=eps)

    keys1 = set(edges1.keys())
    keys2 = set(edges2.keys())

    only_1 = {k: edges1[k] for k in keys1 - keys2}
    only_2 = {k: edges2[k] for k in keys2 - keys1}

    common = keys1 & keys2
    changed = {}
    for k in common:
        w1 = edges1[k]
        w2 = edges2[k]
        if abs(w1 - w2) > eps:
            changed[k] = {"w1": w1, "w2": w2}

    return {
        "only_1": only_1,
        "only_2": only_2,
        "changed": changed,
    }


def analyze_text_units(
    text: str,
    emb: PreTrainedEmbeddings,
    window_size: int = 2,
    min_cooccurrence: int = 1,
    min_cosine: float = 0.0,
) -> Dict[str, Any]:
    """Build semantic unit representation for a text.

    Returns dict with keys:
      - units: List[str] semantic unit labels
      - unit_components: Dict[str, List[str]] surface token lists for each unit
      - vectors: np.ndarray (N, dim) embedding vectors for units
      - context: np.ndarray (N, dim) context vectors (weighted by neighbour edges)
      - W: np.ndarray (N, N) symmetric weight matrix used for graph
    """
    units, sentences, unit_components = _extract_units(text)

    N = len(units)
    if N == 0:
        return {
            "units": [],
            "unit_components": {},
            "vectors": np.zeros((0, emb.dim), dtype=float),
            "context": np.zeros((0, emb.dim), dtype=float),
            "W": np.zeros((0, 0), dtype=float),
        }

    word_to_index = {u: i for i, u in enumerate(units)}

    # embeddings for semantic units
    vectors = _word_vectors_for_units(units, unit_components, emb)

    # cosine similarities
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    normed = vectors / norms
    cosine_sim = normed @ normed.T  # (N, N)

    # local co-occurrence
    coocc = np.zeros((N, N), dtype=float)
    for sent in sentences:
        idxs = [word_to_index[w] for w in sent if w in word_to_index]
        L = len(idxs)
        for i in range(L):
            j_max = L if window_size <= 0 else min(L, i + window_size + 1)
            for j in range(i + 1, j_max):
                a = idxs[i]
                b = idxs[j]
                coocc[a, b] += 1.0
                coocc[b, a] += 1.0

    pos_cos = np.maximum(cosine_sim, 0.0)
    weights = coocc * pos_cos

    mask = (coocc >= min_cooccurrence) & (pos_cos >= min_cosine)

    W = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(i + 1, N):
            if mask[i, j] and weights[i, j] > 0.0:
                W[i, j] = weights[i, j]
                W[j, i] = weights[i, j]

    # context vectors: weighted average of neighbour embeddings
    context = np.zeros_like(vectors)
    for i in range(N):
        w_row = W[i]
        s = float(w_row.sum())
        if s > 0:
            context[i] = (w_row[:, None] * vectors).sum(axis=0) / s
        else:
            context[i] = vectors[i]

    return {
        "units": units,
        "unit_components": unit_components,
        "vectors": vectors,
        "context": context,
        "W": W,
    }


def align_units_by_embeddings(
    units_a: List[str],
    vectors_a: np.ndarray,
    units_b: List[str],
    vectors_b: np.ndarray,
    sim_threshold: float = 0.7,
) -> Dict[str, Any]:
    """Align units in A and B into 'concepts' using cosine similarity.

    Returns dict with:
      - concepts: List[dict] with keys 'a', 'b', 'label_a', 'label_b', 'sim'
      - a_to_concept: Dict[int, int]
      - b_to_concept: Dict[int, int]
    """
    Na = len(units_a)
    Nb = len(units_b)

    if Na == 0 and Nb == 0:
        return {"concepts": [], "a_to_concept": {}, "b_to_concept": {}}

    # normalize vectors
    def _norm(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
        return v / n

    va = _norm(vectors_a) if Na > 0 else np.zeros((0, 0))
    vb = _norm(vectors_b) if Nb > 0 else np.zeros((0, 0))

    if Na > 0 and Nb > 0:
        sim_matrix = va @ vb.T
    else:
        sim_matrix = np.zeros((Na, Nb), dtype=float)

    # best matches
    best_b_for_a = [-1] * Na
    best_sim_a = [0.0] * Na
    for i in range(Na):
        if Nb == 0:
            continue
        j = int(np.argmax(sim_matrix[i]))
        best_b_for_a[i] = j
        best_sim_a[i] = float(sim_matrix[i, j])

    best_a_for_b = [-1] * Nb
    best_sim_b = [0.0] * Nb
    for j in range(Nb):
        if Na == 0:
            continue
        i = int(np.argmax(sim_matrix[:, j]))
        best_a_for_b[j] = i
        best_sim_b[j] = float(sim_matrix[i, j])

    # build concepts
    concepts: List[Dict[str, Any]] = []
    a_to_concept: Dict[int, int] = {}
    b_to_concept: Dict[int, int] = {}

    # mutual best matches above threshold -> paired concepts
    for i in range(Na):
        j = best_b_for_a[i]
        if j < 0:
            continue
        if best_a_for_b[j] != i:
            continue
        sim = best_sim_a[i]
        if sim < sim_threshold and units_a[i] != units_b[j]:
            # allow exact label matches even if sim below threshold
            continue
        c_idx = len(concepts)
        concepts.append(
            {
                "a": i,
                "b": j,
                "label_a": units_a[i],
                "label_b": units_b[j],
                "sim": sim,
            }
        )
        a_to_concept[i] = c_idx
        b_to_concept[j] = c_idx

    # remaining a-only units
    for i in range(Na):
        if i in a_to_concept:
            continue
        c_idx = len(concepts)
        concepts.append(
            {
                "a": i,
                "b": None,
                "label_a": units_a[i],
                "label_b": None,
                "sim": 0.0,
            }
        )
        a_to_concept[i] = c_idx

    # remaining b-only units
    for j in range(Nb):
        if j in b_to_concept:
            continue
        c_idx = len(concepts)
        concepts.append(
            {
                "a": None,
                "b": j,
                "label_a": None,
                "label_b": units_b[j],
                "sim": 0.0,
            }
        )
        b_to_concept[j] = c_idx

    return {
        "concepts": concepts,
        "a_to_concept": a_to_concept,
        "b_to_concept": b_to_concept,
    }
