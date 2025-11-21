import re
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np

from semantic_graph import build_semantic_graph, load_default_embeddings


# -----------------------------
# Helpers: building graphs
# -----------------------------


def build_word_graph_from_text(
    text: str,
    window_size: int = 2,
    min_cooccurrence: int = 1,
    min_cosine: float = 0.0,
    emb=None,
) -> Tuple[List[str], np.ndarray]:
    """Build a word/phrase graph for a text using existing semantic_graph logic.

    Returns:
      units: list of node labels
      W: adjacency matrix (weights, symmetric)
    """
    if emb is None:
        emb = load_default_embeddings(build_index=False)
    gr, _egr, units = build_semantic_graph(
        text,
        emb,
        window_size=window_size,
        min_cooccurrence=min_cooccurrence,
        min_cosine=min_cosine,
    )
    W = np.array(gr.W, dtype=float)
    return units, W


def build_sentence_graph_from_text(
    text: str,
    sim_threshold: float = 0.5,
    emb=None,
) -> Tuple[List[str], np.ndarray]:
    """Build a 'semantic' sentence graph: nodes = sentences, edges by embedding similarity."""
    if emb is None:
        emb = load_default_embeddings(build_index=False)

    # very simple sentence split
    raw_sents = re.split(r"[.!?…]+", text)
    sents = [s.strip() for s in raw_sents if s.strip()]
    n = len(sents)
    if n == 0:
        return [], np.zeros((0, 0), dtype=float)

    dim = emb.dim
    vectors = np.zeros((n, dim), dtype=float)

    for i, sent in enumerate(sents):
        tokens = sent.split()
        vecs = []
        for w in tokens:
            _, v = emb.get_word_vector(w)
            vecs.append(v)
        if vecs:
            vectors[i] = np.mean(vecs, axis=0)
        else:
            vectors[i] = np.random.rand(dim)

    # cosine similarities
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    normed = vectors / norms
    sim = normed @ normed.T

    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= sim_threshold:
                W[i, j] = sim[i, j]
                W[j, i] = sim[i, j]

    units = [f"S{i}" for i in range(n)]
    return units, W


def _align_adjacency(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Align adjacency matrices to a shared node ordering by labels."""
    vocab = sorted(set(units1) | set(units2))
    idx_vocab = {u: i for i, u in enumerate(vocab)}

    n = len(vocab)
    A1 = np.zeros((n, n), dtype=float)
    A2 = np.zeros((n, n), dtype=float)

    idx1 = {u: i for i, u in enumerate(units1)}
    idx2 = {u: i for i, u in enumerate(units2)}

    # fill A1
    for u, i1 in idx1.items():
        for v, j1 in idx1.items():
            if j1 <= i1:
                continue
            w = float(W1[i1, j1])
            if w == 0.0:
                continue
            iu = idx_vocab[u]
            iv = idx_vocab[v]
            A1[iu, iv] = w
            A1[iv, iu] = w

    # fill A2
    for u, i2 in idx2.items():
        for v, j2 in idx2.items():
            if j2 <= i2:
                continue
            w = float(W2[i2, j2])
            if w == 0.0:
                continue
            iu = idx_vocab[u]
            iv = idx_vocab[v]
            A2[iu, iv] = w
            A2[iv, iu] = w

    return A1, A2, vocab


def _cosine(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(v1.dot(v2) / (n1 * n2))


# -----------------------------
# Level 1: sets and adjacency
# -----------------------------


def jaccard_nodes(units1: List[str], units2: List[str]) -> float:
    s1 = set(units1)
    s2 = set(units2)
    if not s1 and not s2:
        return 1.0
    inter = len(s1 & s2)
    union = len(s1 | s2)
    return inter / union if union > 0 else 0.0


def jaccard_edges(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> float:
    edges1 = set()
    for i, u in enumerate(units1):
        for j, v in enumerate(units1):
            if j <= i:
                continue
            if W1[i, j] != 0:
                edges1.add(frozenset((u, v)))

    edges2 = set()
    for i, u in enumerate(units2):
        for j, v in enumerate(units2):
            if j <= i:
                continue
            if W2[i, j] != 0:
                edges2.add(frozenset((u, v)))

    if not edges1 and not edges2:
        return 1.0
    inter = len(edges1 & edges2)
    union = len(edges1 | edges2)
    return inter / union if union > 0 else 0.0


def adjacency_cosine(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> float:
    A1, A2, _ = _align_adjacency(units1, W1, units2, W2)
    # upper triangle without diagonal
    triu_idx = np.triu_indices_from(A1, k=1)
    a1 = A1[triu_idx]
    a2 = A2[triu_idx]
    return _cosine(a1, a2)


def similarity_level1(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> Dict[str, float]:
    return {
        "jaccard_nodes": jaccard_nodes(units1, units2),
        "jaccard_edges": jaccard_edges(units1, W1, units2, W2),
        "adjacency_cosine": adjacency_cosine(units1, W1, units2, W2),
    }


# -----------------------------
# Level 2: structural features
# -----------------------------


def structural_features(units: List[str], W: np.ndarray) -> Dict[str, float]:
    n = len(units)
    if n == 0:
        return {
            "num_nodes": 0.0,
            "num_edges": 0.0,
            "density": 0.0,
            "avg_degree": 0.0,
            "max_degree": 0.0,
            "avg_clustering": 0.0,
            "num_components": 0.0,
            "avg_shortest_path": 0.0,
        }

    A = (W > 0).astype(float)
    G = nx.from_numpy_array(A)

    num_nodes = float(G.number_of_nodes())
    num_edges = float(G.number_of_edges())
    density = float(nx.density(G))

    degrees = [d for _, d in G.degree()]
    avg_degree = float(np.mean(degrees)) if degrees else 0.0
    max_degree = float(np.max(degrees)) if degrees else 0.0

    if num_nodes > 1 and num_edges > 0:
        clustering = nx.clustering(G)
        avg_clustering = float(np.mean(list(clustering.values())))
        num_components = float(nx.number_connected_components(G))
        try:
            avg_shortest = float(nx.average_shortest_path_length(G))
        except nx.NetworkXError:
            avg_shortest = 0.0
    else:
        avg_clustering = 0.0
        num_components = num_nodes
        avg_shortest = 0.0

    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "density": density,
        "avg_degree": avg_degree,
        "max_degree": max_degree,
        "avg_clustering": avg_clustering,
        "num_components": num_components,
        "avg_shortest_path": avg_shortest,
    }


def similarity_level2(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> Dict[str, Any]:
    f1 = structural_features(units1, W1)
    f2 = structural_features(units2, W2)
    names = sorted(f1.keys())
    v1 = np.array([f1[k] for k in names], dtype=float)
    v2 = np.array([f2[k] for k in names], dtype=float)
    return {
        "feature_names": names,
        "features_1": f1,
        "features_2": f2,
        "cosine": _cosine(v1, v2),
    }


# -----------------------------
# Level 3: GED + spectral
# -----------------------------


def normalized_laplacian_eigenvalues(
    units: List[str],
    W: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Return first k eigenvalues of the normalized Laplacian.

    Used as a simple spectral fingerprint of the graph structure.
    """
    A = (W > 0).astype(float)
    if A.shape[0] == 0:
        return np.zeros((k,), dtype=float)
    L = nx.normalized_laplacian_matrix(nx.from_numpy_array(A)).toarray()
    vals = np.linalg.eigvalsh(L)
    vals = np.sort(vals)
    if len(vals) >= k:
        return vals[:k]
    out = np.zeros((k,), dtype=float)
    out[: len(vals)] = vals
    return out


def _to_nx_graph(units: List[str], W: np.ndarray) -> nx.Graph:
    A = (W > 0).astype(int)
    G = nx.from_numpy_array(A)
    # attach labels as node attributes
    mapping = {i: units[i] for i in range(len(units))}
    G = nx.relabel_nodes(G, mapping)
    return G


def graph_edit_distance(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
    timeout: float = 1.0,
) -> float:
    G1 = _to_nx_graph(units1, W1)
    G2 = _to_nx_graph(units2, W2)
    try:
        ged = nx.graph_edit_distance(G1, G2, timeout=timeout)
        if ged is None:
            return float("nan")
        return float(ged)
    except Exception:
        return float("nan")


def spectral_distance(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
    k: int = 10,
) -> float:
    v1 = normalized_laplacian_eigenvalues(units1, W1, k=k)
    v2 = normalized_laplacian_eigenvalues(units2, W2, k=k)
    return float(np.linalg.norm(v1 - v2))


def similarity_level3(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> Dict[str, float]:
    return {
        "graph_edit_distance": graph_edit_distance(units1, W1, units2, W2),
        "spectral_distance": spectral_distance(units1, W1, units2, W2),
    }


# -----------------------------
# Level 4: shortest-path kernel
# -----------------------------


def shortest_path_histogram(units: List[str], W: np.ndarray) -> Dict[int, int]:
    A = (W > 0).astype(float)
    G = nx.from_numpy_array(A)
    hist: Dict[int, int] = {}
    for lengths in nx.all_pairs_shortest_path_length(G):
        _, dists = lengths
        for _, d in dists.items():
            if d == 0:
                continue
            hist[d] = hist.get(d, 0) + 1
    return hist


def shortest_path_kernel(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> float:
    """Simple shortest-path graph kernel: dot product of path length histograms."""
    h1 = shortest_path_histogram(units1, W1)
    h2 = shortest_path_histogram(units2, W2)
    if not h1 and not h2:
        return 1.0

    all_lengths = sorted(set(h1.keys()) | set(h2.keys()))
    v1 = np.array([h1.get(l, 0) for l in all_lengths], dtype=float)
    v2 = np.array([h2.get(l, 0) for l in all_lengths], dtype=float)
    return _cosine(v1, v2)


def similarity_level4(
    units1: List[str],
    W1: np.ndarray,
    units2: List[str],
    W2: np.ndarray,
) -> Dict[str, float]:
    return {
        "shortest_path_kernel": shortest_path_kernel(units1, W1, units2, W2),
    }
