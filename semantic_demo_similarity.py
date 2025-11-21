import os
from typing import List, Tuple

import numpy as np

from semantic_graph import (
    cosine_similarity,
    feature_vector_from_text,
    load_default_embeddings,
)


def load_texts_from_folder(path: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for fname in sorted(os.listdir(path)):
        full = os.path.join(path, fname)
        if not os.path.isfile(full):
            continue
        with open(full, encoding="utf-8") as f:
            txt = f.read()
        items.append((fname, txt))
    return items


def main() -> None:
    """Demo: поиск похожих текстов по графовым признакам."""
    base = "./data/texts/0"

    emb = load_default_embeddings(build_index=False)

    items = load_texts_from_folder(base)
    names = [name for name, _ in items]

    feats = []
    for _, txt in items:
        v, _ = feature_vector_from_text(txt, emb)
        feats.append(v)

    X = np.vstack(feats)
    n = X.shape[0]

    print(f"Всего текстов: {n}")
    print("Для каждого текста выведем два наиболее похожих.\n")

    for i in range(n):
        sims = []
        for j in range(n):
            if i == j:
                continue
            s = cosine_similarity(X[i], X[j])
            sims.append((s, j))
        sims.sort(reverse=True)  # по убыванию похожести
        top2 = sims[:2]
        print(f"{names[i]}:")
        for s, j in top2:
            print(f"  -> {names[j]} (similarity={s:.3f})")
        print()


if __name__ == "__main__":
    main()

