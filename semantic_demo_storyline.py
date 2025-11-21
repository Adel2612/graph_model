import os
from typing import List, Tuple

import numpy as np

from semantic_graph import (
    FEATURE_NAMES,
    feature_vector_from_text,
    load_default_embeddings,
)


def split_into_paragraphs(text: str) -> List[str]:
    """Очень простое разбиение по пустым строкам."""
    parts = [p.strip() for p in text.split("\n\n")]
    return [p for p in parts if p]


def load_text(fname: str) -> str:
    with open(fname, encoding="utf-8") as f:
        return f.read()


def main() -> None:
    """Demo: 'траектория сюжета' как последовательность графовых признаков."""
    # по умолчанию используем один конкретный текст
    fname = "./data/texts/00/text100_noninform.txt"
    if not os.path.exists(fname):
        print(f"Файл {fname} не найден")
        return

    txt = load_text(fname)
    paragraphs = split_into_paragraphs(txt)

    emb = load_default_embeddings(build_index=False)

    traj: List[Tuple[np.ndarray, dict]] = []
    for i, p in enumerate(paragraphs):
        v, feats = feature_vector_from_text(p, emb)
        traj.append((v, feats))

    print(f"Текст разбит на {len(paragraphs)} абзацев.\n")

    for i, (_, feats) in enumerate(traj):
        print(f"Абзац {i}:")
        for name in FEATURE_NAMES:
            print(f"  {name}: {feats[name]:.4f}")
        print()


if __name__ == "__main__":
    main()

