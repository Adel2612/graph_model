import os
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from semantic_graph import (
    FEATURE_NAMES,
    feature_vector_from_text,
    load_default_embeddings,
)


def load_texts_from_folder(path: str) -> List[Tuple[str, str]]:
    """Return list of (fname, text) for all files in folder."""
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
    """Small demo: классификация информ / неинформ по графовым признакам."""
    base0 = "./data/texts/0"
    base1 = "./data/texts/1"

    emb = load_default_embeddings(build_index=False)

    data = []
    labels = []
    filenames = []

    for fname, txt in load_texts_from_folder(base0):
        v, _ = feature_vector_from_text(txt, emb)
        data.append(v)
        labels.append(0)
        filenames.append(("0", fname))

    for fname, txt in load_texts_from_folder(base1):
        v, _ = feature_vector_from_text(txt, emb)
        data.append(v)
        labels.append(1)
        filenames.append(("1", fname))

    X = np.vstack(data)
    y = np.array(labels, dtype=int)

    # простое разбиение: первые 80% на обучение, остальные на тест
    n = len(y)
    n_train = int(0.8 * n)

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_test = X[n_train:]
    y_test = y[n_train:]

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("Признаки:", FEATURE_NAMES)
    print()
    print("Отчёт по качеству классификации (классы 0=noninform, 1=inform):")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()

