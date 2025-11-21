import sys
from typing import Tuple

from semantic_graph import (
    build_semantic_graph,
    load_default_embeddings,
)


def load_text(fname: str) -> str:
    with open(fname, encoding="utf-8") as f:
        return f.read()


def summarize_diff(stats) -> None:
    only_1 = stats["only_1"]
    only_2 = stats["only_2"]
    changed = stats["changed"]

    print(f"Рёбер только в первом графе: {len(only_1)}")
    print(f"Рёбер только во втором графе: {len(only_2)}")
    print(f"Общих рёбер с изменившимся весом: {len(changed)}")
    print()

    def _head(d: dict, title: str, limit: int = 10) -> None:
        if not d:
            print(f"{title}: нет")
            return
        print(title + ":")
        for i, (k, v) in enumerate(d.items()):
            if i >= limit:
                print("  ...")
                break
            print(f"  {k}: {v}")
        print()

    _head(only_1, "Примеры рёбер только в первом графе")
    _head(only_2, "Примеры рёбер только во втором графе")
    _head(changed, "Примеры рёбер с изменившимся весом")


def main(argv: Tuple[str, ...] = None) -> None:
    if argv is None:
        argv = tuple(sys.argv[1:])

    if len(argv) != 2:
        print("Использование: python semantic_demo_diff.py file1.txt file2.txt")
        return

    f1, f2 = argv

    txt1 = load_text(f1)
    txt2 = load_text(f2)

    emb = load_default_embeddings(build_index=False)

    gr1, egr1, words1 = build_semantic_graph(txt1, emb)
    gr2, egr2, words2 = build_semantic_graph(txt2, emb)

    from semantic_graph import compare_graphs_by_words

    stats = compare_graphs_by_words(words1, gr1.W, words2, gr2.W)
    summarize_diff(stats)


if __name__ == "__main__":
    main()

