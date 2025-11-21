import random

import matplotlib.pyplot as plt  # noqa: F401  # required for DrawEuGraph backend
import numpy as np

from embedding import PreTrainedEmbeddings
from graph.graphtext import TextGraph
from graph.eugraph import EuGraph
from graph.eutree import EuTree
from graph.drawgraph import DrawEuGraph


def draw_text_with_tayga(fname: str) -> None:
    """Построить и показать граф для одного текста, используя модель тайги."""
    with open(fname, encoding="utf-8") as f:
        txt = f.read()

    embeddings = PreTrainedEmbeddings.from_embeddings_file(
        "./data/model.csv",
        build_index=False,
        index_file="./indexes/index-model-csv.bin",
    )

    grtxt = TextGraph(txt)

    vectors = []
    words = grtxt.words
    norm_words = []

    for word in words:
        norm_word, v = embeddings.get_word_vector(word)
        try:
            if v.all() is not None:
                vectors.append(v)
                norm_words.append(norm_word)
        except Exception:
            # если что-то пошло не так – подставляем нулевой вектор,
            # чтобы индексы слов и векторов совпадали
            v = np.zeros((embeddings.dim,), dtype=float)
            vectors.append(v)
            norm_words.append(norm_word)

    vectors = np.array(vectors)
    if len(vectors) == 0:
        print("Не удалось получить векторы ни для одного слова текста.")
        return

    ind = random.randint(0, len(vectors) - 1)
    egr = EuGraph(vectors, grtxt.E)
    T = EuTree.CalcSpanTreeOfEuGraph(egr, ind)

    # рисуем евклидово дерево с подписями нормализованных слов
    DrawEuGraph(T, delta=0.002, color=(1, 0, 0), labels=norm_words)


def main() -> None:
    # по умолчанию используем ваш текст text100_noninform из папки 00
    fname = "./data/texts/00/text100_noninform.txt"
    draw_text_with_tayga(fname)


if __name__ == "__main__":
    main()
