import os
from typing import Dict, List

import numpy as np
import streamlit as st
from pyvis.network import Network
from streamlit.components.v1 import html

from semantic_graph import (
    align_units_by_embeddings,
    analyze_text_units,
    build_semantic_graph,
    cosine_similarity,
    load_default_embeddings,
)
from graph_similarity import (
    similarity_level1,
    similarity_level2,
    similarity_level3,
    similarity_level4,
    normalized_laplacian_eigenvalues,
    build_sentence_graph_from_text,
)


@st.cache_resource
def get_embeddings():
    return load_default_embeddings(build_index=False)


def infer_node_color(label: str) -> str:
    """Simple coloring by entity type suffix."""
    if label.endswith("_PER"):
        return "#d62728"  # red
    if label.endswith("_ORG"):
        return "#2ca02c"  # green
    if label.endswith("_LOC"):
        return "#1f77b4"  # blue
    return "#7f7f7f"  # gray


def build_pyvis_network(units: List[str], W: np.ndarray, max_nodes: int) -> str:
    n = len(units)
    if n == 0:
        return "<p>Граф пуст.</p>"

    degrees = (W > 0).sum(axis=1)
    order = np.argsort(degrees)[::-1]
    keep = order[: min(max_nodes, n)]

    net = Network(
        height="700px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#000000",
        directed=False,
    )

    for i in keep:
        idx = int(i)
        label = units[idx]
        color = infer_node_color(label)
        net.add_node(idx, label=label, color=color)

    for i in keep:
        for j in keep:
            if j <= i:
                continue
            w = float(W[int(i), int(j)])
            if w <= 0:
                continue
            net.add_edge(int(i), int(j), value=w, title=f"weight={w:.3f}")

    net.toggle_physics(True)
    net.show_buttons(filter_=["physics"])
    return net.generate_html()


def classify_units_for_diff(
    text_a: str,
    text_b: str,
    emb,
    window_size: int,
    min_cooccurrence: int,
    min_cosine: float,
    same_threshold: float,
) -> Dict[str, Dict[str, str]]:
    """Return mapping unit -> class for A and B: same / shifted / only.

    1) выравниваем единицы A и B в концепты по эмбеддингам,
    2) сравниваем структурные соседства концептов в двух графах.
    """
    info_a = analyze_text_units(
        text_a,
        emb,
        window_size=window_size,
        min_cooccurrence=min_cooccurrence,
        min_cosine=min_cosine,
    )
    info_b = analyze_text_units(
        text_b,
        emb,
        window_size=window_size,
        min_cooccurrence=min_cooccurrence,
        min_cosine=min_cosine,
    )

    units_a = info_a["units"]
    units_b = info_b["units"]
    W_a = info_a["W"]
    W_b = info_b["W"]
    vectors_a = info_a["vectors"]
    vectors_b = info_b["vectors"]

    # 1. Выравнивание узлов A и B в концепты по эмбеддингам
    align = align_units_by_embeddings(
        units_a,
        vectors_a,
        units_b,
        vectors_b,
        sim_threshold=same_threshold,
    )
    concepts = align["concepts"]
    a_to_concept = align["a_to_concept"]
    b_to_concept = align["b_to_concept"]
    C = len(concepts)

    # 2. Строим матрицы смежности в пространстве концептов
    Wc_a = np.zeros((C, C), dtype=float)
    Wc_b = np.zeros((C, C), dtype=float)

    # из A
    for i_a, c_i in a_to_concept.items():
        for j_a, c_j in a_to_concept.items():
            if j_a <= i_a:
                continue
            w = float(W_a[i_a, j_a])
            if w <= 0:
                continue
            Wc_a[c_i, c_j] += w
            Wc_a[c_j, c_i] += w

    # из B
    for i_b, c_i in b_to_concept.items():
        for j_b, c_j in b_to_concept.items():
            if j_b <= i_b:
                continue
            w = float(W_b[i_b, j_b])
            if w <= 0:
                continue
            Wc_b[c_i, c_j] += w
            Wc_b[c_j, c_i] += w

    classes_a: Dict[str, str] = {}
    classes_b: Dict[str, str] = {}

    # 3. Для концептов, присутствующих в обоих текстах, сравниваем структуру соседей
    for c_idx, c in enumerate(concepts):
        i_a = c["a"]
        i_b = c["b"]
        if i_a is not None and i_b is not None:
            row_a = Wc_a[c_idx]
            row_b = Wc_b[c_idx]
            if np.allclose(row_a, 0) and np.allclose(row_b, 0):
                sim = 1.0
            else:
                sim = cosine_similarity(row_a, row_b)
            cls = "same" if sim >= same_threshold else "shifted"
            label_a = units_a[i_a]
            label_b = units_b[i_b]
            classes_a[label_a] = cls
            classes_b[label_b] = cls

    # 4. Концепты только в одном тексте
    for c_idx, c in enumerate(concepts):
        i_a = c["a"]
        i_b = c["b"]
        if i_a is not None and i_b is None:
            label_a = units_a[i_a]
            classes_a.setdefault(label_a, "only")
        if i_b is not None and i_a is None:
            label_b = units_b[i_b]
            classes_b.setdefault(label_b, "only")

    return {
        "A": classes_a,
        "B": classes_b,
        "info_a": info_a,
        "info_b": info_b,
        "concepts": concepts,
    }


def highlight_text(
    text: str,
    unit_classes: Dict[str, str],
    unit_components: Dict[str, List[str]],
) -> str:
    """Return HTML with spans highlighting units by class."""
    # Build list of (phrase, class)
    phrases = []
    for unit, cls in unit_classes.items():
        comps = unit_components.get(unit, [])
        if not comps:
            continue
        phrase = " ".join(comps)
        phrases.append((phrase, cls))

    # sort by length to highlight longer phrases first
    phrases = sorted(phrases, key=lambda x: len(x[0]), reverse=True)

    spans = []
    taken = [False] * (len(text) + 1)

    for phrase, cls in phrases:
        start = 0
        while True:
            idx = text.find(phrase, start)
            if idx == -1:
                break
            end = idx + len(phrase)
            # skip overlaps
            if any(taken[idx:end]):
                start = idx + 1
                continue
            spans.append((idx, end, cls))
            for k in range(idx, end):
                taken[k] = True
            start = end

    if not spans:
        return text

    spans.sort(key=lambda x: x[0])

    colors = {
        "same": "#d4f8d4",     # light green
        "shifted": "#fff4b3",  # light yellow
        "only": "#ffd6d6",     # light red
    }

    parts = []
    last = 0
    for start, end, cls in spans:
        if start > last:
            parts.append(text[last:start])
        color = colors.get(cls, "#e0e0e0")
        frag = text[start:end]
        parts.append(f'<span style="background-color:{color}">{frag}</span>')
        last = end
    if last < len(text):
        parts.append(text[last:])

    return "".join(parts)


def main():
    st.set_page_config(page_title="Семантический граф текста", layout="wide")
    st.title("Семантический граф текста (Tayga / model.csv + Natasha)")

    tab_graph, tab_diff, tab_sim = st.tabs(
        ["Один текст: граф", "Два текста: сравнение и подсветка", "Graph similarity (levels 1-4)"]
    )

    with tab_graph:
        default_text = ""
        sample_path = "./data/texts/00/text100_noninform.txt"
        if os.path.exists(sample_path):
            try:
                with open(sample_path, encoding="utf-8") as f:
                    default_text = f.read()
            except Exception:
                default_text = ""

        text = st.text_area(
            "Введите текст (или используйте пример из корпуса):",
            value=default_text,
            height=260,
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            window_size = st.slider("Размер окна", 1, 5, 2)
        with col2:
            min_cooccurrence = st.slider("Мин. ко-частота", 1, 5, 1)
        with col3:
            min_cosine = st.slider(
                "Мин. косинусная похожесть",
                0.0,
                1.0,
                0.1,
                0.05,
            )
        with col4:
            max_nodes = st.slider("Макс. узлов на графе", 10, 200, 80)

        if st.button("Построить граф"):
            text_stripped = (text or "").strip()
            if not text_stripped:
                st.warning("Сначала введите текст.")
                return

            with st.spinner("Строим граф и считаем эмбеддинги..."):
                emb = get_embeddings()
                gr, egr, units = build_semantic_graph(
                    text_stripped,
                    emb,
                    window_size=window_size,
                    min_cooccurrence=min_cooccurrence,
                    min_cosine=min_cosine,
                )

            st.subheader("Статистика графа")
            n = len(units)
            m = len(gr.E)
            st.write(f"Вершин: {n}, рёбер: {m}")

            if n == 0 or m == 0:
                st.info(
                    "Получился пустой граф (слишком жёсткие пороги или очень короткий текст)."
                )
                return

            W = np.array(gr.W, dtype=float)
            graph_html = build_pyvis_network(units, W, max_nodes=max_nodes)
            html(graph_html, height=720, scrolling=True)

    with tab_diff:
        st.markdown("### Сравнение двух текстов и подсветка отличий")

        default_a = ""
        default_b = ""
        path_a = "./data/texts/00/text100_noninform.txt"
        path_b = "./data/texts/00/text1025_noninform.txt"
        try:
            if os.path.exists(path_a):
                with open(path_a, encoding="utf-8") as f:
                    default_a = f.read()
        except Exception:
            default_a = ""
        try:
            if os.path.exists(path_b):
                with open(path_b, encoding="utf-8") as f:
                    default_b = f.read()
        except Exception:
            default_b = ""

        col_a, col_b = st.columns(2)
        with col_a:
            text_a = st.text_area(
                "Текст A",
                value=default_a,
                height=260,
            )
        with col_b:
            text_b = st.text_area(
                "Текст B",
                value=default_b,
                height=260,
            )

        col1, col2, col3 = st.columns(3)
        with col1:
            window_size_d = st.slider("Размер окна (сравнение)", 1, 5, 2)
        with col2:
            min_cooccurrence_d = st.slider("Мин. ко-частота (сравнение)", 1, 5, 1)
        with col3:
            same_threshold = st.slider(
                "Порог 'похожего концепта/структуры'",
                0.0,
                1.0,
                0.7,
                0.05,
            )

        if st.button("Сравнить тексты"):
            ta = (text_a or "").strip()
            tb = (text_b or "").strip()
            if not ta or not tb:
                st.warning("Нужно ввести оба текста.")
                return

            with st.spinner("Строим графы, выравниваем концепты и сравниваем..."):
                emb = get_embeddings()
                result = classify_units_for_diff(
                    ta,
                    tb,
                    emb,
                    window_size=window_size_d,
                    min_cooccurrence=min_cooccurrence_d,
                    min_cosine=0.0,
                    same_threshold=same_threshold,
                )

            classes_a = result["A"]
            classes_b = result["B"]
            info_a = result["info_a"]
            info_b = result["info_b"]
            concepts = result["concepts"]

            st.markdown(
                "- Зелёный фон: общие концепты с похожей ролью в графе\n"
                "- Жёлтый фон: общие концепты, но их графовое окружение сильно отличается\n"
                "- Красный фон: концепты, присутствующие только в этом тексте"
            )

            # Покажем, какие концепты как выровнялись
            with st.expander("Пары выровненных концептов (A ↔ B)"):
                lines = []
                for c in concepts:
                    la = c["label_a"]
                    lb = c["label_b"]
                    sim = c["sim"]
                    if la is not None and lb is not None:
                        lines.append(f"- {la} ↔ {lb} (sim={sim:.3f})")
                if not lines:
                    st.write("Нет общих концептов.")
                else:
                    st.markdown("\n".join(lines))

            col_ha, col_hb = st.columns(2)
            with col_ha:
                st.markdown("**Текст A с подсветкой**")
                html_a = highlight_text(ta, classes_a, info_a["unit_components"])
                st.markdown(html_a, unsafe_allow_html=True)
            with col_hb:
                st.markdown("**Текст B с подсветкой**")
                html_b = highlight_text(tb, classes_b, info_b["unit_components"])
                st.markdown(html_b, unsafe_allow_html=True)

    with tab_sim:
        st.markdown("### Graph similarity: levels 1–4")

        default_a = ""
        default_b = ""
        path_a = "./data/texts/00/text100_noninform.txt"
        path_b = "./data/texts/00/text1025_noninform.txt"
        try:
            if os.path.exists(path_a):
                with open(path_a, encoding="utf-8") as f:
                    default_a = f.read()
        except Exception:
            default_a = ""
        try:
            if os.path.exists(path_b):
                with open(path_b, encoding="utf-8") as f:
                    default_b = f.read()
        except Exception:
            default_b = ""

        col_a, col_b = st.columns(2)
        with col_a:
            text_a_sim = st.text_area(
                "Текст A (для сравнения)",
                value=default_a,
                height=260,
            )
        with col_b:
            text_b_sim = st.text_area(
                "Текст B (для сравнения)",
                value=default_b,
                height=260,
            )

        graph_mode = st.radio(
            "Тип графа",
            ["Граф совместных появлений слов", "Граф сходства предложений"],
            index=0,
        )

        if graph_mode == "Граф совместных появлений слов":
            col1, col2, col3 = st.columns(3)
            with col1:
                window_size_s = st.slider("Окно совместных появлений", 1, 5, 2)
            with col2:
                min_cooccurrence_s = st.slider("Мин. совместных появлений", 1, 5, 1)
            with col3:
                min_cosine_s = st.slider(
                    "Мин. косинусное сходство",
                    0.0,
                    1.0,
                    0.1,
                    0.05,
                )
            sim_threshold_sent = None
        else:
            window_size_s = None
            min_cooccurrence_s = None
            min_cosine_s = None
            sim_threshold_sent = st.slider(
                "Порог сходства предложений",
                0.0,
                1.0,
                0.5,
                0.05,
            )

        k_eigs = st.slider(
            "Число собственных значений Лапласиана",
            3,
            20,
            10,
        )

        if st.button("Посчитать сходство графов", key="btn_graph_similarity"):
            ta = (text_a_sim or "").strip()
            tb = (text_b_sim or "").strip()
            if not ta or not tb:
                st.warning("Пожалуйста, введите оба текста для сравнения.")
                return

            with st.spinner("Строим графы и считаем метрики сходства..."):
                emb = get_embeddings()
                if graph_mode == "Граф совместных появлений слов":
                    info_a = analyze_text_units(
                        ta,
                        emb,
                        window_size=window_size_s,
                        min_cooccurrence=min_cooccurrence_s,
                        min_cosine=min_cosine_s,
                    )
                    info_b = analyze_text_units(
                        tb,
                        emb,
                        window_size=window_size_s,
                        min_cooccurrence=min_cooccurrence_s,
                        min_cosine=min_cosine_s,
                    )
                    units_a = info_a["units"]
                    W_a = info_a["W"]
                    units_b = info_b["units"]
                    W_b = info_b["W"]
                else:
                    units_a, W_a = build_sentence_graph_from_text(
                        ta,
                        sim_threshold=sim_threshold_sent,
                        emb=emb,
                    )
                    units_b, W_b = build_sentence_graph_from_text(
                        tb,
                        sim_threshold=sim_threshold_sent,
                        emb=emb,
                    )

                level1 = similarity_level1(units_a, W_a, units_b, W_b)
                level2 = similarity_level2(units_a, W_a, units_b, W_b)
                level3 = similarity_level3(units_a, W_a, units_b, W_b)
                level4 = similarity_level4(units_a, W_a, units_b, W_b)

                eigs_a = normalized_laplacian_eigenvalues(units_a, W_a, k=k_eigs).tolist()
                eigs_b = normalized_laplacian_eigenvalues(units_b, W_b, k=k_eigs).tolist()

            # Узлы / рёбра, которые совпадают и отличаются
            nodes_a = set(units_a)
            nodes_b = set(units_b)
            common_nodes = sorted(nodes_a & nodes_b)
            only_a_nodes = sorted(nodes_a - nodes_b)
            only_b_nodes = sorted(nodes_b - nodes_a)

            def _edges_from(units_list, W_mat):
                edges = set()
                n_loc = len(units_list)
                for i_loc in range(n_loc):
                    for j_loc in range(i_loc + 1, n_loc):
                        if float(W_mat[i_loc, j_loc]) != 0.0:
                            edges.add((units_list[i_loc], units_list[j_loc]))
                return edges

            edges_a = _edges_from(units_a, W_a)
            edges_b = _edges_from(units_b, W_b)
            common_edges = edges_a & edges_b
            only_a_edges = edges_a - edges_b
            only_b_edges = edges_b - edges_a

            st.subheader("Уровень 1: словарь и рёбра")
            st.write(
                {
                    "Жаккар по узлам": level1["jaccard_nodes"],
                    "Жаккар по рёбрам": level1["jaccard_edges"],
                    "Косинус между матрицами смежности": level1["adjacency_cosine"],
                }
            )

            with st.expander("Подробнее про узлы и рёбра (пересечение и отличия):"):
                st.markdown(
                    f"- Узлы в обоих графах: {len(common_nodes)}\n"
                    f"- Узлы только в графе A: {len(only_a_nodes)}\n"
                    f"- Узлы только в графе B: {len(only_b_nodes)}"
                )

                def _preview_list(items, title, max_items=30):
                    items = list(items)
                    items.sort()
                    total = len(items)
                    shown = items[:max_items]
                    if not shown:
                        st.write(f"{title}: (пусто)")
                        return
                    st.write(f"{title} (показано {min(total, max_items)} из {total}):")
                    st.write(shown)

                _preview_list(common_nodes, "Узлы в обоих графах")
                _preview_list(only_a_nodes, "Узлы только в графе A")
                _preview_list(only_b_nodes, "Узлы только в графе B")

                st.markdown(
                    f"- Рёбра в обоих графах: {len(common_edges)}\n"
                    f"- Рёбра только в графе A: {len(only_a_edges)}\n"
                    f"- Рёбра только в графе B: {len(only_b_edges)}"
                )

                def _format_edges(edges_set, max_items=30):
                    edges_list = list(edges_set)
                    edges_list.sort()
                    total = len(edges_list)
                    shown = edges_list[:max_items]
                    lines = [f"{u} — {v}" for (u, v) in shown]
                    if total > max_items:
                        lines.append(f"... и ещё {total - max_items} пар")
                    return lines, total

                for title, edges_set in [
                    ("Рёбра в обоих графах", common_edges),
                    ("Рёбра только в графе A", only_a_edges),
                    ("Рёбра только в графе B", only_b_edges),
                ]:
                    lines, total = _format_edges(edges_set)
                    if not lines:
                        st.write(f"{title}: (нет)")
                    else:
                        st.write(f"{title} (показано из {total}):")
                        st.markdown("\n".join(f"- {ln}" for ln in lines))

            st.subheader("Уровень 2: структурные признаки")
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                st.markdown("**Признаки графа 1**")
                st.write(level2["features_1"])
            with col_f2:
                st.markdown("**Признаки графа 2**")
                st.write(level2["features_2"])
            st.markdown(f"Косинусное сходство векторов признаков: {level2['cosine']:.3f}")

            st.subheader("Уровень 3: расстояния редактирования и спектра")
            st.write(level3)

            st.subheader("Уровень 4: ядро по кратчайшим путям")
            st.write(level4)

            st.subheader("Спектр нормированного лапласиана")
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                st.markdown("**Собственные значения графа 1**")
                st.write(eigs_a)
            with col_e2:
                st.markdown("**Собственные значения графа 2**")
                st.write(eigs_b)


if __name__ == "__main__":
    main()
