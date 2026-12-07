"""Визуализация сети с потоками.

Чтобы подписи не пересекались, время дуги пишется не на самой дуге,
а в подписи рядом с объектом: "Bi, t ч". Дуги рисуются без подписей.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def draw_network(x, c, names_r, names_c, fname, title):
    G, pos = nx.DiGraph(), {}
    for i, r in enumerate(names_r):
        G.add_node(r); pos[r] = (0, -i)
    for j, k in enumerate(names_c):
        G.add_node(k); pos[k] = (2, -j)
    info = {}
    for i, r in enumerate(names_r):
        for j, k in enumerate(names_c):
            if x[i, j] > 0.5:
                G.add_edge(r, k)
                info[k] = f"{r}, {int(c[i, j])} ч"
    fig, ax = plt.subplots(figsize=(10, 6))
    nx.draw_networkx_nodes(G, pos, node_color="lightblue", node_size=900, ax=ax)
    nx.draw_networkx_labels(G, pos, ax=ax)
    nx.draw_networkx_edges(G, pos, arrowsize=15, width=2, node_size=900, ax=ax)
    for k, text in info.items():
        ax.text(pos[k][0] + 0.12, pos[k][1], text, va="center", ha="left", fontsize=11)
    ax.text(0, 0.7, "Бригады", ha="center", fontsize=12)
    ax.text(2, 0.7, "Объекты (бригада, время)", ha="center", fontsize=12)
    ax.set_xlim(-0.4, 3.0)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    plt.close(fig)
