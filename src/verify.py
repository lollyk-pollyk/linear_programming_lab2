"""Независимая проверка решения на NumPy (без объекта солвера)."""
import numpy as np
from . import config as C


def verify(x, c, supply, demand, ub=None):
    n, m = c.shape
    x = np.asarray(x)[:n * m].reshape(n, m)
    ubm = np.ones((n, m)) if ub is None else ub
    r = {
        "Нарушение ограничений по бригадам": float(max(0, (x.sum(1) - supply).max())),
        "Нарушение баланса по объектам": float(np.abs(x.sum(0) - demand).max()),
        "Минимальный поток": float(x.min()),
        "Нарушение пропускной способности": float(max(0, (x - ubm).max())),
        "Пересчитанная цель, ч": float((x * c).sum()),
        "Отклонение от целого": float(np.abs(x - np.round(x)).max()),
    }
    r["Допустимо"] = bool(r["Нарушение ограничений по бригадам"] <= C.TOL
                          and r["Нарушение баланса по объектам"] <= C.TOL
                          and r["Минимальный поток"] >= -C.TOL
                          and r["Нарушение пропускной способности"] <= C.TOL)
    return r
