"""Построение и решение ЛП-модели потока (HiGHS через scipy)."""
import time
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds


def solve_lp(c, supply, demand, ub=None, allow_unmet=False, penalty=1000.0):
    """Переменные x[i,j] (n*m); при allow_unmet добавляются unmet[j] со штрафом.
    Бригады: сумма по j <= supply[i]. Объекты: сумма по i (+ unmet) = demand[j]."""
    n, m = c.shape
    nv = n * m + (m if allow_unmet else 0)
    cost = c.ravel().astype(float)
    if allow_unmet:
        cost = np.concatenate([cost, np.full(m, penalty)])
    A_eq, A_ub = [], []
    for j in range(m):
        row = np.zeros(nv)
        row[j:n * m:m] = 1
        if allow_unmet:
            row[n * m + j] = 1
        A_eq.append(row)
    for i in range(n):
        row = np.zeros(nv)
        row[i * m:(i + 1) * m] = 1
        A_ub.append(row)
    ubs = np.ones(n * m) if ub is None else ub.ravel().astype(float)
    if allow_unmet:
        ubs = np.concatenate([ubs, np.full(m, np.inf)])
    t0 = time.time()
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=supply, A_eq=np.array(A_eq),
                  b_eq=demand, bounds=list(zip(np.zeros(nv), ubs)), method="highs")
    return res, time.time() - t0


def solve_milp(c, supply, demand):
    """Целочисленная проверка той же модели."""
    n, m = c.shape
    return milp(c.ravel(), integrality=np.ones(n * m), bounds=Bounds(0, 1),
                constraints=[LinearConstraint(np.kron(np.eye(n), np.ones(m)), -np.inf, supply),
                             LinearConstraint(np.kron(np.ones(n), np.eye(m)), demand, demand)])


def greedy(c):
    """Жадная эвристика: самая дешёвая доступная пара."""
    n, m = c.shape
    used_r, used_c, total = set(), set(), 0.0
    for v, i, j in sorted((c[i, j], i, j) for i in range(n) for j in range(m)):
        if i not in used_r and j not in used_c:
            used_r.add(i); used_c.add(j); total += v
    return total
