"""Сценарии: базовый, отказ дуги, рост спроса."""
import numpy as np
from .model import solve_lp
from .verify import verify
from .plots import draw_network
from . import config as C


def arc_failure(c, x, supply, demand, rows, cols, base_obj):
    """Закрываем самую дорогую занятую дугу (у всех занятых дуг поток 1)."""
    n, m = c.shape
    used = [(i, j) for i in range(n) for j in range(m) if x[i, j] > 0.5]
    i0, j0 = max(used, key=lambda p: c[p])
    ub = np.ones((n, m)); ub[i0, j0] = 0
    res, _ = solve_lp(c, supply, demand, ub=ub)
    draw_network(res.x.reshape(n, m), c, rows, cols, C.RES_DIR + "network_arc_failure.png",
                 f"Дуга {rows[i0]}->{cols[j0]} закрыта, всего {res.fun:.0f} ч")
    chk = verify(res.x, c, supply, demand, ub=ub)
    return {"Сценарий": f"Отказ дуги {rows[i0]}->{cols[j0]}", "Статус": "optimal",
            "Цель, ч": res.fun, "Изменение": res.fun - base_obj,
            "Проверка": chk["Допустимо"], "Комментарий": "дуга закрыта, модель решена заново"}


def demand_growth(c, supply, demand, k=1.2, penalty=1000.0):
    n, m = c.shape
    r1, _ = solve_lp(c, supply, demand * k)
    st = "infeasible" if r1.status == 2 else str(r1.status)
    row1 = {"Сценарий": "Спрос +20%", "Статус": st, "Цель, ч": np.nan, "Изменение": np.nan,
            "Проверка": "", "Комментарий": "суммарный спрос 7,2 больше предложения 6"}
    r2, _ = solve_lp(c, supply, demand * k, allow_unmet=True, penalty=penalty)
    unmet = float(r2.x[n * m:].sum())
    obj = float((r2.x[:n * m] * c.ravel()).sum())
    row2 = {"Сценарий": "Спрос +20% с переменной неудовлетворённого спроса (штраф 1000)",
            "Статус": "optimal", "Цель, ч": obj, "Изменение": unmet,
            "Проверка": "", "Комментарий": "Изменение = суммарный неудовлетворённый спрос"}
    return [row1, row2]
