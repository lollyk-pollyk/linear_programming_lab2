"""Точка входа: python main.py"""
import json
import numpy as np
import pandas as pd
from lab2pkg import config as C
from lab2pkg.data import generate_data, load_data
from lab2pkg.model import solve_lp, solve_milp, greedy
from lab2pkg.verify import verify
from lab2pkg.plots import draw_network
from lab2pkg.scenarios import arc_failure, demand_growth


def main():
    generate_data()
    df = load_data()
    c = df.values.astype(float)
    rows, cols = list(df.index), list(df.columns)
    n, m = c.shape
    supply, demand = np.ones(n), np.ones(m)

    res, tm = solve_lp(c, supply, demand)
    x = res.x.reshape(n, m)
    chk = verify(res.x, c, supply, demand)
    mres = solve_milp(c, supply, demand)
    g = greedy(c)

    pd.DataFrame([{"Бригада": rows[i], "Объект": cols[j], "Время, ч": c[i, j], "Поток": round(x[i, j])}
                  for i in range(n) for j in range(m) if x[i, j] > 0.5]
                 ).to_csv(C.RES_DIR + "solution.csv", index=False)
    pd.DataFrame([chk]).to_csv(C.RES_DIR + "verification.csv", index=False)
    pd.DataFrame({"Объект": cols, "Двойственная оценка спроса": res.eqlin.marginals}
                 ).to_csv(C.RES_DIR + "duals_objects.csv", index=False)
    pd.DataFrame({"Бригада": rows, "Двойственная оценка предложения": res.ineqlin.marginals}
                 ).to_csv(C.RES_DIR + "duals_crews.csv", index=False)
    pd.DataFrame(res.upper.marginals.reshape(n, m), index=rows, columns=cols
                 ).round(4).to_csv(C.RES_DIR + "arc_capacity_duals.csv")
    draw_network(x, c, rows, cols, C.RES_DIR + "network_base.png",
                 f"Базовый план, всего {res.fun:.0f} ч")

    scen = [{"Сценарий": "Базовый", "Статус": "optimal", "Цель, ч": res.fun, "Изменение": 0.0,
             "Проверка": chk["Допустимо"], "Комментарий": "оптимальный план"}]
    scen.append(arc_failure(c, x, supply, demand, rows, cols, res.fun))
    scen += demand_growth(c, supply, demand)
    pd.DataFrame(scen).to_csv(C.RES_DIR + "scenarios.csv", index=False)

    with open(C.RES_DIR + "solver.log", "w", encoding="utf-8") as f:
        f.write(f"LP: статус={res.status} ({res.message}) цель={res.fun} итераций={res.nit} время={tm:.4f} с\n")
        f.write(f"MILP: статус={mres.status} цель={mres.fun}\n")
        f.write(f"Жадная эвристика: цель={g}, зазор={100*(g-res.fun)/res.fun:.1f}%\n")
    print(json.dumps({"lp": res.fun, "milp": mres.fun, "greedy": g, "check": chk["Допустимо"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
