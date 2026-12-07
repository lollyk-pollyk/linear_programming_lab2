"""Генерация и загрузка данных варианта."""
import json
import numpy as np
import pandas as pd
from . import config as C


def generate_data():
    """Матрица времени бригада x объект, часы; зафиксирован seed."""
    rng = np.random.default_rng(C.SEED)
    t = rng.integers(20, 100, size=(C.SIZE, C.SIZE))
    df = pd.DataFrame(t, index=[f"B{i+1}" for i in range(C.SIZE)],
                      columns=[f"O{j+1}" for j in range(C.SIZE)])
    df.to_csv(C.DATA_DIR + "times.csv")
    with open(C.DATA_DIR + "variant.json", "w") as f:
        json.dump({"N": C.N, "Q": C.Q, "Y": C.Y, "V": C.V, "seed": C.SEED}, f)


def load_data():
    return pd.read_csv(C.DATA_DIR + "times.csv", index_col=0)
