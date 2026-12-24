import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

SEED = 1234

COLORS = {"0": "tab:blue", "1": "tab:red", "+1": "tab:green"}
LABELS_2Q = {"0": r"$|00\rangle$", "1": r"$|11\rangle$", "+1": r"$|+\rangle$"}

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.linestyle": "--",
                     "grid.alpha": 0.5, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})


def save_json(name, obj):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=2)


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("figura:", os.path.join("figures", name))
