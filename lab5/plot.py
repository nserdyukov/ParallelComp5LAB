#!/usr/bin/env python3
"""
Лабораторная работа №5. Построение графиков и таблиц результатов.

Запуск: python3 plot.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
OUT = HERE / "report" / "plots"
REPORT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

DATA_SETS = ["1000x500", "2000x1000"]
PROCS = [1, 4, 9, 16]
PROGRAMS = [("matvec_2d", "MatVec 2D"), ("cg_2d", "CG 2D")]


def load_csv(ds: str) -> dict:
    data = {}
    csv_path = HERE / "data" / ds / "timings.csv"
    if not csv_path.exists():
        return data
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            p = int(r["procs"])
            prog = r["program"]
            t = float(r["t_kernel"])
            iters = int(r["iters"]) if r["iters"] else None
            ok = int(r["ok"])
            key = (prog, p)
            if key not in data:
                data[key] = {"times": [], "iters": iters, "ok": ok}
            data[key]["times"].append(t)
    # Оставляем только среднее время и сохраняем iters/ok с первого попавшегося запуска
    result = {}
    for key, val in data.items():
        # берем медиану времени (устойчивее к выбросам) или среднее
        result[key] = {
            "t": np.median(val["times"]) if val["times"] else None,
            "iters": val["iters"],  # iters обычно одинаковый
            "ok": val["ok"]
        }
    return result


def main():
    all_data = {ds: load_csv(ds) for ds in DATA_SETS}

    # --- Таблица результатов ---
    md_lines = ["# Результаты ЛР №5\n"]
    md_lines.append("| Набор | Программа | p | Итерации | Время ядра, с | Ускорение | Эффективность |\n")
    md_lines.append("|---|---|---|---|---|---|---|\n")
    for ds in DATA_SETS:
        data = all_data[ds]
        # Базовое T_seq (p=1) для каждого алгоритма
        t_seqs = {}
        for prog_key, pname in PROGRAMS:
            if (prog_key, 1) in data:
                t_seqs[prog_key] = data[(prog_key, 1)]["t"]
        for prog_key, pname in PROGRAMS:
            t_seq = t_seqs.get(prog_key, 1.0)
            for p in PROCS:
                r = data.get((prog_key, p))
                if not r or r["t"] <= 0:
                    continue
                sp = t_seq / r["t"]
                eff = sp / p
                md_lines.append(f"| {ds} | {pname} | {p} | {r['iters']} | {r['t']:.6f} | {sp:.3f} | {eff:.3f} |\n")
    (REPORT / "results.md").write_text("".join(md_lines), encoding="utf-8")
    print("Таблица результатов сохранена в report/results.md")

    # --- График 1: Ускорение ---
    fig, axes = plt.subplots(1, len(DATA_SETS), figsize=(6 * len(DATA_SETS), 5), squeeze=False)
    for ax, ds in zip(axes[0], DATA_SETS):
        data = all_data[ds]
        for prog_key, pname in PROGRAMS:
            ps = [p for p in PROCS if (prog_key, p) in data and data[(prog_key, p)]["t"] is not None]
            if ps and (prog_key, 1) in data and data[(prog_key, 1)]["t"] > 0:
                t_seq = data[(prog_key, 1)]["t"]
                sps = [t_seq / data[(prog_key, p)]["t"] for p in ps]
                ax.plot(ps, sps, "-o", label=f"{pname}", markersize=5)
        ax.plot(PROCS, PROCS, "k--", label="идеал y = p")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Speedup")
        ax.set_title(f"Набор {ds}: Ускорение")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("ЛР5: Ускорение Speedup")
    fig.tight_layout()
    fig.savefig(OUT / "speedup.png", dpi=150)

    # --- График 2: Эффективность ---
    fig, axes = plt.subplots(1, len(DATA_SETS), figsize=(6 * len(DATA_SETS), 5), squeeze=False)
    for ax, ds in zip(axes[0], DATA_SETS):
        data = all_data[ds]
        for prog_key, pname in PROGRAMS:
            ps = [p for p in PROCS if (prog_key, p) in data and data[(prog_key, p)]["t"] is not None]
            if ps and (prog_key, 1) in data and data[(prog_key, 1)]["t"] > 0:
                t_seq = data[(prog_key, 1)]["t"]
                effs = [(t_seq / data[(prog_key, p)]["t"]) / p for p in ps]
                ax.plot(ps, effs, "-o", label=f"{pname}", markersize=5)
        ax.plot(PROCS, [1.0] * len(PROCS), "k--", label="эффективность 1.0")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Efficiency")
        ax.set_title(f"Набор {ds}: Эффективность")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("ЛР5: Эффективность Efficiency")
    fig.tight_layout()
    fig.savefig(OUT / "efficiency.png", dpi=150)

    # --- График 3: Сравнение MatVec 2D vs CG 2D ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (prog_key, pname) in zip(axes, PROGRAMS):
        for ds in DATA_SETS:
            data = all_data[ds]
            t_seq_key = (prog_key, 1)
            t_seq = data[t_seq_key]["t"] if t_seq_key in data else None
            ps = [p for p in PROCS if (prog_key, p) in data and data[(prog_key, p)]["t"] is not None]
            if ps and t_seq and t_seq > 0:
                sps = [t_seq / data[(prog_key, p)]["t"] for p in ps]
                ax.plot(ps, sps, "-o", label=f"{ds}", markersize=5)
        ax.plot(PROCS, PROCS, "k--", label="идеал y = p")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Speedup")
        ax.set_title(f"{pname}: Ускорение по наборам")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle("ЛР5: Сравнение ускорения алгоритмов")
    fig.tight_layout()
    fig.savefig(OUT / "cg_comparison.png", dpi=150)

    print(f"Графики сохранены в {OUT}:")
    for f in sorted(OUT.iterdir()):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
