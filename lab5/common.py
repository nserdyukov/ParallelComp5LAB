"""Общие функции для ЛР №5 (двумерная декомпозиция матрицы)."""
import os
import sys
from pathlib import Path

import numpy as np


def resolve_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    p = Path(__file__).resolve().parent / "data" / arg
    if p.is_dir():
        return p
    sys.exit(f"Папка с данными не найдена: {arg}")


def read_header(data_dir: Path):
    """Читает M, N из in.dat."""
    M, N = (int(v) for v in (data_dir / "in.dat").read_text().split()[:2])
    return M, N


def read_array(path: Path, count: int) -> np.ndarray:
    if path.stat().st_size == count * 8:
        return np.fromfile(path, dtype=np.float64)
    return np.fromfile(path, dtype=np.float64, sep=" ")


def read_data(data_dir: Path, M: int, N: int):
    """Возвращает A (M x N, C-order) и b (M)."""
    A = read_array(data_dir / "AData.dat", M * N).reshape(M, N)
    b = read_array(data_dir / "bData.dat", M)
    return np.ascontiguousarray(A), np.ascontiguousarray(b)


def auxiliary_arrays_determination(M: int, num: int):
    """Распределение M элементов между num процессами.
    Возвращает (rcounts, displs) — списки обычных int."""
    base, rem = divmod(M, num)
    rcounts = [base + (1 if i < rem else 0) for i in range(num)]
    displs = [sum(rcounts[:i]) for i in range(num)]
    return rcounts, displs


def is_perfect_square(numprocs: int) -> bool:
    root = int(np.sqrt(numprocs))
    return root * root == numprocs


def grid_size(numprocs: int) -> int:
    root = int(np.sqrt(numprocs))
    if root * root != numprocs:
        raise ValueError(f"numprocs={numprocs} не является полным квадратом")
    return root
