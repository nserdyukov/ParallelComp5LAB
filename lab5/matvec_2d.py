#!/usr/bin/env python3
"""
Лабораторная работа №5. Часть 1: Умножение матрицы на вектор с двумерной декомпозицией.

Запуск:
    mpiexec -n 4 python matvec_2d.py 1000x500
    mpiexec -n 9 python matvec_2d.py 2000x1000
"""
import common  # ставит OMP_NUM_THREADS=1 ДО импорта numpy

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI


def run(comm, data_dir: Path) -> None:
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    # ---- Этап 1.1: Проверка на полный квадрат ----
    if not common.is_perfect_square(numprocs):
        if rank == 0:
            print(f"ОШИБКА: Число процессов ({numprocs}) должно быть полным квадратом (1, 4, 9, 16, ...)")
        comm.Abort(1)

    num_row = num_col = int(np.sqrt(numprocs))
    grid_row = rank // num_col
    grid_col = rank % num_col

    # ---- Этап 1.2: Создание коммуникаторов для строк и столбцов ----
    comm_row = comm.Split(color=grid_row, key=rank)
    comm_col = comm.Split(color=grid_col, key=rank)

    # ---- Этап 1.3: Чтение параметров и распределение размеров блоков ----
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir)
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    rcounts_M, displs_M = common.auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = common.auxiliary_arrays_determination(N, num_col)

    local_M = rcounts_M[grid_row]
    local_N = rcounts_N[grid_col]

    # ---- Этап 1.4: Распределение блоков матрицы A и вектора b ----
    A_full = b_full = None
    if rank == 0:
        t0 = time.perf_counter()
        A_full, b_full = common.read_data(data_dir, M, N)
        t_read = time.perf_counter() - t0
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {numprocs} ({num_row}x{num_col}), чтение: {t_read:.3f} с")
    else:
        A_full = np.empty((M, N), dtype=np.float64)
        b_full = np.empty(M, dtype=np.float64)

    # Выделяем память под локальный блок матрицы A_part (local_M x local_N)
    A_part = np.empty((local_M, local_N), dtype=np.float64)

    # Распределение блоков матрицы A через временные коммуникаторы
    # Для каждого блока (i, j) в сетке создаем группу и коммуникатор
    for r in range(num_row):
        for c in range(num_col):
            # Процессы, принадлежащие этому блоку (или отправляем из 0)
            target_rank = r * num_col + c
            # Создаем временную группу для процесса 0 и целевого процесса (или раскидываем по строкам)
            # Упрощенный и надежный способ через MPI.Group:
            # Отправка из процесса 0 с помощью временного коммуникатора или последовательного Scatterv
            pass

    # Корректное распределение блока A_part с использованием временных коммуникаторов:
    # Собираем строки для каждой строки сетки, затем раскидываем по столбцам
    # Более простой и стандартный подход в mpi4py для двумерного распределения:
    if rank == 0:
        # Режем A на крупные блоки по строкам для первой колонки, затем раскидываем по строкам сетки
        # Либо через send/recv, либо через group create:
        for r in range(num_row):
            for c in range(num_col):
                dest = r * num_col + c
                sub_A = A_full[displs_M[r]:displs_M[r]+rcounts_M[r], displs_N[c]:displs_N[c]+rcounts_N[c]].copy()
                if dest == 0:
                    A_part[:] = sub_A
                else:
                    comm.Send(sub_A, dest=dest, tag=100 + dest)
    else:
        comm.Recv(A_part, source=0, tag=100 + rank)

    # Распределение вектора b (точнее x):
    # В задаче требуется умножение матрицы на вектор b (или x).
    # Для y = A @ x (или A @ b):
    # Рассылаем часть вектора x (длины N) процессам в столбцах сетки
    x_full = None
    if rank == 0:
        # Вектор x размерности N
        x_full = np.linspace(1.0, 2.0, N)
    else:
        x_full = np.empty(N, dtype=np.float64)

    # Рассылаем весь вектор x всем процессам в первой колонке, а оттуда в строки
    comm.Bcast(x_full, root=0)

    # Каждый процесс берет свою часть x_part (длины local_N)
    x_part = x_full[displs_N[grid_col]:displs_N[grid_col] + local_N].copy()

    # ---- Этап 1.5: Локальные вычисления и сбор результата ----
    t_start = MPI.Wtime()

    # Локальное умножение: (local_M x local_N) @ (local_N,) -> (local_M,)
    b_part_temp = np.dot(A_part, x_part)

    # Суммирование вдоль строк коммуникатора comm_row -> результат на процессе с grid_col == 0 в этой строке
    # (или на корневом процессе comm_row, например rank 0 в comm_row, что соответствует grid_col == 0)
    b_part = np.empty(local_M, dtype=np.float64)
    comm_row.Reduce([b_part_temp, MPI.DOUBLE], [b_part, MPI.DOUBLE] if grid_col == 0 else None,
                    op=MPI.SUM, root=0)

    # Сбор итогового вектора y на процессе 0 через comm_col (или сбор со всех корневых процессов строк)
    y_full = None
    if rank == 0:
        y_full = np.empty(M, dtype=np.float64)

    # Процессы с grid_col == 0 собирают свои b_part в y_full на процессе 0 (который имеет rank 0 в comm_col)
    if grid_col == 0:
        # Используем comm_col для Gatherv
        # Корневой процесс comm_col (grid_row == r, grid_col == 0) отправляет b_part на процесс 0
        recv_counts = rcounts_M if rank == 0 else None
        recv_displs = displs_M if rank == 0 else None
        comm_col.Gatherv([b_part, MPI.DOUBLE], [y_full, recv_counts, recv_displs, MPI.DOUBLE] if rank == 0 else None, root=0)

    t_end = MPI.Wtime()
    t_kernel = t_end - t_start

    # ---- Вывод и верификация (процесс 0) ----
    if rank != 0:
        return

    # Последовательная проверка
    y_seq = A_full @ x_full
    ok = np.allclose(y_full, y_seq, rtol=1e-6, atol=1e-8)
    max_diff = float(np.max(np.abs(y_full - y_seq))) if M > 0 else 0.0

    print(f"Двумерная декомпозиция ({num_row}x{num_col}): время ядра = {t_kernel:.6f} с")
    print(f"Сверка с последовательным: {'OK' if ok else 'ОШИБКА'}, max |diff| = {max_diff:.3e}")

    np.savetxt(data_dir / "Results_matvec_2d.dat", y_full, fmt="%.15e")
    csv_path = data_dir / "timings.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file: w.writerow(["program", "procs", "M", "N", "t_kernel", "iters", "ok"])
        w.writerow(["matvec_2d", numprocs, M, N, f"{t_kernel:.9f}", "", int(ok)])

    info = {
        "M": M, "N": N, "numprocs": numprocs, "grid": f"{num_row}x{num_col}",
        "t_kernel": t_kernel, "max_diff": max_diff, "ok": ok
    }
    (data_dir / "Time_matvec_2d.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description="MPI: Умножение матрицы на вектор с двумерной декомпозицией")
    parser.add_argument("data_dir", help="папка с данными или имя набора, например 1000x500")
    args = parser.parse_args()

    try:
        data_dir = common.resolve_dir(args.data_dir)
        run(comm, data_dir)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()
