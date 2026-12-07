#!/usr/bin/env python3
"""
Лабораторная работа №5. Часть 2: Метод сопряжённых градиентов с двумерной декомпозицией.

Запуск:
    mpiexec -n 4 python cg_2d.py 1000x500
    mpiexec -n 9 python cg_2d.py 2000x1000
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


def auxiliary_arrays_determination(M, num):
    base, rem = divmod(M, num)
    rcounts = [base + (1 if i < rem else 0) for i in range(num)]
    displs = [sum(rcounts[:i]) for i in range(num)]
    return rcounts, displs


def matvec_2d(comm_row, comm_col, A_part, x_part, local_M, grid_row, grid_col):
    """Вычисляет y = A @ x с двумерной декомпозицией.
    Результат y_part распределен по процессам в первом столбце сетки (grid_col == 0)."""
    # 1. Локальное умножение
    y_part_temp = np.dot(A_part, x_part)
    # 2. Суммирование вдоль строк -> результат на grid_col == 0
    y_part = np.empty(local_M, dtype=np.float64)
    comm_row.Reduce([y_part_temp, MPI.DOUBLE], [y_part, MPI.DOUBLE] if grid_col == 0 else None,
                    op=MPI.SUM, root=0)
    return y_part


def matvec_trans_2d(comm_row, comm_col, A_part, y_part, local_N, grid_row, grid_col):
    """Вычисляет x = A.T @ y с двумерной декомпозицией.
    Вход y_part должен быть на процессах в первом столбце сетки (grid_col == 0).
    Результат x_part распределен по процессам в первой строке сетки (grid_row == 0)."""
    # 1. Рассылка y_part вдоль строк
    y_full_row = np.empty(A_part.shape[0], dtype=np.float64)
    if grid_col == 0:
        y_full_row[:] = y_part
    comm_row.Bcast([y_full_row, MPI.DOUBLE], root=0)
    # 2. Локальное умножение A.T @ y
    x_part_temp = np.dot(A_part.T, y_full_row)
    # 3. Суммирование вдоль столбцов -> результат на grid_row == 0
    x_part = np.empty(local_N, dtype=np.float64)
    comm_col.Reduce([x_part_temp, MPI.DOUBLE], [x_part, MPI.DOUBLE] if grid_row == 0 else None,
                    op=MPI.SUM, root=0)
    return x_part


def run(comm, data_dir: Path, max_iter: int, tol: float, alpha_reg: float) -> None:
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if not common.is_perfect_square(numprocs):
        if rank == 0:
            print(f"ОШИБКА: Число процессов ({numprocs}) должно быть полным квадратом")
        comm.Abort(1)

    num_row = num_col = int(np.sqrt(numprocs))
    grid_row = rank // num_col
    grid_col = rank % num_col

    comm_row = comm.Split(color=grid_row, key=rank)
    comm_col = comm.Split(color=grid_col, key=rank)

    # ---- Чтение и распределение ----
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir)
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)

    local_M = rcounts_M[grid_row]
    local_N = rcounts_N[grid_col]

    A_full = b_full = None
    if rank == 0:
        t0 = time.perf_counter()
        A_full, b_full = common.read_data(data_dir, M, N)
        t_read = time.perf_counter() - t0
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {numprocs} ({num_row}x{num_col})")
    else:
        t_read = 0.0

    # Распределение матрицы A (блоки)
    A_part = np.empty((local_M, local_N), dtype=np.float64)
    if rank == 0:
        for r in range(num_row):
            for c in range(num_col):
                dest = r * num_col + c
                sub_A = A_full[displs_M[r]:displs_M[r]+rcounts_M[r], displs_N[c]:displs_N[c]+rcounts_N[c]].copy()
                if dest == 0: A_part[:] = sub_A
                else: comm.Send(sub_A, dest=dest, tag=100+dest)
    else:
        comm.Recv(A_part, source=0, tag=100+rank)

    # Распределение b (только в первый столбец сетки)
    b_part = np.empty(local_M, dtype=np.float64)
    if grid_col == 0:
        if rank == 0:
            for r in range(num_row):
                dest = r * num_col
                sub_b = b_full[displs_M[r]:displs_M[r]+rcounts_M[r]].copy()
                if dest == 0: b_part[:] = sub_b
                else: comm.Send(sub_b, dest=dest, tag=200+dest)
        else:
            comm.Recv(b_part, source=0, tag=200+rank)

    # ---- Инициализация CG ----
    # x_part в первой строке сетки (grid_row == 0)
    x_part = np.zeros(local_N, dtype=np.float64) if grid_row == 0 else None

    # r = A.T @ b (x=0) -> результат в первой строке сетки
    r_part = matvec_trans_2d(comm_row, comm_col, A_part, b_part, local_N, grid_row, grid_col)
    p_part = r_part.copy() if grid_row == 0 else None

    # Скалярное произведение (r, r)
    r_norm_sq_local = np.dot(r_part, r_part) if grid_row == 0 else 0.0
    r_norm_sq = comm.allreduce(r_norm_sq_local, op=MPI.SUM)

    iters = 0
    converged = False
    t_start = MPI.Wtime()

    if r_norm_sq > tol * tol:
        for it in range(max_iter):
            iters = it + 1

            # 1. q = A.T A p
            # Сначала p_part (в первой строке) рассылаем по столбцам
            p_full_col = np.empty(local_N, dtype=np.float64)
            if grid_row == 0:
                p_full_col[:] = p_part
            comm_col.Bcast([p_full_col, MPI.DOUBLE], root=0)

            # y = A @ p -> результат в первом столбце
            y_part = matvec_2d(comm_row, comm_col, A_part, p_full_col, local_M, grid_row, grid_col)

            # q = A.T @ y -> результат в первой строке
            q_part = matvec_trans_2d(comm_row, comm_col, A_part, y_part, local_N, grid_row, grid_col)

            if alpha_reg > 0.0 and grid_row == 0:
                q_part += alpha_reg * p_part

            # 2. alpha = (r, r) / (p, q)
            pq_local = np.dot(p_part, q_part) if grid_row == 0 else 0.0
            pq = comm.allreduce(pq_local, op=MPI.SUM)

            alpha = r_norm_sq / pq

            # 3. x = x + alpha * p, r = r - alpha * q
            if grid_row == 0:
                x_part += alpha * p_part
                r_part -= alpha * q_part

            # 4. beta = (r_new, r_new) / (r, r)
            r_norm_sq_new_local = np.dot(r_part, r_part) if grid_row == 0 else 0.0
            r_norm_sq_new = comm.allreduce(r_norm_sq_new_local, op=MPI.SUM)

            if np.sqrt(r_norm_sq_new) < tol:
                r_norm_sq = r_norm_sq_new
                converged = True
                break

            beta = r_norm_sq_new / r_norm_sq
            if grid_row == 0:
                p_part = r_part + beta * p_part
            r_norm_sq = r_norm_sq_new

    t_end = MPI.Wtime()
    t_kernel = t_end - t_start

    # Сбор x на процессе 0
    x_full = None
    if rank == 0: x_full = np.empty(N, dtype=np.float64)
    if grid_row == 0:
        comm_row.Gatherv([x_part, MPI.DOUBLE], [x_full, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None, root=0)

    if rank == 0:
        x_numpy = np.linalg.lstsq(A_full, b_full, rcond=None)[0]
        ok = np.allclose(x_full, x_numpy, rtol=1e-6, atol=1e-8)
        print(f"Итераций: {iters}, ||r|| = {np.sqrt(r_norm_sq):.3e}, время ядра: {t_kernel:.6f} с")
        print(f"Сверка: {'OK' if ok else 'ОШИБКА'}")

        info = {
            "M": M, "N": N, "size": numprocs, "t_kernel": t_kernel,
            "iters": iters, "ok": ok, "program": "cg_2d"
        }
        (data_dir / "Time_cg_2d.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

        csv_path = data_dir / "timings.csv"
        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file: w.writerow(["program", "procs", "M", "N", "t_kernel", "iters", "ok"])
            w.writerow(["cg_2d", numprocs, M, N, f"{t_kernel:.9f}", iters, int(ok)])


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description="MPI: CG с двумерной декомпозицией")
    parser.add_argument("data_dir", help="папка с данными")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.0)
    args = parser.parse_args()

    try:
        data_dir = common.resolve_dir(args.data_dir)
        run(comm, data_dir, args.max_iter, args.tol, args.alpha)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()
