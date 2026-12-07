#!/bin/bash
# Замеры для ЛР №5. Запуск из папки lab5:  bash run_all.sh
set -e
cd "$(dirname "$0")"
LOG=run_all.log
: > "$LOG"

SETS="1000x500 2000x1000"
PROCS="1 4 9 16"

echo "== Замеры matvec_2d (p = 1, 4, 9, 16) ==" | tee -a "$LOG"
for d in $SETS; do
  for p in $PROCS; do
    for k in 1 2 3 4 5; do
      mpiexec --oversubscribe -n $p python3 matvec_2d.py $d >> "$LOG"
    done
    echo "готово: набор $d, p=$p"
  done
done

echo "== Замеры cg_2d (p = 1, 4, 9, 16) ==" | tee -a "$LOG"
for d in $SETS; do
  for p in $PROCS; do
    for k in 1 2 3 4 5; do
      mpiexec --oversubscribe -n $p python3 cg_2d.py $d --max-iter 200 >> "$LOG"
    done
    echo "готово: набор $d, p=$p"
  done
done

echo "== Таблица и графики ==" | tee -a "$LOG"
python3 plot.py