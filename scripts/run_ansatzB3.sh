#!/bin/bash
# Ansatz B, Baustein 3: Adam ändert Elemente mit Gradient 0 nicht (Branch ansatzB-3-zero-grad-adam).
#
# Herkunft: 4DGS-Rekonstruktion von 4DAnyone (ant-research/4DAnyone, Apache-2.0, Commit 9a3b3ca,
# fdanyone/reconstruction/optimizer.py:24–48, cuda/adam.cuh nach EasyVolcap, MIT).
# Eigene Umsetzung in ma4dgs/optim.py.
#   zadam    --zero-grad-adam
# Sonst wie die Referenz st0/noreg_s42 (run_4danyone.sh ohne 4D-Regularisierung, Test cam19 + cam40,
# 30.000 Schritte, μₜ lernbar). Fertige Läufe werden übersprungen. Auswertung über
# results/4danyone/ansatzB/run_all.sh.
# Aufruf: bash scripts/run_ansatzB3.sh [Lauf ...]
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=~/masterarbeit/data/4danyone/48Views
OUT=~/masterarbeit/results/4danyone/ansatzB
TEST="--test-cams cam19 cam40"
NOREG="--lambda-reg 0"

declare -A RUNS=(
  [zadam]="--zero-grad-adam"
)
ORDER=(zadam)
[ $# -gt 0 ] && ORDER=("$@")

cd "$REPO"
mkdir -p "$OUT"
for name in "${ORDER[@]}"; do
  args=${RUNS[$name]:?unbekannter Lauf $name}
  if [ -f "$OUT/$name/ckpts/ckpt_final.pt" ]; then
    echo "== $name: schon fertig, übersprungen"
    continue
  fi
  echo "== $name ($(date +%H:%M)): $args"
  # shellcheck disable=SC2086
  bash scripts/run_4danyone.sh "$DATA" "$OUT/$name" $TEST $NOREG $args > /dev/null 2>&1 \
    || echo "!! $name fehlgeschlagen, siehe $OUT/$name/train.log"
  grep -h "^PSNR" "$OUT/$name/train.log" | tail -1
done
