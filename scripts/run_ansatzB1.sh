#!/bin/bash
# Ansatz B, Baustein 1: kleinere Lernrate für μₜ (Branch ansatzB-1-time-lr).
#
# Herkunft: 4DGS-Rekonstruktion von 4DAnyone (ant-research/4DAnyone, Apache-2.0, Commit 9a3b3ca,
# fdanyone/reconstruction/settings.py: time_lr 1.6e-4, konstant, Zeit in Sekunden).
# Umrechnung (eigene): 1,6e-4 s × 25 fps = 0,004 Frames pro Adam-Schritt. Unsere Zeit ist auf
# [0, 1] über 120 Frame-Abstände normiert, also 0,004 / 120 = 3,3e-5. Bisher 1e-3 (≈ 0,12 Frames).
# Kein neuer Code: --times-lr gibt es schon.
#   tlr33    --times-lr 3.3e-5   Wert von 4DAnyone
#   tlr1e4   --times-lr 1e-4     Zwischenwert (10-mal kleiner als bisher)
# Sonst wie die Referenz st0/noreg_s42 (run_4danyone.sh ohne 4D-Regularisierung, Test cam19 + cam40,
# 30.000 Schritte, μₜ lernbar). Fertige Läufe werden übersprungen. Auswertung über
# results/4danyone/ansatzB/run_all.sh.
# Aufruf: bash scripts/run_ansatzB1.sh [Lauf ...]
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=~/masterarbeit/data/4danyone/48Views
OUT=~/masterarbeit/results/4danyone/ansatzB
TEST="--test-cams cam19 cam40"
NOREG="--lambda-reg 0"

declare -A RUNS=(
  [tlr33]="--times-lr 3.3e-5"
  [tlr1e4]="--times-lr 1e-4"
)
ORDER=(tlr33 tlr1e4)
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
