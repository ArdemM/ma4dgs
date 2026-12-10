#!/bin/bash
# Ansatz B, Baustein 4: zeitlich unbrauchbare Gaußsche verschieben (Branch ansatzB-4-temporal-prune).
#
# Herkunft: 4DGS-Rekonstruktion von 4DAnyone (ant-research/4DAnyone, Apache-2.0, Commit 9a3b3ca,
# fdanyone/reconstruction/densification.py:77–108 und 175, gaussian.py:95–116; Schwelle
# marginal_threshold 0,05 in settings.py). Dort werden solche Gaußsche gelöscht. Eigene Anpassung:
# Bei festem Budget werden sie bei der Relokation als tot behandelt und verschoben.
#   tprune        --reloc-temporal 0.05
#   tprune_cull   zusätzlich --temporal-cull 0.05 (4DAnyone rendert nur Gaußsche mit σ(t) > 0,05,
#                 bisher 0,001)
# Sonst wie die Referenz st0/noreg_s42 (run_4danyone.sh ohne 4D-Regularisierung, Test cam19 + cam40,
# 30.000 Schritte, μₜ lernbar). Fertige Läufe werden übersprungen. Auswertung über
# results/4danyone/ansatzB/run_all.sh.
# Aufruf: bash scripts/run_ansatzB4.sh [Lauf ...]
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=~/masterarbeit/data/4danyone/48Views
OUT=~/masterarbeit/results/4danyone/ansatzB
TEST="--test-cams cam19 cam40"
NOREG="--lambda-reg 0"

declare -A RUNS=(
  [tprune]="--reloc-temporal 0.05"
  [tprune_cull]="--reloc-temporal 0.05 --temporal-cull 0.05"
)
ORDER=(tprune tprune_cull)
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
