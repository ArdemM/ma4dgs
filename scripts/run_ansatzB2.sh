#!/bin/bash
# Ansatz B, Baustein 2: mehrere Bilder (Kamera, Zeitpunkt) pro Schritt (Branch ansatzB-2-batch-time).
#
# Herkunft: 4DGS-Rekonstruktion von 4DAnyone (ant-research/4DAnyone, Apache-2.0, Commit 9a3b3ca,
# fdanyone/reconstruction/train.py:224–243, loader.py:8–22, settings.py batch_size 4).
#   b4       --batch-size 4      wie 4DAnyone: 30.000 Schritte × 4 Bilder = 120.000 Bilder (4-mal so
#                                viele Bildbesuche wie die Referenz)
#   b1x4     Kontrolle (eigene): 1 Bild pro Schritt, 120.000 Schritte, also gleich viele Bilder wie b4.
#            Zeitpläne pro Bild wie bei b4: Relokation alle 400 statt 100 Schritte, von 2.000 bis
#            100.000 statt 500 bis 25.000, SH-Grad alle 4.000 statt 1.000 Schritte. Lernraten-Abfall
#            der Positionen und der Geschwindigkeit hängen an max_steps und strecken sich selbst.
#            Trennt den Effekt des Batches von dem der Bildbesuche (offener Trennlauf, Stufe 0).
# Sonst wie die Referenz st0/noreg_s42 (run_4danyone.sh ohne 4D-Regularisierung, Test cam19 + cam40,
# μₜ lernbar). Fertige Läufe werden übersprungen. Auswertung über results/4danyone/ansatzB/run_all.sh.
# Aufruf: bash scripts/run_ansatzB2.sh [Lauf ...]
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=~/masterarbeit/data/4danyone/48Views
OUT=~/masterarbeit/results/4danyone/ansatzB
TEST="--test-cams cam19 cam40"
NOREG="--lambda-reg 0"

declare -A RUNS=(
  [b4]="--batch-size 4"
  [b1x4]="--max-steps 120000 --eval-steps 30000 120000 --reloc-start 2000 --reloc-every 400 --reloc-stop 100000 --sh-degree-interval 4000"
)
ORDER=(b4 b1x4)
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
