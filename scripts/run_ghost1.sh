#!/bin/bash
# Gegenmaßnahme 1 gegen zeitversetzte Kopien (Floater-Diagnose vom 2026-11-11): Obergrenze der Dauer.
#
# Befund: Beim Springen stammen 66–74 % der sichtbaren Deckung eines Frames von Gaußschen, deren μₜ
# mehr als 1 Frame entfernt liegt. Sie liegen gegenüber dem Skelett im Median 3–4 cm daneben.
# Der Pro-Frame-Modus (Dauer ≤ 0,4 Frames, μₜ fest, st0/pf_noreg) hat keine Kopien, ist aber weich.
# Hier liegt die Obergrenze dazwischen. μₜ bleibt lernbar, sonst wie die Referenz st0/noreg_s42
# (run_4danyone.sh ohne 4D-Regularisierung, Test cam19 + cam40, 30.000 Schritte):
#   cap07 / cap10 / cap15   --max-duration-frames 0.7 / 1.0 / 1.5
#   σ(t) bei ±1 Frame 0,36 / 0,61 / 0,80, bei ±2 Frames 0,02 / 0,14 / 0,41
#
# Danach Auswertung der Läufe und der Referenzen noreg_s42 und pf_noreg:
#   eval_person.py über alle 121 Frames  -> <lauf>/stats/person_metrics.json, Übersicht eval_person.txt
#   diag_floaters.py auf Frame 10 (ruhig) und 60, 85, 110 (Absprung der drei Sprünge) -> diag_floaters/
# Fertige Läufe werden übersprungen.
# Aufruf: bash scripts/run_ghost1.sh [Lauf ...]
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=~/masterarbeit/data/4danyone/48Views
OUT=~/masterarbeit/results/4danyone/ghost1
REF=~/masterarbeit/results/4danyone/st0
TEST="--test-cams cam19 cam40"
NOREG="--lambda-reg 0"

declare -A CAP=([cap07]=0.7 [cap10]=1.0 [cap15]=1.5)
ORDER=(cap07 cap10 cap15)
[ $# -gt 0 ] && ORDER=("$@")

source ~/masterarbeit/.venv/bin/activate
cd "$REPO"
mkdir -p "$OUT"
for name in "${ORDER[@]}"; do
  cap=${CAP[$name]:?unbekannter Lauf $name}
  if [ -f "$OUT/$name/ckpts/ckpt_final.pt" ]; then
    echo "== $name: schon fertig, übersprungen"
    continue
  fi
  echo "== $name ($(date +%H:%M)): --max-duration-frames $cap"
  # shellcheck disable=SC2086
  bash scripts/run_4danyone.sh "$DATA" "$OUT/$name" $TEST $NOREG --max-duration-frames "$cap" > /dev/null 2>&1 \
    || echo "!! $name fehlgeschlagen, siehe $OUT/$name/train.log"
  grep -h "^PSNR" "$OUT/$name/train.log" | tail -1
done

RUNS=()
for name in "${ORDER[@]}"; do
  [ -f "$OUT/$name/ckpts/ckpt_final.pt" ] && RUNS+=("$OUT/$name")
done
echo "== Auswertung ($(date +%H:%M))"
python scripts/eval_person.py "${RUNS[@]}" "$REF/noreg_s42" "$REF/pf_noreg" --frames 0 120 \
  > "$OUT/eval_person.txt" 2>&1 || echo "!! eval_person.py fehlgeschlagen, siehe $OUT/eval_person.txt"
python scripts/diag_floaters.py "${RUNS[@]}" "$REF/noreg_s42" "$REF/pf_noreg" --frames 10 60 85 110 \
  --show-frames 60 85 --out "$OUT/diag_floaters" > "$OUT/diag_floaters.log" 2>&1 \
  || echo "!! diag_floaters.py fehlgeschlagen, siehe $OUT/diag_floaters.log"
echo "== fertig ($(date +%H:%M))"
