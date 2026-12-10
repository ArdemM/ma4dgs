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
# Kontrolle (Ergebnis der ersten Runde: alle drei schlechter als noreg und pf_noreg, obwohl das Mischen
# über > 1 Frame stark zurückgeht). pf_noreg unterscheidet sich zusätzlich durch festes μₜ:
#   cap07f / cap10f / cap15f   dieselben Obergrenzen mit --no-learn-times (μₜ fest am Init-Frame)
#   cap04                      0,4 Frames wie pf_noreg, aber μₜ lernbar
# Ergebnis der zweiten Runde: Mit festem μₜ sind alle Obergrenzen besser als noreg und pf_noreg, cap04 ist
# deutlich schlechter. Der Gewinn kommt also vom festen μₜ. Dritte Runde: Braucht es die Obergrenze?
#   cap30f                     3,0 Frames, μₜ fest
#   nocapf                     keine Obergrenze, μₜ fest
#
# Danach Auswertung aller fertigen Läufe und der Referenzen noreg_s42 und pf_noreg:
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
# Standard von run_4danyone.sh zur Zeit dieser Läufe (bis 5f5de47): μₜ lernbar. Seitdem ist dort μₜ
# fest; das hier hält die Läufe reproduzierbar, --no-learn-times in $args überschreibt es.
OLD_DEFAULT="--lambda-reg 1e-2 --learn-times"
NOREG="--lambda-reg 0"

declare -A RUNS=(
  [cap07]="--max-duration-frames 0.7"
  [cap10]="--max-duration-frames 1.0"
  [cap15]="--max-duration-frames 1.5"
  [cap07f]="--max-duration-frames 0.7 --no-learn-times"
  [cap10f]="--max-duration-frames 1.0 --no-learn-times"
  [cap15f]="--max-duration-frames 1.5 --no-learn-times"
  [cap04]="--max-duration-frames 0.4"
  [cap30f]="--max-duration-frames 3.0 --no-learn-times"
  [nocapf]="--no-learn-times"
)
ALL=(cap07 cap10 cap15 cap07f cap10f cap15f cap04 cap30f nocapf)
ORDER=("${ALL[@]}")
[ $# -gt 0 ] && ORDER=("$@")

source ~/masterarbeit/.venv/bin/activate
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
  bash scripts/run_4danyone.sh "$DATA" "$OUT/$name" $OLD_DEFAULT $TEST $NOREG $args > /dev/null 2>&1 \
    || echo "!! $name fehlgeschlagen, siehe $OUT/$name/train.log"
  grep -h "^PSNR" "$OUT/$name/train.log" | tail -1
done

DONE=()
for name in "${ALL[@]}"; do
  [ -f "$OUT/$name/ckpts/ckpt_final.pt" ] && DONE+=("$OUT/$name")
done
echo "== Auswertung ($(date +%H:%M))"
python scripts/eval_person.py "${DONE[@]}" "$REF/noreg_s42" "$REF/pf_noreg" --frames 0 120 \
  > "$OUT/eval_person.txt" 2>&1 || echo "!! eval_person.py fehlgeschlagen, siehe $OUT/eval_person.txt"
python scripts/diag_floaters.py "${DONE[@]}" "$REF/noreg_s42" "$REF/pf_noreg" --frames 10 60 85 110 \
  --show-frames 60 85 --out "$OUT/diag_floaters" > "$OUT/diag_floaters.log" 2>&1 \
  || echo "!! diag_floaters.py fehlgeschlagen, siehe $OUT/diag_floaters.log"
echo "== fertig ($(date +%H:%M))"
