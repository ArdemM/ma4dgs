#!/bin/bash
# 4D-Rekonstruktion einer mit scripts/prepare_4danyone.py vorbereiteten Szene.
#
# Modell wie ablation/kf1_full (Relokation, kNN-Velocity, Annealing, alle Frames als Keyframes),
# seit 2026-12-09 aber mit festem μₜ und ohne 4D-Regularisierung. Das ist die Konfiguration von
# ghost1/nocapf, dem besten 4D-Lauf auf dem Seilspringen (EXPERIMENTS.md, je ein Lauf):
#   --lambda-reg 0 --no-learn-times         μₜ bleibt am Frame der Initialisierung (keine
#                                           zeitversetzten Kopien), keine 4D-Regularisierung
# Dazu für die generierten Ansichten:
#   --background random --lambda-mask 0.1   nur die Person lernen (Masken), Hintergrund transparent
#   --test-cams (leer)                      alle Kameras trainieren, keine Testkamera
#   --traj-mode orbit                       Kreisfahrt um die Person als Video
# Weitere Argumente werden an train.py durchgereicht und überschreiben diese Werte (das letzte gilt).
# Alter Standard bis einschließlich Commit 5f5de47 (μₜ lernbar, 4D-Regularisierung 1e-2):
#   bash scripts/run_4danyone.sh <data_dir> <result_dir> --lambda-reg 1e-2 --learn-times
#
# Aufruf: bash scripts/run_4danyone.sh <data_dir> <result_dir> [weitere Argumente für train.py]
set -euo pipefail

DATA=${1:?data_dir}
OUT=${2:?result_dir}
shift 2

bash "$(dirname "$0")/run_proto.sh" "$OUT" \
  --data-dir "$DATA" \
  --keyframe-step 1 \
  --lambda-reg 0 --no-learn-times --relocate --init-velocity knn --velocities-lr-final 5e-5 \
  --background random --lambda-mask 0.1 \
  --test-cams \
  --traj-mode orbit \
  "$@"
