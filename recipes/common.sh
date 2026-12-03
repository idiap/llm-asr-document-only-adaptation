#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# Shared logic of the recipe configs. Sourced by recipes/<setting>/config.sh, which in
# turn is sourced by llm-asr-text-only-adaptation/scripts/common/config_defaults.sh.
#
# Expects: CONDITION, TARGET_DOMAIN, DOC_REPO_ROOT and REAL_TRAIN (path to the real target
# training transcripts). Sets the target training file, tau and the experiment naming.

CONDITION=${CONDITION:-conversational}
SYNTH_DIR=${SYNTH_DIR:-$DOC_REPO_ROOT/data/slidespeech/$TARGET_DOMAIN}

case "$CONDITION" in
    transcripts)               TARGET_TRAIN="$REAL_TRAIN" ;;
    written)                   TARGET_TRAIN="$SYNTH_DIR/written.jsonl" ;;
    conversational)            TARGET_TRAIN="$SYNTH_DIR/conversational.jsonl" ;;
    conversational_1k)         TARGET_TRAIN="$SYNTH_DIR/conversational_1k.jsonl" ;;
    audio)                     TARGET_TRAIN="$REAL_TRAIN"; TOA_ENABLED=false ;;
    *) echo "ERROR: unknown condition '$CONDITION'" >&2; exit 1 ;;
esac

if [ ! -f "$TARGET_TRAIN" ] && [ -z "${TOA_TRAIN_DATA_PATH:-}" ]; then
    echo "ERROR: target training file not found: $TARGET_TRAIN" >&2
    echo "       (download the dataset with scripts/download_data.sh, generate it with" >&2
    echo "        docs2transcripts/, or set TOA_TRAIN_DATA_PATH)" >&2
    exit 1
fi
DEFAULT_TOA_TRAIN_DATA_PATH=${DEFAULT_TOA_TRAIN_DATA_PATH:-$TARGET_TRAIN}

# The paper fixes tau = 0.5 for every domain and condition (sigma_a = sigma_ta = sigma_t = 0.5/3).
TOA_ENABLED=${TOA_ENABLED:-true}
TOA_TAU_T=${TOA_TAU_T:-0.5}

if [ "$TOA_ENABLED" = "false" ]; then
    DEFAULT_EXPERIMENT_SETUP_NAME="${TARGET_DOMAIN}_only_audio"
else
    DEFAULT_EXPERIMENT_SETUP_NAME="${TARGET_DOMAIN}_${CONDITION}_tau_${TOA_TAU_T}"
fi
