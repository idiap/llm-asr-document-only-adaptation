#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# Cross-domain setting (Table V of the paper): base model trained on the DefinedAI source
# (B/I/H), adapted to the SlideSpeech targets using only their (released) documents.
#
# The source side needs DefinedAI (commercial, not redistributable): lay out
#   $DEFINEDAI_DIR/source/{train,dev,test}.jsonl
# as described in recipes/definedai/config.sh. The target side ships with this repository
# (synthetic text) and with llm-asr-text-only-adaptation (SlideSpeech dev/test partitions).
#
# Tip: this base model is the same as in recipes/definedai, so point both to the same
# EXPERIMENT_NAME (or symlink exp/<name>/base) to train it only once.

TARGET_DOMAIN=${TARGET_DOMAIN:-agriculture}
DEFINEDAI_DIR=${DEFINEDAI_DIR:-/path/to/definedai}
SS="$REPO_ROOT/data/slidespeech"

# --- Source domains: DefinedAI B/I/H (audio + transcripts) ---
DEFAULT_TRAIN_DATA_PATH=${DEFAULT_TRAIN_DATA_PATH:-$DEFINEDAI_DIR/source/train.jsonl}
DEFAULT_VAL_DATA_PATH=${DEFAULT_VAL_DATA_PATH:-$DEFINEDAI_DIR/source/dev.jsonl}
DEFAULT_TEST_DATA_PATH=${DEFAULT_TEST_DATA_PATH:-$DEFINEDAI_DIR/source/test.jsonl}

# --- Target domain: SlideSpeech ---
REAL_TRAIN="$SS/$TARGET_DOMAIN/slidespeech_L95_${TARGET_DOMAIN}_train.jsonl"
DEFAULT_TOA_VAL_DATA_PATH=${DEFAULT_TOA_VAL_DATA_PATH:-$SS/$TARGET_DOMAIN/slidespeech_L95_${TARGET_DOMAIN}_dev.jsonl}
DEFAULT_TOA_TEST_DATA_PATH=${DEFAULT_TOA_TEST_DATA_PATH:-$SS/$TARGET_DOMAIN/slidespeech_L95_${TARGET_DOMAIN}_test.jsonl}

source "$DOC_REPO_ROOT/recipes/common.sh"

DEFAULT_EXPERIMENT_NAME=${DEFAULT_EXPERIMENT_NAME:-doc_only_definedai}
DEFAULT_SLURM_TIME_TRAIN=${DEFAULT_SLURM_TIME_TRAIN:-12:00:00}
