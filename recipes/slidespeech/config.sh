#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# SlideSpeech in-corpus setting (Table IV of the paper).
# Source: SlideSpeech Life/Talent/English. Targets: Agriculture, Animation, Musical Instruments.
#
# Sourced by llm-asr-text-only-adaptation/scripts/common/config_defaults.sh, where REPO_ROOT
# is the root of that repository (it ships the SlideSpeech partitions under data/slidespeech;
# run its scripts/prepare_slidespeech.sh once so they point to your copy of the audio).

TARGET_DOMAIN=${TARGET_DOMAIN:-agriculture}
SS="$REPO_ROOT/data/slidespeech"

# --- Source domains (audio + transcripts): base model training. Same base model as
#     Table 3 of the Interspeech 2026 paper (base WER 16.25 / 16.45 / 15.16). ---
DEFAULT_TRAIN_DATA_PATH=${DEFAULT_TRAIN_DATA_PATH:-$SS/life_talent_english/slidespeech_L95_train_life_talent_english.jsonl}
DEFAULT_VAL_DATA_PATH=${DEFAULT_VAL_DATA_PATH:-$SS/life_talent_english/slidespeech_dev.jsonl}
DEFAULT_TEST_DATA_PATH=${DEFAULT_TEST_DATA_PATH:-$SS/life_talent_english/slidespeech_L95_cs_test.jsonl}

# --- Target domain ---
REAL_TRAIN="$SS/$TARGET_DOMAIN/slidespeech_L95_${TARGET_DOMAIN}_train.jsonl"
# Validation during adaptation only monitors the loss (checkpoints are taken at the end of
# each epoch and epoch_5 is decoded). We used the target dev set, as below; set
# TOA_VAL_DATA_PATH=$DEFAULT_VAL_DATA_PATH to keep target audio out of the loop entirely.
DEFAULT_TOA_VAL_DATA_PATH=${DEFAULT_TOA_VAL_DATA_PATH:-$SS/$TARGET_DOMAIN/slidespeech_L95_${TARGET_DOMAIN}_dev.jsonl}
DEFAULT_TOA_TEST_DATA_PATH=${DEFAULT_TOA_TEST_DATA_PATH:-$SS/$TARGET_DOMAIN/slidespeech_L95_${TARGET_DOMAIN}_test.jsonl}

source "$DOC_REPO_ROOT/recipes/common.sh"

DEFAULT_EXPERIMENT_NAME=${DEFAULT_EXPERIMENT_NAME:-doc_only_slidespeech}
