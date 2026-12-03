#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# DefinedAI setting (Table III of the paper).
# Source: Banking/Insurance/Healthcare (B/I/H). Targets: Banking, Insurance, Healthcare
# (disjoint subsets) and the unseen Telco and Retail.
#
# DefinedAI (https://defined.ai) is a commercial corpus that we cannot redistribute, and
# neither can we release its derived documents or dialogs. If you have access to it:
#   1. prepare JSONL files in the format of llm-asr-text-only-adaptation and lay them out as
#        $DEFINEDAI_DIR/source/{train,dev,test}.jsonl
#        $DEFINEDAI_DIR/<domain>/{train,dev,test}.jsonl     (domain = banking, insurance, ...)
#   2. build documents with transcripts2docs/ and synthetic text with docs2transcripts/ and
#      place them as $DEFINEDAI_SYNTH_DIR/<domain>/{written,conversational}.jsonl
#      (see the README for the exact commands).

TARGET_DOMAIN=${TARGET_DOMAIN:-banking}
DEFINEDAI_DIR=${DEFINEDAI_DIR:-/path/to/definedai}
DEFINEDAI_SYNTH_DIR=${DEFINEDAI_SYNTH_DIR:-/path/to/definedai_synthetic}

# --- Source domains B/I/H (audio + transcripts), ~38 h, used to train the base model ---
DEFAULT_TRAIN_DATA_PATH=${DEFAULT_TRAIN_DATA_PATH:-$DEFINEDAI_DIR/source/train.jsonl}
DEFAULT_VAL_DATA_PATH=${DEFAULT_VAL_DATA_PATH:-$DEFINEDAI_DIR/source/dev.jsonl}
DEFAULT_TEST_DATA_PATH=${DEFAULT_TEST_DATA_PATH:-$DEFINEDAI_DIR/source/test.jsonl}

# --- Target domain ---
REAL_TRAIN="$DEFINEDAI_DIR/$TARGET_DOMAIN/train.jsonl"
DEFAULT_TOA_VAL_DATA_PATH=${DEFAULT_TOA_VAL_DATA_PATH:-$DEFINEDAI_DIR/$TARGET_DOMAIN/dev.jsonl}
DEFAULT_TOA_TEST_DATA_PATH=${DEFAULT_TOA_TEST_DATA_PATH:-$DEFINEDAI_DIR/$TARGET_DOMAIN/test.jsonl}

SYNTH_DIR="$DEFINEDAI_SYNTH_DIR/$TARGET_DOMAIN"
source "$DOC_REPO_ROOT/recipes/common.sh"

DEFAULT_EXPERIMENT_NAME=${DEFAULT_EXPERIMENT_NAME:-doc_only_definedai}
