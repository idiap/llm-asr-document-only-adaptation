#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# =============================================================================
# run.sh: run one cell of the paper's result tables with the text-only adaptation
# code of https://github.com/idiap/llm-asr-text-only-adaptation.
#
# Usage:
#   TOA_REPO=/path/to/llm-asr-text-only-adaptation \
#   bash recipes/run.sh <setting> <target_domain> <condition>
#
#   <setting>        slidespeech  | definedai | cross_domain
#   <target_domain>  slidespeech, cross_domain: agriculture | animation | musical_instruments
#                    definedai:                 banking | insurance | healthcare | telco | retail
#   <condition>      transcripts        (real target transcripts: text-only upper bound)
#                    written            (documents' own sentences)
#                    conversational     (zero-shot synthetic dialogs, N = #real dialogs)
#                    conversational_1k  (1,000 synthetic dialogs; SlideSpeech Agriculture and Animation)
#                    audio              (fine-tune on target audio: supervised topline, Fig. 3)
#
# Everything is forwarded to TOA_REPO/scripts/common/run_all.sh, which submits the
# chained Slurm jobs (base training -> base decoding -> adaptation -> decoding) and skips
# stages whose outputs already exist. Results are written inside TOA_REPO:
#   exp/<EXPERIMENT_NAME>/TOA/prompt_llama/<domain>_<condition>_tau_0.5/epoch_5/WER.txt
#
# Any variable documented in TOA_REPO/scripts/README.md can be overridden, e.g.
#   TOA_TAU_T=0.3 BATCH_SIZE=4 bash recipes/run.sh slidespeech agriculture written
# =============================================================================
set -euo pipefail

if [[ $# -ne 3 ]]; then
    sed -n '/^# ====/,/^# ====/p' "${BASH_SOURCE[0]}" | sed '1d;$d;s/^# \{0,1\}//'
    exit 1
fi

SETTING="$1"
export TARGET_DOMAIN="$2"
export CONDITION="$3"

RECIPES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DOC_REPO_ROOT="$(dirname "${RECIPES_DIR}")"

if [ -z "${TOA_REPO:-}" ] || [ ! -f "${TOA_REPO}/scripts/common/run_all.sh" ]; then
    echo "ERROR: set TOA_REPO to your clone of https://github.com/idiap/llm-asr-text-only-adaptation" >&2
    exit 1
fi
if [ ! -f "${RECIPES_DIR}/${SETTING}/config.sh" ]; then
    echo "ERROR: unknown setting '${SETTING}' (expected one of: slidespeech, definedai, cross_domain)" >&2
    exit 1
fi

export TABLE_DIR="${RECIPES_DIR}/${SETTING}"
exec bash "${TOA_REPO}/scripts/common/run_all.sh"
