#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# =============================================================================
# submit.sh: submit a pipeline script as one Slurm job or as a job array.
#
# Usage:
#   bash scripts/slurm/submit.sh [--num-jobs K] [--sbatch "<extra sbatch flags>"] <script.py> [script args...]
#
#   --num-jobs K   K=1 (default): one regular job; K>1: an array of K tasks. Only
#                  docs2transcripts/main.py splits its work across array tasks.
#   --sbatch "..." Extra flags for sbatch, e.g. "--account=myacc --partition=gpu --constraint=v100"
#
# Examples:
#   # 51 zero-shot dialogs for SlideSpeech Agriculture, split over 9 GPUs
#   bash scripts/slurm/submit.sh --num-jobs 9 docs2transcripts/main.py \
#       -d data/slidespeech/agriculture/documents -n 51 -m ollama:gemma4:31b \
#       -o output/slidespeech/agriculture/0-shot
#
#   # Re-create the documents of a domain (single job)
#   bash scripts/slurm/submit.sh transcripts2docs/main.py data/slidespeech_train_dialogs/agriculture \
#       -llm ollama:gemma4:31b -c kmeans -r lsa -o output/transcripts2docs/agriculture
# =============================================================================
set -euo pipefail

NUM_JOBS=1
SBATCH_EXTRA=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --num-jobs) NUM_JOBS="$2"; shift 2 ;;
        --sbatch)   SBATCH_EXTRA="$2"; shift 2 ;;
        *) break ;;
    esac
done

if [[ $# -lt 1 ]]; then
    echo "ERROR: missing <script.py>"; exit 1
fi
if ! [[ "${NUM_JOBS}" =~ ^[0-9]+$ ]] || [ "${NUM_JOBS}" -lt 1 ]; then
    echo "ERROR: --num-jobs must be a positive integer (got '${NUM_JOBS}')"; exit 1
fi

SBATCH_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ollama_job.sbatch"
# shellcheck disable=SC2086
if [ "${NUM_JOBS}" -eq 1 ]; then
    sbatch ${SBATCH_EXTRA} "${SBATCH_SCRIPT}" "$@"
else
    sbatch ${SBATCH_EXTRA} --array=0-$(( NUM_JOBS - 1 )) "${SBATCH_SCRIPT}" "$@"
fi
