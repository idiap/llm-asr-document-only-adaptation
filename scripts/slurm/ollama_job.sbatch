#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# =============================================================================
# ollama_job.sbatch: run one Python pipeline script next to a private Ollama server.
#
# Usually submitted through scripts/slurm/submit.sh. Usage:
#   sbatch [sbatch flags] scripts/slurm/ollama_job.sbatch <script.py> [script args...]
#
# Each job (or array task) starts its own Ollama server on a unique port, so several
# jobs can share a node. In array mode, the Slurm array settings are forwarded to
# docs2transcripts/main.py as --array-task-count / --array-task-min so that each task
# generates its own slice of dialogs.
#
# Configuration (environment variables):
#   OLLAMA_MODELS  Folder with the downloaded Ollama models (default: ~/.ollama/models)
#   SDIALOG_SIF    Optional Apptainer image with Python + SDialog + Ollama. If unset,
#                  the current Python environment and the `ollama` binary are used.
#   BIND_PATHS     Extra Apptainer bind paths (comma-separated), when SDIALOG_SIF is set.
#   OLLAMA_ADDRESS Address the private Ollama server listens on (default: 127.0.0.1,
#                  i.e. only reachable from inside the job).
#   OLLAMA_PORT    Port of the private Ollama server (default: 12000 + an offset derived
#                  from the job id, so jobs sharing a node do not collide).
# =============================================================================
#SBATCH --job-name=docs-only-gen
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

SCRIPT="$1"; shift
SCRIPT_ARGS=("$@")

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    ARRAY_ARGS=(--array-task-count "${SLURM_ARRAY_TASK_COUNT}" --array-task-min "${SLURM_ARRAY_TASK_MIN:-0}")
    JOB_TAG="${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    PORT_OFFSET=$(( (SLURM_JOB_ID + SLURM_ARRAY_TASK_ID) % 50000 ))
else
    ARRAY_ARGS=()
    JOB_TAG="${SLURM_JOB_ID:-local}"
    PORT_OFFSET=$(( ${SLURM_JOB_ID:-$$} % 50000 ))
fi

export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/.ollama/models}"
OLLAMA_ADDRESS="${OLLAMA_ADDRESS:-127.0.0.1}"
OLLAMA_PORT="${OLLAMA_PORT:-$(( 12000 + PORT_OFFSET ))}"
export OLLAMA_HOST="${OLLAMA_ADDRESS}:${OLLAMA_PORT}"

echo "Job ${JOB_TAG} on $(hostname) | GPUs: ${CUDA_VISIBLE_DEVICES:-none} | Ollama: ${OLLAMA_HOST} | $(date)"

if [ -n "${SDIALOG_SIF:-}" ]; then
    INSTANCE="sdialog_${JOB_TAG}"
    BIND_ARG=()
    [ -n "${BIND_PATHS:-}" ] && BIND_ARG=(--bind "${BIND_PATHS}")
    export APPTAINERENV_OLLAMA_MODELS="${OLLAMA_MODELS}" APPTAINERENV_OLLAMA_HOST="${OLLAMA_HOST}"
    apptainer instance start --nv "${BIND_ARG[@]}" "${SDIALOG_SIF}" "${INSTANCE}"
    RUN=(apptainer exec instance://"${INSTANCE}")
    cleanup() { apptainer instance stop "${INSTANCE}"; }
else
    RUN=()
    cleanup() { kill "${OLLAMA_PID}" 2>/dev/null; }
fi

"${RUN[@]}" ollama serve > "ollama_${JOB_TAG}.log" 2>&1 &
OLLAMA_PID=$!
trap cleanup EXIT
sleep 10  # let the server start

# Only docs2transcripts/main.py understands the array arguments.
case "$(basename "${SCRIPT}")" in
    main.py) if grep -q "array-task-count" "${SCRIPT}"; then EXTRA=("${ARRAY_ARGS[@]}"); else EXTRA=(); fi ;;
    *) EXTRA=() ;;
esac

"${RUN[@]}" python3 "${SCRIPT}" "${EXTRA[@]}" "${SCRIPT_ARGS[@]}"
EXIT_CODE=$?
echo "Finished $(date) with exit code ${EXIT_CODE}"
exit ${EXIT_CODE}
