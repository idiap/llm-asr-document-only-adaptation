#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

# Download the Document-Grounded SlideSpeech dataset (documents, topic files and
# synthetic transcripts) from Zenodo into data/slidespeech/, where the recipes expect it.
#
# Dataset: https://www.idiap.ch/dataset/document-grounded-slidespeech
# DOI:     https://doi.org/10.34777/vqw7-sh04
#
# Usage: bash scripts/download_data.sh [output_dir]   (default: data/slidespeech)
set -euo pipefail

ZENODO_RECORD="${ZENODO_RECORD:-24744809}"
ARCHIVE="document-grounded-slidespeech.tar.gz"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/data/slidespeech}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading ${ARCHIVE} (Zenodo record ${ZENODO_RECORD}) ..."
curl -fL --retry 3 -o "$TMP_DIR/$ARCHIVE" "https://zenodo.org/records/${ZENODO_RECORD}/files/${ARCHIVE}?download=1"
mkdir -p "$TMP_DIR/record"
tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TMP_DIR/record"

# Locate the dataset root (the folder that contains agriculture/) and copy it.
SRC="$(dirname "$(find "$TMP_DIR/record" -type d -name agriculture | head -1)")"
if [ -z "$SRC" ] || [ ! -d "$SRC/agriculture" ]; then
    echo "ERROR: unexpected archive layout (no agriculture/ folder found)" >&2
    exit 1
fi
mkdir -p "$OUT_DIR"
for d in life_talent_english agriculture animation musical_instruments; do
    rm -rf "${OUT_DIR:?}/$d"
    cp -r "$SRC/$d" "$OUT_DIR/"
done
cp "$SRC/LICENSE" "$OUT_DIR/LICENSE" 2>/dev/null || true
echo "Dataset saved to $OUT_DIR"
