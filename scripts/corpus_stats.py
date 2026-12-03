# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Print generated-corpus statistics (Table II of the paper) for the released
SlideSpeech data: number of documents, written sentences and conversational
dialogs/utterances per domain, plus the ratios r_w and r_c with respect to the
number of real training utterances.

Example usage:
    python scripts/corpus_stats.py data/slidespeech
"""
import os
import glob
import json
import argparse

# Real training utterances per target domain (Table I of the paper)
REAL_TRAIN_UTTS = {"agriculture": 30498, "animation": 56593, "musical_instruments": 9981}


def count_jsonl(path):
    """Return (#lines, #dialogs) of a training JSONL file (dialog id = key prefix before the tag)."""
    if not os.path.exists(path):
        return None, None
    n_lines, dialogs = 0, set()
    with open(path, encoding="utf-8") as reader:
        for line in reader:
            key = json.loads(line)["key"]
            dialogs.add(key.split("_")[1] if key.startswith("dialog_") else key)
            n_lines += 1
    return n_lines, len(dialogs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generated-corpus statistics (Table II).")
    parser.add_argument("data_dir", nargs="?", default=os.path.join(os.path.dirname(__file__), "..", "data", "slidespeech"))
    args = parser.parse_args()

    header = f"{'Domain':<22}{'#Docs':>6}{'#Sent':>8}{'r_w':>6} | {'Condition':<20}{'#Dlg':>6}{'#Utt':>8}{'r_c':>6}"
    print(header)
    print("-" * len(header))
    for domain, n_real in REAL_TRAIN_UTTS.items():
        folder = os.path.join(args.data_dir, domain)
        n_docs = len(glob.glob(os.path.join(folder, "documents", "*", "*.md")))
        n_sent, _ = count_jsonl(os.path.join(folder, "written.jsonl"))
        r_w = f"{n_sent / n_real:.2f}" if n_sent else "-"
        first = True
        for cond in ["conversational", "conversational_1k"]:
            n_utt, n_dlg = count_jsonl(os.path.join(folder, f"{cond}.jsonl"))
            if n_utt is None:
                continue
            left = f"{domain:<22}{n_docs:>6}{n_sent or '-':>8}{r_w:>6}" if first else " " * 42
            print(f"{left} | {cond:<20}{n_dlg:>6}{n_utt:>8}{n_utt / n_real:>6.2f}")
            first = False
        if first:
            print(f"{domain:<22}{n_docs:>6}{n_sent or '-':>8}{r_w:>6} | {'(no conversational file)':<20}")
