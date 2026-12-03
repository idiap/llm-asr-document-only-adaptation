# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Build one transcript file per SlideSpeech talk ("dialog") from the utterance-level
JSONL partitions shipped with https://github.com/idiap/llm-asr-text-only-adaptation
(data/slidespeech/<domain>/slidespeech_L95_<domain>_train.jsonl).

Utterance keys look like "<talk_id>-<utt_idx>" (e.g. "agriculture_0001-00000"); all
utterances of a talk are written, in order, to <output>/<domain>/<talk_id>.txt using
the SDialog plain-text format ("speaker:\\ttext" per line).

These per-talk files are the input of both pipelines:
  - transcripts2docs/main.py  (to build the documents; only needed to re-create them)
  - docs2transcripts/main.py  (-r, only for N = number of real dialogs and evaluation)

Only the training partition is used, so no validation/test material is involved.

Example usage:
    python scripts/prepare_slidespeech_dialogs.py \\
        /path/to/llm-asr-text-only-adaptation/data/slidespeech \\
        data/slidespeech_train_dialogs
"""
import os
import json
import argparse
from collections import OrderedDict

DOMAINS = ["agriculture", "animation", "musical_instruments"]
SPEAKER = "speaker_unk"


def jsonl_to_dialog_files(path_jsonl, path_output):
    talks = OrderedDict()
    with open(path_jsonl, encoding="utf-8") as reader:
        for line in reader:
            item = json.loads(line)
            talk_id = item["key"].rsplit("-", 1)[0]
            talks.setdefault(talk_id, []).append(item["target"])

    os.makedirs(path_output, exist_ok=True)
    for talk_id, utterances in talks.items():
        with open(os.path.join(path_output, f"{talk_id}.txt"), "w", encoding="utf-8") as writer:
            for text in utterances:
                writer.write(f"{SPEAKER}:\t{text}\n")
    return len(talks), sum(len(u) for u in talks.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create per-talk SlideSpeech transcript files.")
    parser.add_argument("slidespeech_data_dir", type=str,
                        help="The data/slidespeech folder of llm-asr-text-only-adaptation.")
    parser.add_argument("output_dir", type=str, help="Output folder (one sub-folder per domain).")
    parser.add_argument("--domains", nargs="+", default=DOMAINS, help=f"Domains to convert (default: {DOMAINS}).")
    args = parser.parse_args()

    for domain in args.domains:
        path_jsonl = os.path.join(args.slidespeech_data_dir, domain, f"slidespeech_L95_{domain}_train.jsonl")
        n_talks, n_utts = jsonl_to_dialog_files(path_jsonl, os.path.join(args.output_dir, domain))
        print(f"{domain}: {n_talks} talks, {n_utts} utterances -> {os.path.join(args.output_dir, domain)}")
