# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Convert a folder of generated dialogs (SDialog ``dialog_<i>.json`` files, as written
by ``main.py`` or ``written.py``) into the one-utterance-per-line JSONL format read by
the text-only adaptation code (https://github.com/idiap/llm-asr-text-only-adaptation):

    {"key": "...", "source": "empty.wav", "target": "UTTERANCE TEXT", "keywords": []}

Each dialog turn becomes one line. During text-only adaptation only ``target`` is
read; ``source`` is never opened, so a placeholder is used.

Speaker labels ("AGENT ", "CUSTOMER ") that the LLM may write inside the text are
removed, since they are not part of what is spoken.

Example usage:
    python to_jsonl.py output/slidespeech/agriculture/0-shot/ agriculture_conversational.jsonl --tag agriculture
"""
import os
import re
import json
import argparse


def _natural_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def clean_text(text):
    return text.replace("AGENT ", "").replace("CUSTOMER ", "").replace("’", "'").strip()


def dialogs_to_jsonl(path_dialogs, path_output, tag="synthetic"):
    files = sorted((f for f in os.listdir(path_dialogs) if f.endswith(".json")), key=_natural_key)
    if not files:
        raise ValueError(f"No .json dialog files found in {path_dialogs}")

    os.makedirs(os.path.dirname(os.path.abspath(path_output)), exist_ok=True)
    n_lines = 0
    with open(path_output, "w", encoding="utf-8") as writer:
        for file_name in files:
            with open(os.path.join(path_dialogs, file_name), encoding="utf-8") as reader:
                dialog = json.load(reader)
            dialog_id = file_name[:-len(".json")]
            for idx, turn in enumerate(dialog.get("turns", [])):
                target = clean_text(turn["text"])
                writer.write(json.dumps({
                    "key": f"{dialog_id}_{tag}_{turn['speaker']}_{idx}.json",
                    "source": "empty.wav",
                    "target": target,
                    "keywords": []
                }, ensure_ascii=False) + "\n")
                n_lines += 1
    print(f"{len(files)} dialogs -> {n_lines} utterances saved to {path_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert SDialog JSON dialogs into a training JSONL file.")
    parser.add_argument("path_dialogs", type=str, help="Folder containing dialog_<i>.json files.")
    parser.add_argument("path_output", type=str, help="Output .jsonl file.")
    parser.add_argument("--tag", type=str, default="synthetic",
                        help="String inserted in each utterance key (e.g. the domain name).")
    args = parser.parse_args()
    dialogs_to_jsonl(args.path_dialogs, args.path_output, tag=args.tag)
