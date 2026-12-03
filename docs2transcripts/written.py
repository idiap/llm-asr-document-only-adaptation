# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Documents -> written sentences ("Written" condition).

Turns each Markdown document into a single-speaker "dialog" whose turns are the
document's own sentences (split on . ? ! and newlines), normalized to the ASR
transcription format: uppercased, digits and a few symbols spelled out, and
punctuation removed. No LLM is involved.

Two normalization variants are implemented, both intentionally simple:
  - v1: Markdown "#" -> "NUMBER", "-" -> "DASH"; lines that are empty only after
        normalization are kept as empty turns.
  - v2: "#" and "-" are dropped instead of spelled out; empty turns are removed.

The default (--variant paper) is the setting used in the paper: all documents
normalized with v1 followed by all documents normalized with v2. Use --variant v1 or
--variant v2 to obtain a single normalization.

Example usage:
    python written.py -d ../data/slidespeech/agriculture/documents/ -o output/slidespeech/agriculture/written/
"""

import os
import re
import argparse

from tqdm import tqdm
from sdialog import Dialog, Turn
from main import load_documentation


EMAIL_RE = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
URL_RE = re.compile(r'(?:https?://|www\.)\S+')

PROTECTED_CHAR_MAP = {
    ".": "__DOT__",
    "?": "__QMARK__",
    "!": "__EMARK__",
}

SYMBOL_TO_WORD = {
    "&": " AND ",
    "@": " AT ",
    "%": " PERCENT ",
    "+": " PLUS ",
    "=": " EQUALS ",
    "#": " NUMBER ",
    "/": " SLASH ",
    "-": " DASH ",
}
# v2 does not spell out "#" and "-" (they are then removed as punctuation)
SYMBOL_TO_WORD_V2 = {k: v for k, v in SYMBOL_TO_WORD.items() if k not in ("#", "-")}

DIGIT_TO_WORD = {
    "0": " ZERO ",
    "1": " ONE ",
    "2": " TWO ",
    "3": " THREE ",
    "4": " FOUR ",
    "5": " FIVE ",
    "6": " SIX ",
    "7": " SEVEN ",
    "8": " EIGHT ",
    "9": " NINE ",
}


def normalize_text(text, symbol_to_word=SYMBOL_TO_WORD):
    text = text.upper()

    for symbol, spoken in symbol_to_word.items():
        text = text.replace(symbol, spoken)

    for digit, spoken in DIGIT_TO_WORD.items():
        text = text.replace(digit, spoken)

    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def _protect_sentence_chars_in_special_tokens(text):
    def _protect_match(match):
        token = match.group(0)
        for char, placeholder in PROTECTED_CHAR_MAP.items():
            token = token.replace(char, placeholder)
        return token

    text = EMAIL_RE.sub(_protect_match, text)
    text = URL_RE.sub(_protect_match, text)
    return text


def _restore_protected_chars(text):
    for char, placeholder in PROTECTED_CHAR_MAP.items():
        text = text.replace(placeholder, char)
    return text


def doc2dialog(doc, variant="v1"):
    protected_doc = _protect_sentence_chars_in_special_tokens(doc)
    sentences = re.split(r'[.?!\n]', protected_doc)
    if variant == "v1":
        turns = [Turn(text=normalize_text(_restore_protected_chars(sentence)), speaker="AGENT")
                 for sentence in sentences
                 if sentence.strip()]
    elif variant == "v2":
        turns = [Turn(text=normalized_sentence, speaker="AGENT")
                 for sentence in sentences
                 if (normalized_sentence := normalize_text(_restore_protected_chars(sentence),
                                                           symbol_to_word=SYMBOL_TO_WORD_V2))]
    else:
        raise ValueError(f"Unknown variant '{variant}' (expected 'v1' or 'v2')")
    return Dialog(turns=turns)


def load_documentation_as_dialogs(path, variant="paper"):
    docs = load_documentation(path)
    if variant == "paper":
        return [doc2dialog(doc, "v1") for doc in docs] + [doc2dialog(doc, "v2") for doc in docs]
    return [doc2dialog(doc, variant) for doc in docs]


def parse_args():
    parser = argparse.ArgumentParser(description="Convert documentation files into dialog JSON files")
    parser.add_argument(
        "-d", "--path-documentation",
        type=str,
        required=True,
        help="Path to the documentation folder (expected layout: <path>/<topic>/<doc>.md)"
    )
    parser.add_argument(
        "-o", "--path-output",
        type=str,
        required=True,
        help="Path to the output folder (one dialog_<i>.json per document and variant)"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="paper",
        choices=["paper", "v1", "v2"],
        help="Normalization variant (default: 'paper' = v1 followed by v2, the setting used in the paper)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dialogs = load_documentation_as_dialogs(args.path_documentation, variant=args.variant)

    os.makedirs(args.path_output, exist_ok=True)
    for ix, dialog in enumerate(tqdm(dialogs, desc="Processing dialogs")):
        dialog.to_file(os.path.join(args.path_output, f"dialog_{ix}.json"))
