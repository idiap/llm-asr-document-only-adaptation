# SPDX-FileCopyrightText: Copyright © 2023 Idiap Research Institute
# SPDX-FileCopyrightText: Copyright © 2021 Alexander Hoyle
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
spaCy pipeline components that detect and merge multi-word phrases.

This script is almost an exact copy of `https://github.com/ahoho/topics/blob/dev/soup_nuts/phrases.py`.
Copyright (c) 2021 Alexander Hoyle under MIT License.
"""
import logging

from collections.abc import Iterable
from typing import Optional

from gensim.models import Phrases

from spacy.language import Language
from spacy.tokens import Doc, Span
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans
from spacy.lang.en.stop_words import STOP_WORDS

logger = logging.getLogger(__name__)


@Language.factory(
    "match_phrases",
    default_config={
        "case_sensitive": True,
    },
)
def make_phrase_matcher(
    nlp: Language,
    name: str,
    *,
    phrases: Iterable[str],
    case_sensitive: bool = True,
):
    return PipedPhraseMatcher(nlp, phrases, case_sensitive)


class PipedPhraseMatcher:
    def __init__(
        self,
        nlp: Language,
        phrases: Iterable[str],
        case_sensitive: bool = True,
    ):
        """
        Basically a "custom" NER pipeline relying on a predefined phraselist.

        If these are to take priority (in case of span overlap), run before standard NER.

        `case_sensitive` determines whether we lowercase
        when checking for membership in `phrases`

        Borrowed from spacy.io/usage/rule-based-matching#phrasematcher
        """
        self.matcher = PhraseMatcher(nlp.vocab, attr="ORTH" if case_sensitive else "LOWER")
        patterns = [nlp.make_doc(c.replace("_", " ")) for c in phrases]
        self.matcher.add("phrase_list", patterns)

    def __call__(self, doc: Doc) -> Doc:
        ents = [
            Span(doc, start=s, end=e, label="PHRASE") for _, s, e in self.matcher(doc)
        ]
        ents = filter_spans(ents)
        doc.set_ents(ents)
        return doc

    def update_phrases(self, nlp: Language, phrases: Iterable[str], case_sensitive: bool = True):
        self.matcher = PhraseMatcher(nlp.vocab, attr="ORTH" if case_sensitive else "LOWER")
        self.matcher.add("phrase_list", [nlp.make_doc(c.replace("_", " ")) for c in phrases])


@Language.factory(
    "merge_phrases",
    default_config={
        "stopwords": STOP_WORDS,
        "filter_entities": {"PERSON", "FACILITY", "GPE", "LOC", "PHRASE"},
        "max_phrase_len": None,
    },
    retokenizes=True,
)
def make_phrase_merger(
    nlp: Language,
    name: str,
    *,
    stopwords: Optional[list[str]] = None,
    filter_entities: Optional[list[str]] = None,
    max_phrase_len: Optional[int] = None,
):
    return PhraseMerger(stopwords, filter_entities, max_phrase_len)


class PhraseMerger:
    """
    Merge together detected entities and noun phrases discovered earlier in the pipeline

    Either `ner`, `match_phrases`, or [`tagger`, `parser`] (for noun chunks) required.
    """
    def __init__(
        self,
        stopwords: Optional[list[str]] = None,
        filter_entities: Optional[list[str]] = None,
        max_phrase_len: Optional[int] = None,
    ):
        """
        Stopwords and entity labels are preferred as sets since lookup is O(1).
        """
        self.update(stopwords, filter_entities, max_phrase_len)

    def __call__(self, doc: Doc) -> Doc:
        """
        Slightly modified from spacy.pipeline.function.merge_entities to accommodate
        stopword trimming.
        """
        with doc.retokenize() as retokenizer:
            # Merge discovered entities / noun chunks.
            # Ones found via `PipedPhraseMatcher` have label "PHRASE"
            ents = [
                ent for ent in doc.ents
                if len(ent) > 1 and self.filter_entities is None or ent.label_ in self.filter_entities
            ]
            custom = set(tok.i for ent in ents for tok in ent if ent.label_ == "PHRASE")

            noun_chunks = []
            if doc.has_annotation("DEP"):
                # ensure precedence of PHRASE phrases
                noun_chunks = [
                    noun for noun in doc.noun_chunks
                    if len(noun) > 1 and not any(tok.i in custom for tok in noun)
                ]

            # eliminate overlapping spans, keeping the longest
            # NB that, given earlier filtering, PHRASE phrases should never be subsumed/
            # broken up
            phrases = filter_spans(ents + noun_chunks)
            for phrase in phrases:
                attrs = {
                    "tag": phrase.root.tag,
                    "dep": phrase.root.dep,
                    "ent_type": phrase.label,
                }
                # need to trim leading stopwords
                if phrase.label_ != "PHRASE":
                    while len(phrase) > 1 and (phrase[0].lower_ in self.stopwords or phrase[0].is_punct):
                        phrase = phrase[1:]
                    # NPs and entities are typically head-final
                    while len(phrase) > 1 and phrase[-1].is_punct:
                        phrase = phrase[:-1]

                if phrase.label_ == "PHRASE" or (1 <= phrase.text.count(" ") < self.max_phrase_len):
                    retokenizer.merge(phrase, attrs=attrs)

        return doc

    def update(
        self,
        stopwords: Optional[list[str]] = None,
        filter_entities: Optional[list[str]] = None,
        max_phrase_len: Optional[int] = None,
    ):
        self.stopwords = set(stopwords) if stopwords else set()
        self.filter_entities = set(filter_entities) if filter_entities else None
        self.max_phrase_len = max_phrase_len or float("inf")
