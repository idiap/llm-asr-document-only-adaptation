# SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Text loading and preprocessing (normalization, tokenization, lemmatization, phrase detection)
used before topic clustering.
"""
import re
import json
import spacy
import logging
import tempfile
import unicodedata
import contractions
import pandas as pd

from tqdm import tqdm
from re import Pattern
from pathlib import Path
from joblib import Memory  # for cache
from spacy.tokens import Token
from spacy.language import Language
from collections.abc import Iterable
from names_dataset import NameDataset  # pip install names-dataset
from typing import Any, Union, Optional
from collections.abc import Iterable, Iterator
from spacy.lang.en.stop_words import STOP_WORDS
from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer

from .pipe_components import Phrases
from .util import hashable_args

logger = logging.getLogger(__name__)

TOKEN_TYPE_REGEX = {
    "DATE": r"\d{1,4}[/]\d{1,4}[/]\d{1,4}",
    "MONEY": r"(?:€|\$)\s*(?:\d+(,\d+)*(\.\d+)?)",
    "USER_NAME": r"@[\w_.]{3,}",
    "PHONE_NUM": r"(?:\+?(\d{1,3}))?[-. (]*(\d{3})[-. )]*(\d{3})[-. ]*(\d{4})(?: *x(\d+))?",
    "SSN": r"(?!219-09-9999|078-05-1120)(?!666|000|9\d{2})\d{3}-(?!00)\d{2}-(?!0{4})\d{4}|(?!219099999|078051120)(?!666|000|9\d{2})\d{3}(?!00)\d{2}(?!0{4})\d{4}",  # Social Security Number
    "CREDIT_CARD": r"(4[0-9]{12}(?:[0-9]{3})?|(?:5[1-5][0-9]{2}|222[1-9]|22[3-9][0-9]|2[3-6][0-9]{2}|27[01][0-9]|2720)[0-9]{12}|3[47][0-9]{13}|3(?:0[0-5]|[68][0-9])[0-9]{11}|6(?:011|5[0-9]{2})[0-9]{12}|(?:2131|1800|35\d{3})\d{11})"
}
TOKEN_TYPES = list(TOKEN_TYPE_REGEX.keys()) + ["NUM", "URL", "EMAIL", "NAME"]
REGEX_WORD_BOUNDARY = r"(?:(?<!\w)|^)(?:%s)(?:(?!\w)|$)"
REPLACE_ACTIONS = ["replace", "remove", "add"]
PHRASE_ACTIONS = ["replace", "add"]
MAP_STEMMER = {
    "porter": PorterStemmer,
    "snowball": SnowballStemmer,
    "lancaster": LancasterStemmer
}

SPACY_DISABLED_PIPE_COMPONENTS = ['lemmatizer', 'ner', 'tagger', 'parser', 'tok2vec', 'attribute_ruler']
SPACY_LANGUAGE2CODE_MAP = {
    "catalan": "ca",
    "chinese": "zh",
    "croatian": "hr",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "lithuanian": "lt",
    "macedonian": "mk",
    "multi-language": "xx",
    "norwegian bokmål": "nb",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "ukrainian": "uk",
}
SPACY_CODE2LANGUAGE_MAP = {
    "ca": "catalan",
    "zh": "chinese",
    "hr": "croatian",
    "da": "danish",
    "nl": "dutch",
    "en": "english",
    "fi": "finnish",
    "fr": "french",
    "de": "german",
    "el": "greek",
    "it": "italian",
    "ja": "japanese",
    "ko": "korean",
    "lt": "lithuanian",
    "mk": "macedonian",
    "xx": "multi-language",
    "nb": "norwegian bokmål",
    "pl": "polish",
    "pt": "portuguese",
    "ro": "romanian",
    "ru": "russian",
    "es": "spanish",
    "sv": "swedish",
    "uk": "ukrainian",
}
SPACY_LANGUAGES_CORE_WEB = ["en", "zh"]
SPACY_MODEL_SIZE = "md"
SPACY_MODEL_CORE_WEB = "%s_core_web_%s"
SPACY_MODEL_CORE_NEWS = "%s_core_news_%s"
SPACY_MODEL_MULTILINGUAL = "xx_ent_wiki_sm"  # "xx_ent_wiki_%s"

disk_cache = Memory(tempfile.gettempdir(), verbose=0)


def get_ngrams(tokens: list[str], min_n: int, max_n: int) -> list[str]:
    """
    Create all ngrams from `tokens` where n is between `min_n`, `max_n`, inclusive.
    """
    return [
        "_".join(tokens[i : i + n])
        for n in range(min_n, max_n + 1)
        for i in range(len(tokens) - n + 1)
    ]


def normalize_unicode_docs(docs: Iterable[str]) -> Iterable[str]:
    for doc in docs:
        yield unicodedata.normalize('NFKD', doc).encode('ASCII', 'ignore').decode('utf8')


def remove_short_lines_docs(docs: Iterable[str], token_regex: str, min_n_tokens: int) -> Iterable[str]:
    for doc in docs:
        yield '\n'.join([line for line in doc.split('\n') if len(token_regex.findall(line)) > min_n_tokens])


def expand_contraction_docs(docs: Iterable[str]) -> Iterable[str]:
    """ Expand contractions in the text of the provided docs"""
    for doc in docs:
        yield contractions.fix(doc)


def match_by_named_regex_docs(docs: Iterable[str], regex_add: str, regex_replace: str, regex_remove: str) -> Iterable[str]:
    for doc in docs:
        if regex_remove:
            doc = re.sub(regex_remove, '', doc, flags=re.UNICODE|re.IGNORECASE)
        if regex_replace:
            doc = re.sub(regex_replace, lambda m: m.lastgroup, doc, flags=re.UNICODE|re.IGNORECASE)
        if regex_add:
            doc = re.sub(regex_add, lambda m: f"{m.group(m.lastgroup)} {m.lastgroup}", doc, flags=re.UNICODE|re.IGNORECASE)

        yield doc


class DataLoader:
    @staticmethod
    def read_docs_lazy(
        paths: Union[Union[Path, str], list[Union[Path, str]]],
        lines_are_documents: bool = True,
        max_doc_size: Optional[int] = None,
        encoding: str = "utf-8",
        return_only_text: bool = True
    ) -> Iterator[tuple[str, dict]]:
        """
        Lazily read in contents of files.
        """
        if isinstance(paths, (Path, str)):
            paths = [paths]

        for path in paths:
            with open(path, "r", encoding=encoding) as infile:
                if lines_are_documents:
                    for i, text in enumerate(infile):
                        text = text.strip()
                        if text:
                            text = DataLoader._truncate_and_clean_doc(text, max_doc_size)
                            yield text if return_only_text else text, {"id": f"{path}:{i:09}"}
                else:
                    text = infile.read().strip()
                    if text:
                        text = DataLoader._truncate_and_clean_doc(text, max_doc_size)
                        yield text if return_only_text else text, {"id": f"{path}"}

    @staticmethod
    def read_docs(
        paths: Union[Union[Path, str], list[Union[Path, str]]],
        lines_are_documents: bool = True,
        max_doc_size: Optional[int] = None,
        encoding: str = "utf-8",
        return_only_text: bool = True
    ) -> Iterator[tuple[str, dict]]:
        """
        Read in contents of files.
        """
        return [doc for doc in DataLoader.read_docs_lazy(paths, lines_are_documents, max_doc_size, encoding, return_only_text)]

    @staticmethod
    def read_jsonl_lazy(
        paths: Union[Union[Path, str], list[Union[Path, str]]],
        text_key: str = "text",
        id_key: Optional[str] = None,
        other_keys: Optional[list[str]] = None,
        max_doc_size: Optional[int] = None,
        encoding: str = "utf-8",
        return_only_text: bool = True
    ) -> Iterator[tuple[str, dict]]:
        """
        Lazily read in contents of jsonlist files.
        """
        if isinstance(paths, (Path, str)):
            paths = [paths]

        for path in paths:
            with open(path, "r", encoding=encoding) as infile:
                for i, line in enumerate(infile):
                    if line:
                        data = json.loads(line)
                        text = DataLoader._truncate_and_clean_doc(data[text_key], max_doc_size)
                        if return_only_text:
                            output = text
                        else:
                            id = str(data[id_key]) if id_key else f"{path}:{i:09}"
                            metadata = {"id": id}
                            if other_keys is not None:
                                metadata.update({k: data[k] for k in other_keys})
                            output = text, metadata

                        yield output

    @staticmethod
    def read_jsonl(
        paths: Union[Union[Path, str], list[Union[Path, str]]],
        text_key: str = "text",
        id_key: Optional[str] = None,
        other_keys: Optional[list[str]] = None,
        max_doc_size: Optional[int] = None,
        encoding: str = "utf-8",
        return_only_text: bool = True
    ) -> Iterator[tuple[str, dict]]:
        """
        Read in contents of jsonlist files.
        """
        return [doc for doc in DataLoader.read_jsonl_lazy(paths, text_key, id_key, other_keys, max_doc_size, encoding, return_only_text)]

    @staticmethod
    def read_csv_lazy(
        paths: Union[Union[Path, str], list[Union[Path, str]]],
        text_key: str = "text",
        id_key: Optional[str] = None,
        other_keys: Optional[list[str]] = None,
        max_doc_size: Optional[int] = None,
        encoding: str = "utf-8",
        return_only_text: bool = None
    ) -> Union[list[Union[str, tuple[str, dict]]], Iterator[Union[str, tuple[str, dict]]]]:
        """
        Lazily read in contents of csv files.
        """
        if isinstance(paths, (Path, str)):
            paths = [paths]

        if return_only_text is None:
            return_only_text = id_key is None

        for path in paths:
            df = pd.read_csv(path, encoding=encoding, dtype={text_key: str})
            df.columns = df.columns.str.lower()
            df.dropna(inplace=True, subset=text_key)

            for i, row in df.iterrows():
                id = str(row[id_key]) if id_key else f"{path}:{i:09}"
                text = DataLoader._truncate_and_clean_doc(row[text_key], max_doc_size)

                if return_only_text:
                    output = text
                else:
                    metadata = {"id": id}
                    if other_keys is not None:
                        metadata.update({k: row[k] for k in other_keys})
                    output = text, metadata

                yield output

    @staticmethod
    def read_csv(
        paths: Union[Union[Path, str], list[Union[Path, str]]],
        text_key: str = "text",
        id_key: Optional[str] = None,
        other_keys: Optional[list[str]] = None,
        max_doc_size: Optional[int] = None,
        encoding: str = "utf-8",
        return_only_text: bool = None
    ) -> Union[list[Union[str, tuple[str, dict]]], Iterator[Union[str, tuple[str, dict]]]]:
        """
        read in contents of csv files.
        """
        return [doc for doc in DataLoader.read_csv_lazy(paths, text_key, id_key, other_keys, max_doc_size, encoding, return_only_text)]

    @staticmethod
    def _truncate_and_clean_doc(
        doc: str,
        max_len: Optional[int] = None,
    ) -> str:
        """
        Truncate a document to max_len by the rough number of tokens
        """
        doc = re.sub(r"\s+", " ", doc.strip()) # remove linebreaks and extra spaces
        if not max_len:
            return doc
        if len(doc.split()) > max_len:
            doc = " ".join(doc.split()[:max_len])
            return doc
        return doc




class TextPreprocessor():
    def __init__(
        self,
        # base model / language
        language: Optional[str] = "english",
        spacy_model: Union[Language, str] = None,  # 'en_core_web_md', if None load default model given the provided language

        # common
        token_regex: Optional[str] = "alphanum",
        only_language_tokens: Union[bool, Iterable[str]] = False,
        ngram_range: tuple[int, int] = (1, 1),
        vocabulary: Optional[Iterable[str]] = None,
        stopwords: Optional[Union[str, Iterable[str]]] = None,  # None, "auto", or list of strings
        min_chars: Optional[int] = 0,  # minimum nbr of allowed chars per token
        min_tokens: Optional[int] = 0,  # minimum nbr of allowed tokens per line

        # transformations
        lowercase: bool = True,
        lemmatize: bool = False,
        stem: Optional[Union[str, bool]] = False,
        normalize_unicode: bool = True,
        expand_contraction: bool = False,

        # phrases
        phrases_entities: bool = False,
        phrases_entities_filter: Optional[list[str]] = None,
        phrases_noun_chunks: bool = False,
        phrases_list: Optional[Iterable[str]] = None,
        phrase_action: Optional[str] = "replace",  # "replace", "add"

        # matching
        match_by_entities: Optional[Union[list[str], str]] = None,
        match_by_regex: Optional[dict] = None,
        match_by_type: Optional[Union[list[str], str]] = None,  #"all",
        match_action: Optional[dict] = None,  # {match_name:action} action: "replace", "remove", "add"
        match_action_default: Optional[str] = "replace",  # "replace", "remove", "add"

        # computation
        n_process: int = 1
    ) -> None:
        """
        `token_regex`: How to retain tokens:
            - `alpha`: keep anything containing at least one letter.
            - `alphanum`: keep alphanumeric
            - `wordlike`: keep alphanumeric but eliminating words with all numbers,
                          or punctuation outside of hyphens, periods, and underscores.
            - `all`: do not filter
            - other values will be interpreted as regex.
        `only_language_tokens`: whether or not only keep words that belong to the provided language (default: False).
                                If a list of words is passed, then only words whose lemma are in the provided list will be kept.
        `match_by_entities`:
            - `all`
            - List of entity names.
        `stem` bool or string with the name of the stemmer to use.
            - `porter`
            - `snowball`
            - `lancaster`
            - If True the `porter` will be selected by default.
        """
        if stem == True:
            stem = "porter"

        if phrase_action not in REPLACE_ACTIONS:
            raise ValueError(f"`phrase_action` value must be a valid action. Valid action values are: {', '.join(PHRASE_ACTIONS)}")
        if phrases_list:
            phrases_list = [re.sub(r"\s+", "_", ph) for ph in phrases_list]

        if token_regex == "alpha":
            token_regex = re.compile(r"[a-zA-Z]+")
        elif token_regex == "alphanum":
            token_regex = re.compile(r"\w+", flags=re.UNICODE|re.IGNORECASE)
        elif token_regex == "wordlike":
            token_regex = re.compile(r"^[\w-]*[a-zA-Z][\w-]*$", flags=re.UNICODE|re.IGNORECASE)
        elif token_regex == "all":
            token_regex = None
        elif not isinstance(token_regex, Pattern):
            token_regex = re.compile(token_regex, flags=re.UNICODE|re.IGNORECASE)

        if normalize_unicode:
            if vocabulary: vocabulary = list(normalize_unicode_docs(vocabulary))
            if stopwords and stopwords != "auto": stopwords = list(normalize_unicode_docs(stopwords))
            if phrases_list: phrases_list = list(normalize_unicode_docs(phrases_list))

        if language:
            language = language.lower()
            if language not in set(SPACY_LANGUAGE2CODE_MAP.keys()).union(set(SPACY_LANGUAGE2CODE_MAP.values())):
                raise ValueError(f"`language` must be one of the supported languages by Spacy. Supported languages: {', '.join([f'{k} ({v})' for k, v in SPACY_LANGUAGE2CODE_MAP.items()])}")
            if len(language) != 2:
                language = SPACY_LANGUAGE2CODE_MAP[language]

        if not spacy_model:
            if language == "xx":
                spacy_model = SPACY_MODEL_MULTILINGUAL  # % SPACY_MODEL_SIZE
            elif language in SPACY_LANGUAGES_CORE_WEB:
                spacy_model = SPACY_MODEL_CORE_WEB % (language, SPACY_MODEL_SIZE)
            else:
                spacy_model = SPACY_MODEL_CORE_NEWS % (language, SPACY_MODEL_SIZE)

        # initialize the spacy model if it's not already
        self.spacy_model = self.__create_pipeline__(
            spacy_model=spacy_model,
            detect_entities=phrases_entities,
            detect_noun_chunks=phrases_noun_chunks,
            lemmatize=lemmatize,
            phrases=phrases_list,
            filter_entities=phrases_entities_filter,
            only_language_tokens=only_language_tokens,
            # match_by_entities=match_by_entities,
        )
        self.language = self.spacy_model.meta["lang"]

        if stem and stem in MAP_STEMMER:
            if stem != "snowball":
                stem = MAP_STEMMER[stem]()
            else:
                model_lang = SPACY_CODE2LANGUAGE_MAP[self.language]
                if model_lang in MAP_STEMMER[stem].languages:
                    stem = MAP_STEMMER[stem](model_lang)
                else:
                    raise ValueError(f"`stem=snowball` argument was given but the selected model has a language ({model_lang}) not supported by Snowball. "
                                     "Supported languages by Snowball are: {', '.join(MAP_STEMMER[stem].languages)}")
        elif stem:
            raise ValueError(f"`stem` argument must contain supported stemmers. Supported stemmers: {', '.join(MAP_STEMMER)}")

        valid_entity_names = self.spacy_model.get_pipe("ner").labels
        if phrases_entities_filter and any(e not in valid_entity_names for e in phrases_entities_filter if e != "PHRASE"):
            raise ValueError(f"`phrases_entities_filter` argument must contain valid entity names. Valid names: {', '.join(valid_entity_names)}")

        if match_by_entities == "all":
            match_by_entities = valid_entity_names

        if match_by_type:
            if match_by_type == "all":
                match_by_type = [tt for tt in TOKEN_TYPES if tt != "NAME"]  # "NAME" is database-lookup time-consuming and not accurate...
            elif not isinstance(match_by_type, Iterable) or any(tt not in TOKEN_TYPES for tt in match_by_type):
                raise ValueError(f"`match_by_type` argument must contain valid token types. Valid token types: {', '.join(TOKEN_TYPES)}")
        else:
            match_by_type = {}

        if match_by_regex is None:
            match_by_regex = {}
        elif type(match_by_regex) != dict:
            raise ValueError(f"`match_by_regex` must be a dictionaty containing (token name, pattern) pairs.")

        if match_action_default not in REPLACE_ACTIONS:
            raise ValueError(f"`match_action_default` value must be a valid action. Valid action values are: {', '.join(REPLACE_ACTIONS)}")

        for name in TOKEN_TYPE_REGEX:
            if name in match_by_type:
                match_by_type.remove(name)
                # if it's already overwritten by the user, just skip
                if name not in match_by_regex:
                    match_by_regex[name] = TOKEN_TYPE_REGEX[name]

        match_by_regex_action = {"replace": {}, "add": {}, "remove": {}}
        for match_name in list(match_by_regex.keys()):
            if match_action and match_name in match_action:
                match_by_regex_action[match_action[match_name]][match_name] = match_by_regex[match_name]

                del match_by_regex[match_name]

        match_by_regex_action[match_action_default].update(match_by_regex)

        if stopwords == "auto":
            stopwords = self.spacy_model.Defaults.stop_words

        self._name_dataset = NameDataset() if "NAME" in match_by_type else None

        self.token_regex = token_regex
        self.ngram_range = ngram_range
        self.vocabulary = set(vocabulary) if vocabulary is not None else vocabulary
        self.stopwords = stopwords
        self.min_chars = min_chars
        self.min_tokens = min_tokens
        if only_language_tokens:
            if isinstance(only_language_tokens, Iterable):
                self.lang_vocab = only_language_tokens
            else:
                import nltk
                nltk.download('words')
                self.lang_vocab = set(map(str.lower, nltk.corpus.words.words(self.language)))
        else:
            self.lang_vocab = None

        self.lemmatize = lemmatize
        self.stemmer = stem
        self.lowercase = lowercase
        self.normalize_unicode = normalize_unicode
        self.expand_contraction = expand_contraction

        self.phrases_double_count = phrase_action == "add"
        self.phrases_list = set(phrases_list) if phrases_list is not None else phrases_list
        self.phrases_auto = None
        self.phrases_entities_filter = phrases_entities_filter  # we stored for later in case of `learn_autophrases()` is used.

        self.match_by_entities = match_by_entities
        self.match_by_type = match_by_type
        self.match_action = match_action
        self.match_action_default = match_action_default
        self._match_regex_add = REGEX_WORD_BOUNDARY % '|'.join([r"(?P<%s>%s)" % kv for kv in match_by_regex_action["add"].items()]) if match_by_regex_action["add"] else None
        self._match_regex_replace = REGEX_WORD_BOUNDARY % '|'.join([r"(?P<%s>%s)" % kv for kv in match_by_regex_action["replace"].items()]) if match_by_regex_action["replace"] else None
        self._match_regex_remove = REGEX_WORD_BOUNDARY % '|'.join([r"(?:%s)" % v for _, v in match_by_regex_action["remove"].items()]) if match_by_regex_action["remove"] else None

        self.n_process = n_process

        # augment vocabulary with any given phrases
        if self.vocabulary:
            if self.phrases_list:
                self.vocabulary |= self.phrases_list
            if self.lowercase:
                self.vocabulary = {v.lower() for v in self.vocabulary}

    def __str__(self) -> str:
        # Phrases<0 vocab, min_count=5, threshold=10.0, max_vocab_size=40000000>
        return f"TextPreprocessor<spacy_pipeline={', '.join(self.spacy_model.pipe_names)}>"

    def __create_pipeline__(
        self,
        spacy_model: str = "en_core_web_sm",
        detect_entities: bool = False,
        detect_noun_chunks: bool = False,
        case_sensitive: bool = False,
        lemmatize: bool = False,
        phrases: Optional[Iterable[str]] = None,
        phrase_stopwords: Optional[Iterable[str]] = None,
        max_phrase_len: Optional[int] = None,
        filter_entities: Optional[list[str]] = None,
        only_language_tokens: Optional[bool] = False
    ) -> Language:
        """
        Create the tokenization pipeline. The main changes come with phrase detection.

        `case_sensitive` determines whether `phrases` are matched exactly

        `phrase_stopwords` specifies words (stopword-like) that can exist inside a phrase
        but not on either side of it: `statue_of_liberty` but not `the_statue_of_liberty`
        """
        # initialize the spacy model if it's not already
        if isinstance(spacy_model, str):
            try:
                nlp = spacy.load(spacy_model, disable=SPACY_DISABLED_PIPE_COMPONENTS)
            except OSError:
                print(f"Please, download first the required Spicy pipeline with, then tray: `python -m spacy download {spacy_model}`")
                print("Then, try again.")
                exit()
                # os.system(f"python -m spacy download {spacy_model}")
                # nlp = spacy.load(spacy_model, disable=SPACY_DISABLED_PIPE_COMPONENTS)
        elif isinstance(spacy_model, Language):
            nlp = spacy_model
            any_phrases = detect_entities or detect_noun_chunks or phrases
            if any_phrases and "merge_phrases" not in spacy_model.pipe_names:
                logger.warn(
                    "Your `spacy_model` is missing the `merge_phrases` pipe but `phrases`, "
                    "`detect_entities`, or `detect_noun_chunks` is in use. Phrases will not "
                    "be included in tokenization. "
                )
        else:
            raise ValueError("`spacy_model` must be a spaCy pipeline object or a string with the name of the spaCy pipeline (e.g. 'en_core_web_sm').")

        if lemmatize or only_language_tokens:
            nlp.enable_pipe("attribute_ruler")
            if "tok2vec" in nlp.component_names:
                nlp.enable_pipe("tok2vec")
            if "tagger" in nlp.component_names:
                nlp.enable_pipe("tagger")
            if "lemmatizer" in nlp.component_names:
                nlp.enable_pipe("lemmatizer")

        # setup phrase detection
        if detect_entities:
            nlp.enable_pipe("ner")
        if detect_noun_chunks:
            nlp.enable_pipe("tok2vec")
            if "tagger" in nlp.component_names:
                nlp.enable_pipe("tagger")
            nlp.enable_pipe("attribute_ruler")
            nlp.enable_pipe("parser")
        if phrases:
            # we want custom phrases detected before NER, in case of overlap
            nlp.add_pipe(
                "match_phrases",
                config={"phrases": phrases, "case_sensitive": case_sensitive},
                before="ner",
            )

        any_phrases = detect_entities or detect_noun_chunks or phrases
        if any_phrases:
            # if it is None, then all entities are kept anyway in `merge_phrases`
            if filter_entities is not None:
                filter_entities.append("PHRASE")
            nlp.add_pipe(
                "merge_phrases",
                config={
                    "stopwords": list(phrase_stopwords) if phrase_stopwords else None,
                    "filter_entities": filter_entities,
                    "max_phrase_len": max_phrase_len, # will not impact custom phrases
                },
            )

        return nlp

    @hashable_args
    @disk_cache.cache
    def learn_autophrases(
        self,
        dataset: Iterable[str],

        passes: int = 1,
        case_sensitive: bool = False,
        phrase_stopwords: Optional[Iterable[str]] = None,
        min_count: int = 5,
        threshold: float = 20.0,
        max_vocab_size: int = 40_000_000,
        connector_words: Optional[Iterable[str]] = ENGLISH_CONNECTOR_WORDS | STOP_WORDS,
        max_phrase_len: Optional[int] = None,
        show_progress: Optional[bool] = False
    ) -> Iterable[str]:
        """
        `case_sensitive` determines whether `phrases` are matched exactly

        `phrase_stopwords` specifies words (stopword-like) that can exist inside a phrase
        but not on either side of it: `statue_of_liberty` but not `the_statue_of_liberty`
        """
        logger.info(f"Learning common phrases from the provided dataset")
        connector_words = frozenset(connector_words) if connector_words else frozenset()

        detected_phrases = None
        for i in range(passes):
            logger.info(f"On pass {i} of {passes}")

            # reinitialize the generator and spacy model
            pp = TextPreprocessor(
                spacy_model="_".join(map(self.spacy_model.meta.get, ["lang", "name"])),
                lemmatize=False,
                normalize_unicode=self.normalize_unicode,
                phrases_entities=False,
                phrases_noun_chunks=False,
                phrases_list=detected_phrases,
                lowercase=self.lowercase,
                token_regex=self.token_regex,
                n_process=self.n_process,
                phrase_action="replace",
                stopwords=None, # do not delete until doing connection below
            )

            doc_tokens = pp.process(dataset, output_as_tokens=True)

            phraser = Phrases(
                tqdm(doc_tokens, total=len(dataset), desc="Detecting phrases") if show_progress else doc_tokens,
                delimiter="~",
                min_count=min_count,
                threshold=threshold,
                max_vocab_size=max_vocab_size,
                progress_per=float("inf"),
                connector_words=connector_words,
            )

            # for future passes
            detected_phrases = [w.replace("~", "_") for w in phraser.export_phrases()]

        if max_phrase_len:
            detected_phrases = [p for p in detected_phrases if p.count("_") + 1 <= max_phrase_len]

        self.phrases_auto = set(detected_phrases)

        # augment vocabulary with any given phrases
        if self.vocabulary:
            if self.phrases_auto:
                self.vocabulary |= self.phrases_auto
            if self.lowercase:
                self.vocabulary = {w.lower() for w in self.vocabulary}

        if self.phrases_auto:
            if "match_phrases" not in self.spacy_model.pipe_names:
                # we want custom phrases detected before NER, in case of overlap
                self.spacy_model.add_pipe(
                    "match_phrases",
                    config={"phrases": list(self.phrases_auto), "case_sensitive": case_sensitive},
                    before="ner",
                )
            else:
                mp = self.spacy_model.get_pipe("match_phrases")
                mp.update_phrases(self.spacy_model, self.phrases_list.union(self.phrases_auto), case_sensitive)

            if "merge_phrases" not in self.spacy_model.pipe_names:
                # if it is None, then all entities are kept anyway in `merge_phrases`
                if self.phrases_entities_filter is not None:
                    self.phrases_entities_filter.append("PHRASE")
                self.spacy_model.add_pipe(
                    "merge_phrases",
                    config={
                        "stopwords": list(phrase_stopwords) if phrase_stopwords else None,
                        "filter_entities": self.phrases_entities_filter,
                        "max_phrase_len": max_phrase_len, # will not impact custom phrases
                    },
                )
            else:
                mp = self.spacy_model.get_pipe("merge_phrases")
                mp.update(stopwords=phrase_stopwords, filter_entities=self.phrases_entities_filter, max_phrase_len=max_phrase_len)

        return self.phrases_auto

    def process_lazy(self, docs: Union[Iterable[str], str], output_as_tokens: bool = False) -> Any:

        if type(docs) == str:
            docs = [docs]

        def lexeme_to_string(x: Token) -> str:
            text = x.text.strip()
            if " " not in text:
                if self.lemmatize:
                    text = x.lemma_  # lemma_ may contain multiple words (e.g. "dame" -> "dar yo")
                if self.stemmer:
                    text = self.stemmer.stem(text)
                return (*text.split(" "), )
            elif self.phrases_double_count:
                return (text.replace(" ", "_"), *text.split(" "))
            return (text.replace(" ", "_"), )

        # how to convert `spacy.tokens.Token` to tuples of strings
        def to_string(x: Token) -> Union[tuple[str, str], tuple[str]]:
            match_value = None
            if self.match_by_type:
                for tt in self.match_by_type:
                    if tt == "URL" and x.like_url:
                        match_value = "URL"
                        break
                    if tt == "NUM" and x.like_num:
                        match_value = "NUM"
                        break
                    if tt == "EMAIL" and x.like_email:
                        match_value = "EMAIL"
                        break
                    if tt == "NAME":
                        res = self._name_dataset.search(x.text)
                        if res["first_name"] or res["last_name"]:
                            match_value = "NAME"
                            break

            if match_value is None and self.match_by_entities and x.ent_type_ in self.match_by_entities:
                match_value = x.ent_type_

            if match_value is not None:
                match_action = self.match_action[match_value] if match_value in self.match_action else self.match_action_default

                if match_action == "replace":
                    return (match_value, )
                elif match_action == "add":
                    return (*lexeme_to_string(x), match_value, )
                else:  # if match_action == "remove"
                    return ''  # empty iterable

            return lexeme_to_string(x)

        # determine which tokens will be retained
        def to_keep(x: str, token: Token = None) -> bool:
            if self.vocabulary:
                return x in self.vocabulary
            if self.min_chars and len(x) <= self.min_chars:
                return False
            if self.stopwords and x in self.stopwords:
                return False
                # if self.lang_vocab and token.is_alpha and token.pos_ != 'PROPN' and token.lemma_ not in self.lang_vocab:
            if self.lang_vocab and (token.is_sent_start or not token.is_title) and not token.is_upper and (token.is_oov or (not token.is_digit and token.lemma_ not in self.lang_vocab)):
                return  False
            if self.token_regex:
                return self.token_regex.search(x)
            return True

        # send through the pipe
        if self.normalize_unicode:
            docs = normalize_unicode_docs(docs)
        if self.min_tokens > 0:
            docs = remove_short_lines_docs(docs, self.token_regex, self.min_tokens)
        if self.expand_contraction:
            docs = expand_contraction_docs(docs)
        if self._match_regex_add or self._match_regex_replace or self._match_regex_remove:
            docs = match_by_named_regex_docs(docs, self._match_regex_add, self._match_regex_replace, self._match_regex_remove)

        for doc in self.spacy_model.pipe(docs, n_process=self.n_process):
            tokens = [''.join(self.token_regex.findall(text)) if self.token_regex else text
                      for tok in doc
                      for text in to_string(tok)
                      if to_keep(text, tok)]
            # if not tokens:
            #     continue

            min_n, max_n = self.ngram_range
            if max_n > 1:
                tokens = get_ngrams(tokens, min_n, max_n)

            if not self.lowercase:
                yield tokens if output_as_tokens else ' '.join(tokens)
            else:
                yield [t.lower() for t in tokens] if output_as_tokens else ' '.join(tokens).lower()

    def process(self, docs: Union[Iterable[str], str], output_as_tokens: bool = False) -> Any:
        return list(self.process_lazy(docs, output_as_tokens))
