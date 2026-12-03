# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Topic discovery for transcripts2docs: text preprocessing, vectorization, dimensionality
reduction and clustering of the transcripts, with the hyperparameters tuned by Optuna.
"""
import os
import pickle
import optuna
import plotly
import hdbscan
import pyLDAvis
import numpy as np
import pandas as pd
import pyLDAvis.lda_model
import matplotlib.cm as cm
import plotly.express as px
import matplotlib.pyplot as plt

from umap import UMAP
from joblib import Memory
from math import log, ceil
from bertopic import BERTopic
from scipy.stats import entropy
from scipy.cluster.vq import vq
from frozendict import frozendict
from bertopic.vectorizers import ClassTfidfTransformer
from octis.evaluation_metrics.coherence_metrics import Coherence

from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation, NMF

from text_preprocesor import preprocessing, util

SEED = 13
PREPROCESSING_CACHE_SIZE = 400  # GB
EMBEDDING_CACHE_SIZE = 128  # GB

# Output
TOP_K_TERMS = 15

# Input
VALID_CMETHODS = [None, "kmeans", "hdbscan"]  # supported clustering methods
VALID_DMETHODS = ["lsa", "nmf", "lda", "umap"]  # supported dimentionality reduction methods

# Optuna Hyperparameter search
OPTUNA_STUDY_NAME = None
OPTUNA_HP_SEARCH_ORG = {
    "max_df": [0.1, 1.0],
    "min_df": ['auto', 5, 50], # 25,  # 'auto' i.e. ceil(2 * (.02 * |X|) ** (1 / log(10)))  |X| = 15801
    "max_ngram_len": [1, 3],  # 1 = only single words

    "n_components": ['auto', 100],  # 'auto' i.e. from annotated demonstration

    "n_clusters": ['auto', 25],  # 'auto' i.e. from annotated demonstration

    "min_cluster_size": [2, 'auto'],  # the larger, the more points will be declared noise
    # "min_samples": [1, 3],# 'auto'],  # the larger, the more points will be declared noise
    # "allow_single_cluster": [True, False],
    "cluster_selection_method": ['eom', 'leaf']
}
OPTUNA_HP_SEARCH_PP = {  # Pre-processing
    # direct
    "pp__token_regex": ["alphanum", "alpha", "wordlike"],
    "pp__stopwords": ["auto"],  # , None],
    # not direct
    "pp__autophrase": [True, False],
    "pp__transformation": ["lemmatize", "stem", None],
    "pp__phrases_entities": [True, False],
    "pp__match_by_entities": [True, False],
    "pp__match_by_regex": [True, False]
}
OPTUNA_STORAGE_DBNAME = "optimization.sqlite3"

DataLoader = preprocessing.DataLoader
prep_cache = None
embb_cache = None


def load_topic_model(model_dir):
    topic_model = BERTopic.load(os.path.join(model_dir, "topic_model.pkl"))
    if os.path.exists(os.path.join(model_dir, "text_processor.pkl")):
        with open(os.path.join(model_dir, f"text_processor.pkl"), "rb") as reader:
            text_processor = pickle.load(reader)
        return topic_model, text_processor
    else:
        return topic_model, None


def save_topic_model(topic_model, text_processor, model_dir):
    # Disable cache before saving
    if hasattr(topic_model._extract_embeddings, "func"):
        topic_model._extract_embeddings = BERTopic._extract_embeddings.__get__(topic_model)
    topic_model.save(os.path.join(model_dir, "topic_model.pkl"), serialization="pickle")
    if text_processor:
        with open(os.path.join(model_dir, f"text_processor.pkl"), "wb") as writer:
            pickle.dump(text_processor, writer)


def normalized_entropy(pk, normalize=True):
    if normalize:
        return entropy(pk, base=2) / entropy([1] * len(pk), base=2) if len(pk) > 1 else 0
    return entropy(pk, base=2)


class InvalidSearchParametersCombination(Exception):
    """Exception to be thrown when the hyperparameter combination is invalid."""
    def __init__(self, msg=''):
        Exception.__init__(self, "Hyperparameters combination is invalid.")


class IdentityVectorizer():
    def fit(self, X, y=None):
        return X

    def transform(self, X):
        return X

    def fit_transform(self, X, y=None):
        return X


class ArgMaxClassifier():
    """predict highest label"""
    labels_ = None

    def fit(self, X, y=None):
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        return np.argmax(X, axis=1)


class ClusteringPipeline:
    def get_model(X, feature_vectorizer_args, y=None,
                  n_components=None,
                  n_clusters=None, min_cluster_size=None, min_samples=None, cluster_selection_method=None,  # cluster_selection_epsilon=None,
                  cmethod="kmeans", dmethod="lsa", rmethod=None):
        global embb_cache
        # dmethod = dimensionality reduction method (matrix decomposition algorithm, umap, etc.)

        if cmethod:
            cmethod = cmethod.lower()
        if dmethod:
            dmethod = dmethod.lower()

        vectorizer = rmethod
        dimensionality_reducer = IdentityVectorizer()
        clusterer = ArgMaxClassifier()

        if dmethod == "lda":
            if not vectorizer:
                vectorizer = CountVectorizer(**feature_vectorizer_args)
            dimensionality_reducer = LatentDirichletAllocation(n_components=n_components,
                                                               learning_method='batch',
                                                               evaluate_every = -1,
                                                               random_state=SEED,
                                                               n_jobs = -1)
        else:
            if not vectorizer:
                vectorizer = TfidfVectorizer(**feature_vectorizer_args)
            if dmethod == "lsa":
                dimensionality_reducer = TruncatedSVD(n_components=n_components, random_state=SEED)
            elif dmethod == "nmf":
                dimensionality_reducer = NMF(n_components=n_components, random_state=SEED)
            elif dmethod == "umap":
                dimensionality_reducer = UMAP(n_components=n_components,
                                              metric='cosine' if isinstance(vectorizer, IdentityVectorizer) else 'euclidean',
                                              min_dist=0.0,
                                              n_jobs=1,
                                              random_state=SEED)

        if cmethod:
            if cmethod == "kmeans" and dmethod != "umap":
                dimensionality_reducer = make_pipeline(dimensionality_reducer, Normalizer(copy=False))

            if cmethod == "kmeans":
                clusterer = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED)
            elif cmethod == "hdbscan":
                clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                        # min_samples=min_samples,
                                        cluster_selection_method=cluster_selection_method,
                                        # cluster_selection_epsilon=cluster_selection_epsilon,  # should not be used if we want to predict the cluster labels for new points
                                        metric='euclidean',
                                        core_dist_n_jobs=-1,
                                        prediction_data=True)
            else:
                raise ValueError(f"Clustering algorithm '{cmethod}' not supported")

        topic_model = BERTopic(
            language="english",
            top_n_words=TOP_K_TERMS,
            nr_topics=n_clusters,
            # Input representation
            embedding_model=vectorizer if isinstance(vectorizer, Pipeline) or isinstance(vectorizer, str) else make_pipeline(vectorizer),
            umap_model=dimensionality_reducer,
            # Clustering method
            hdbscan_model=clusterer,
            # Topic representation
            ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
            #    representation_model=KeyBERTInspired()
        )

        if isinstance(vectorizer, str):
            # Adding cache if document/sentence embedding model is used
            topic_model._extract_embeddings = embb_cache.cache(
                                                util.hashable_args(
                                                    topic_model._extract_embeddings
                                                )
                                            )

        try:
            topic_model.fit(documents=X, y=y)
        except ValueError: # max_df corresponds to < documents than min_df; n_components <= |sparse feature|; etc.
            return None

        # Should I add it to Bertopic code? it's better not to change the original class
        # topic_model.predict = (lambda self, X: self.transform(X)[0]).__get__(topic_model)

        return topic_model

    def cluster_and_evaluate(X, demonstrations, y=None,
                             max_df=None, min_df=None, max_ngram_len=None,
                             n_components=None,
                             n_clusters=None, min_cluster_size=None, min_samples=None, cluster_selection_method=None,  # cluster_selection_epsilon=None,
                             cmethod="kmeans", dmethod="lsa", rmethod=None,
                             demonstrations_labels=None,
                             metric_coherence=None,
                             final=False):
        feature_vectorizer_args = {}

        if max_df is not None:
            feature_vectorizer_args["max_df"] = max_df
        if min_df is not None:
            feature_vectorizer_args["min_df"] = min_df
        if max_ngram_len is not None:
            feature_vectorizer_args["ngram_range"] = (1, max_ngram_len)

        if n_components is None:
            n_components = n_clusters

        topic_model = ClusteringPipeline.get_model(X,
                                                   feature_vectorizer_args, y,
                                                   n_components,
                                                   n_clusters, min_cluster_size, min_samples, cluster_selection_method,  # cluster_selection_epsilon,
                                                   cmethod, dmethod, rmethod)

        if not topic_model:
            raise InvalidSearchParametersCombination()

        if not n_clusters:
            n_clusters = len(topic_model.topic_labels_)

        if demonstrations:
            if not demonstrations_labels:
                demonstrations_labels = list(range(len(demonstrations)))

            clusters_norm_entropy = []
            str_eval_result = ''
            P = np.zeros((len(demonstrations), n_clusters))
            for ix, X_demo in enumerate(demonstrations):
                preds = topic_model.predict(X_demo)
                cluster_ids, counts = np.unique(preds, return_counts=True)
                count_sorted_ix = np.argsort(-counts)
                counts = counts[count_sorted_ix] / counts.sum()
                cluster_ids = cluster_ids[count_sorted_ix]
                clusters_norm_entropy.append((normalized_entropy(counts, normalize=False), len(preds)))
                str_eval_result += f"Demonstration cluster '{demonstrations_labels[ix]}' with {len(X_demo)} documents:\n"\
                                   f"  - Prediction entropy: {normalized_entropy(counts, normalize=False):.2f}\n"\
                                   f"  - Top-3 predictions: " + "; ".join(f"{counts[ix]:.2%} as '{cluster_ids[ix]}'" for ix in range(min(len(counts), 3))) + "\n"
                P[ix, cluster_ids] = counts

            intra_cluster_metric = np.average([value for value, _ in clusters_norm_entropy],
                                              weights=[size for _, size in clusters_norm_entropy])
            inter_cluster_metric = np.triu(cosine_similarity(P), k=1).sum()

            str_eval_result += f"\nIntra-cluster avg. entropy: {intra_cluster_metric:.2f} (lower better)\n"
            str_eval_result += f"Inter-cluster avg. cosine similarity: {inter_cluster_metric / P.shape[0]:.2f} (lower better)\n"
            print(f"Number of identified clusters: {n_clusters}\n")
            print(str_eval_result)
        else:
            try:
                if metric_coherence == "<default>":
                    texts = [[w.lower() for w in doc.split()] for doc in X] if topic_model.vectorizer_model.get_params()["lowercase"] else [doc.split() for doc in X]

                    metric_coherence = Coherence(texts=texts, topk=TOP_K_TERMS, measure='c_v')  # BEST, topics = 18
                    # metric_coherence = Coherence(texts=texts, topk=TOP_K_TERMS, measure='c_npmi')  # better, topics = 6
                    # metric_coherence = Coherence(texts=texts, topk=TOP_K_TERMS, measure='c_uci')  # better, topics = 5
                    # metric_coherence = Coherence(texts=texts, topk=TOP_K_TERMS, measure='u_mass')  # always = fewer topics = 3

                inter_cluster_metric = metric_coherence.score({"topics": [[w for w, _ in topic_model.get_topic(t_ix)]
                                                                          for t_ix in topic_model.topic_labels_]})
            except ValueError:
                raise InvalidSearchParametersCombination()
            intra_cluster_metric = inter_cluster_metric
            str_eval_result = f"Topic Coherence = {inter_cluster_metric}\n"

        if not final:
            return intra_cluster_metric, inter_cluster_metric
        else:
            return topic_model, str_eval_result

    def search_best_model(X, X_ids=None, y=None,
                          demonstrations=None, demonstrations_exhaustive=True,
                          cmethod="kmeans", dmethod="lsa", rmethod=None,
                          op_n_trials=100, op_db_per_study=False,
                          output_folder="output",
                          preprocess_search_kwargs=None, preprocess_kwargs=None):
        global OPTUNA_STUDY_NAME, METRIC_OBJ, OPTUNA_HP_SEARCH_ORG, prep_cache, embb_cache

        OPTUNA_STORAGE = f"sqlite:///{output_folder.rstrip('/')}/"
        prep_cache = Memory(os.path.join(output_folder, "__cache__"),
                            verbose=0)
        prep_cache.reduce_size(bytes_limit=PREPROCESSING_CACHE_SIZE * (2 ** 30))
        embb_cache = Memory(os.path.join(output_folder, "__cache__"),
                            verbose=0)
        embb_cache.reduce_size(bytes_limit=EMBEDDING_CACHE_SIZE * (2 ** 30))

        OPTUNA_HP_SEARCH = OPTUNA_HP_SEARCH_ORG.copy()

        demonstrations_labels = None
        if not demonstrations:
            demonstrations=[]
            demonstrations_exhaustive = False
        elif isinstance(demonstrations, dict):
            demonstrations_labels = list(demonstrations.keys())
            demonstrations = [demonstrations[l] for l in demonstrations_labels]

        if not cmethod:
            del OPTUNA_HP_SEARCH["n_components"]

        if rmethod:
            preprocess_search_kwargs = None  # disable preprocessing

            # removing feature vectorizer paramters from search
            del OPTUNA_HP_SEARCH["max_df"]
            del OPTUNA_HP_SEARCH["min_df"]
            del OPTUNA_HP_SEARCH["max_ngram_len"]

        METRIC_OBJ = metric_coherence = None
        if not demonstrations and not preprocess_search_kwargs:
            METRIC_OBJ = metric_coherence = "<default>"

        if preprocess_search_kwargs:
            OPTUNA_HP_SEARCH.update(OPTUNA_HP_SEARCH_PP)

        multi_objective = demonstrations and not demonstrations_exhaustive

        X_original = X
        demonstrations_original = demonstrations

        @util.hashable_args
        @prep_cache.cache
        def do_preprocessing(X, demonstrations, preprocess_search_kwargs, preprocess_kwargs, objective_args):
            if not preprocess_search_kwargs:
                preprocess_kwargs_actual = {}
            else:
                preprocess_kwargs_actual = dict((k, dict(v) if isinstance(v, frozendict) else (list(v) if isinstance(v, tuple) else v))
                                                for k, v in preprocess_search_kwargs.items())
            if not preprocess_kwargs:
                preprocess_kwargs = {}
            else:
                preprocess_kwargs = dict((k, dict(v) if isinstance(v, frozendict) else (list(v) if isinstance(v, tuple) else v))
                                        for k, v in preprocess_kwargs.items())

            objective_args = dict(objective_args)

            learn_phrases = False
            for arg_name in list(objective_args.keys()):
                if arg_name.startswith("pp__"):
                    pp_arg_name = arg_name[4:]
                    # if direct
                    if pp_arg_name in ["token_regex", "stopwords"]:
                        preprocess_kwargs_actual[pp_arg_name] = objective_args[arg_name]
                    # if not direct
                    else:
                        if pp_arg_name == "autophrase":
                            learn_phrases = objective_args[arg_name]
                        elif pp_arg_name == "transformation":
                            transformation = objective_args[arg_name]
                            if transformation == "lemmatize":
                                preprocess_kwargs_actual["lemmatize"] = True
                                preprocess_kwargs_actual["stem"] = False
                            elif transformation == "stem":
                                preprocess_kwargs_actual["lemmatize"] = False
                                if "stem" not in preprocess_kwargs_actual or not preprocess_kwargs_actual["stem"]:
                                    preprocess_kwargs_actual["stem"] = True
                            else:
                                preprocess_kwargs_actual["lemmatize"] = False
                                preprocess_kwargs_actual["stem"] = False
                        elif pp_arg_name == "phrases_entities":
                            preprocess_kwargs_actual[pp_arg_name] = objective_args[arg_name]
                            if objective_args[arg_name] and ("phrases_entities_filter" not in preprocess_kwargs_actual or not preprocess_kwargs_actual["phrases_entities_filter"]):
                                preprocess_kwargs_actual["phrases_entities_filter"] = "all"
                        elif pp_arg_name == "match_by_entities":
                            if objective_args[arg_name]:
                                if "match_by_entities" not in preprocess_kwargs_actual or not preprocess_kwargs_actual["match_by_entities"]:
                                    preprocess_kwargs_actual["match_by_entities"] = "all"
                            else:
                                preprocess_kwargs_actual[pp_arg_name] = None

                    del objective_args[arg_name]

            if preprocess_kwargs:
                # override assigned values
                for arg in preprocess_kwargs:
                    if arg not in preprocess_kwargs_actual or not isinstance(preprocess_kwargs_actual[arg], dict):
                        preprocess_kwargs_actual[arg] = preprocess_kwargs[arg]
                    else:
                        preprocess_kwargs_actual[arg].update(preprocess_kwargs[arg])

            text_preprocessor = preprocessing.TextPreprocessor(
                vocabulary=None,
                lowercase=True,
                normalize_unicode=True,
                expand_contraction=False,
                phrase_action="replace",
                match_action_default="replace",
                n_process=1,
                **preprocess_kwargs_actual
            )

            if learn_phrases:
                text_preprocessor.learn_autophrases(
                    X_original,
                    max_phrase_len=None,
                    passes=1,
                    min_count=5,
                    threshold=30.0,
                    max_vocab_size=40_000_000,
                    show_progress=True
                )

            X = text_preprocessor.process(X)
            demonstrations = [text_preprocessor.process(cluster) for cluster in demonstrations]

            metric_coherence = None
            if not demonstrations:
                metric_coherence = Coherence(texts=[doc.split() for doc in X], topk=TOP_K_TERMS, measure='u_mass')

            return X, demonstrations, objective_args, text_preprocessor, metric_coherence

        def objective_function(trial):
            objective_args = {}
            for arg_name in OPTUNA_HP_SEARCH:
                arg_values = OPTUNA_HP_SEARCH[arg_name]
                if len(arg_values) == 2 and type(arg_values[0]) in (int, float) and type(arg_values[0]) == type(arg_values[1]) and arg_values[0] <= arg_values[1]:
                    if type(arg_values[0]) == int:
                        objective_args[arg_name] = trial.suggest_int(arg_name, arg_values[0], arg_values[1],
                                                                     log=(arg_name == "min_cluster_size") or (arg_name == "min_samples"))
                    else:
                        objective_args[arg_name] = trial.suggest_float(arg_name, arg_values[0], arg_values[1])
                else:
                    objective_args[arg_name] = trial.suggest_categorical(arg_name, arg_values)

            if preprocess_search_kwargs or preprocess_kwargs:
                X, demonstrations, objective_args, _, metric_coherence = do_preprocessing(X_original, demonstrations_original, preprocess_search_kwargs, preprocess_kwargs, objective_args)
                prep_cache.reduce_size()
            else:
                X = X_original
                demonstrations = demonstrations_original
                metric_coherence = METRIC_OBJ
            intra_cluster_metric, inter_cluster_metric = ClusteringPipeline.cluster_and_evaluate(X, demonstrations, y=y,
                                                                                                 cmethod=cmethod, dmethod=dmethod, rmethod=rmethod,
                                                                                                 demonstrations_labels=demonstrations_labels,
                                                                                                 metric_coherence=metric_coherence,
                                                                                                 **objective_args)
            return inter_cluster_metric if not multi_objective else (intra_cluster_metric, inter_cluster_metric)

        model_name = f"{dmethod}{'+' + cmethod if cmethod else ''}".upper()
        OPTUNA_STUDY_NAME = f"{model_name}({len(demonstrations)}_demonstration_clusters{'_exhaustive' if demonstrations_exhaustive else ''})"
        if preprocess_search_kwargs or preprocess_kwargs:
            OPTUNA_STUDY_NAME += "[preprocessing]"
        if rmethod:
            OPTUNA_STUDY_NAME += f"[{rmethod.replace('/', '_')}]"
        path_output = os.path.join(output_folder, OPTUNA_STUDY_NAME)
        os.makedirs(f"{path_output}/model", exist_ok=True)
        os.makedirs(f"{path_output}/visualization", exist_ok=True)

        for arg_name in OPTUNA_HP_SEARCH:
            if type(OPTUNA_HP_SEARCH[arg_name]) != list:
                OPTUNA_HP_SEARCH[arg_name] = [OPTUNA_HP_SEARCH[arg_name]]

        if 'min_df' in OPTUNA_HP_SEARCH and 'auto' in OPTUNA_HP_SEARCH["min_df"]:
            OPTUNA_HP_SEARCH["min_df"] = [ceil(2 * (.02 * len(X)) ** (1 / log(10))) if v == 'auto' else v
                                          for v in OPTUNA_HP_SEARCH["min_df"]]
        if 'auto' in OPTUNA_HP_SEARCH["n_clusters"]:
            OPTUNA_HP_SEARCH["n_clusters"] = [(len(demonstrations) if demonstrations else 3) if v == 'auto' else v
                                              for v in OPTUNA_HP_SEARCH["n_clusters"]]
        if 'n_components' in OPTUNA_HP_SEARCH and 'auto' in OPTUNA_HP_SEARCH["n_components"]:
            OPTUNA_HP_SEARCH["n_components"] = [(len(demonstrations) if demonstrations else 2) if v == 'auto' else v
                                                for v in OPTUNA_HP_SEARCH["n_components"]]
        if 'auto' in OPTUNA_HP_SEARCH["min_cluster_size"]:
            OPTUNA_HP_SEARCH["min_cluster_size"] = [min(15, len(X) // 4) if v == 'auto' else v
                                                    for v in OPTUNA_HP_SEARCH["min_cluster_size"]]

        if 'min_samples' in OPTUNA_HP_SEARCH and 'auto' in OPTUNA_HP_SEARCH["min_samples"]:
            OPTUNA_HP_SEARCH["min_samples"] = [min(15, len(X) // 4) if v == 'auto' else v
                                               for v in OPTUNA_HP_SEARCH["min_samples"]]

        if cmethod == "hdbscan":
            del OPTUNA_HP_SEARCH["n_clusters"]
            # # OPTUNA_HP_SEARCH["min_samples"] = [10]
            # OPTUNA_HP_SEARCH["min_cluster_size"] = [2, min(100, len(X) // 4)]  # len(X) // 4]
            # # OPTUNA_HP_SEARCH["cluster_selection_epsilon"] = [.0, .9]  # should not be used if we want to predict the cluster labels for new points
            # OPTUNA_HP_SEARCH["cluster_selection_method"] = ['eom', 'leaf']
            # # OPTUNA_HP_SEARCH["allow_single_cluster"] = [True, False]
        else:
            del OPTUNA_HP_SEARCH["min_cluster_size"]
            if "min_samples" in OPTUNA_HP_SEARCH:
                del OPTUNA_HP_SEARCH["min_samples"]
            del OPTUNA_HP_SEARCH["cluster_selection_method"]

        if demonstrations_exhaustive:
            OPTUNA_HP_SEARCH["n_clusters"] = [len(demonstrations)]
        elif demonstrations:
            if 'n_clusters' in OPTUNA_HP_SEARCH:
                OPTUNA_HP_SEARCH["n_clusters"] = [max(len(demonstrations), v) for v in OPTUNA_HP_SEARCH["n_clusters"]]
            if 'n_components' in OPTUNA_HP_SEARCH:
                OPTUNA_HP_SEARCH["n_components"] = [max(len(demonstrations), v) for v in OPTUNA_HP_SEARCH["n_components"]]

        study = optuna.create_study(
            storage=OPTUNA_STORAGE + (f"{OPTUNA_STUDY_NAME}/" if op_db_per_study else "") + OPTUNA_STORAGE_DBNAME,
            # pruner=optuna.pruners.NopPruner(),
            study_name=OPTUNA_STUDY_NAME,
            direction=("minimize" if demonstrations else "maximize") if not multi_objective else None,  # min inter-cluster cosine similarity
            directions=["minimize", "minimize"] if multi_objective else None,  # min intra-cluster entropy and min inter-cluster cosine similarity
            load_if_exists=True)

        error = None
        try:
            study.optimize(objective_function, n_trials=op_n_trials,
                           n_jobs=1, #if dmethod == "umap" else -1,  # only 1 job when umap (check threading bug https://github.com/lmcinnes/umap/issues/665)
                           catch=(InvalidSearchParametersCombination, ))
        except:  # (RuntimeError, MemoryError, np.core._exceptions._ArrayMemoryError)
            # in case of an unavoidable error, exit gracefully
            error = len(study.trials)
            print(f"**[FATAL ERROR after {error} trials]**")

        if multi_objective:
            print(f"\n\nNumber of trials on the Pareto front: {len(study.best_trials)}")

            # Distance from Utopia point (0, 0) policy
            best_trial = sorted(study.best_trials, key=lambda t: (t.values[0] ** 2 + t.values[1] ** 2) ** .5)[0]
            study.set_user_attr(f"Pareto front", [t.values for t in study.best_trials])
        else:
            best_trial = study.best_trial

        print("Trial with best values:")
        str_best_model = f"\tnumber: {best_trial.number}\n"
        str_best_model += f"\tparams: {best_trial.params}\n"
        str_best_model += f"\tvalues: {best_trial.values}\n"
        print(str_best_model)

        study.set_user_attr("Model", model_name.upper())
        study.set_user_attr(f"Best value", best_trial.values)

        text_processor = None
        if preprocess_search_kwargs or preprocess_kwargs:
            X, demonstrations, best_trial.params, text_processor, metric_coherence = do_preprocessing(X_original, demonstrations_original, preprocess_search_kwargs, preprocess_kwargs, best_trial.params)

        topic_model, str_eval_result = ClusteringPipeline.cluster_and_evaluate(X, demonstrations, y=y,
                                                                               cmethod=cmethod, dmethod=dmethod, rmethod=rmethod,
                                                                               demonstrations_labels=demonstrations_labels,
                                                                               final=True,
                                                                               metric_coherence=metric_coherence,
                                                                               **best_trial.params)

        # Saving model and results

        # Creation visualizations and evaluation results
        topic_labels = np.array(list(topic_model.topic_labels_.keys()))
        n_topics=len(topic_labels)
        topic2shortname = {topic:f"{topic}_" + "_".join([word for word, value in topic_model.get_topic(topic)][:3])
                           for topic in topic_labels}

        # Evaluation
        file_terms = open(os.path.join(path_output, f"evaluation_{TOP_K_TERMS}[{OPTUNA_STUDY_NAME}].txt"), "w")

        file_terms.write("Trial with best values\n----------------------\n")
        if error is not None:
            file_terms.write(f"(interrupted after {error} trials)\n")
        file_terms.write(str_best_model)

        file_terms.write("\n\nEVALUATION\n----------\n")
        file_terms.write(str_eval_result)

        print("TERMS\n-----")
        file_terms.write("\nTERMS\n-----\n")

        for topic in topic_labels:
            print(f"Topic '{'<noise>' if topic == -1 else topic}': ", end="")
            file_terms.write(f"Topic '{'<noise>' if topic == -1 else topic}': ")
            for term, value in topic_model.get_topic(topic):
                term = term.replace(' ', '_')
                print(f"{term} ({value:.3f}); ", end="")
                file_terms.write(f"{term} ({value:.3f}); ")
            print()
            file_terms.write("\n")
        file_terms.close()

        try:
            hierarchical_topics = topic_model.hierarchical_topics(X)
        except ValueError:
            hierarchical_topics = []

        # Topics visualizations
        if not len(topic_model.get_topics()) == 1 or -1 not in topic_model.get_topics():
            try:
                plotly.offline.plot(topic_model.visualize_topics(),
                                    filename=os.path.join(path_output, f'visualization/topics_intertopic_distance[{OPTUNA_STUDY_NAME}].html'))
            except ValueError:
                pass

            try:
                plotly.offline.plot(topic_model.visualize_heatmap(top_n_topics=n_topics),
                                    filename=os.path.join(path_output, f'visualization/topics_similarity_matrix[{OPTUNA_STUDY_NAME}].html'))
            except ValueError:
                pass

            if len(hierarchical_topics):
                # plotly.offline.plot(topic_model.visualize_hierarchy(top_n_topics=n_topics),
                #                     filename=os.path.join(path_output, f'visualization/topics_hierarchy[{OPTUNA_STUDY_NAME}].html'))
                plotly.offline.plot(topic_model.visualize_hierarchy(top_n_topics=n_topics,
                                                                    hierarchical_topics=hierarchical_topics),
                                    filename=os.path.join(path_output, f'visualization/topics_hierarchy[{OPTUNA_STUDY_NAME}].html'))

            # Terms visualizations
            plotly.offline.plot(
                topic_model.visualize_barchart(title=OPTUNA_STUDY_NAME, top_n_topics=n_topics, n_words=TOP_K_TERMS),
                filename=os.path.join(path_output, f'visualization/terms_top{TOP_K_TERMS}[{OPTUNA_STUDY_NAME}].html')
            )

        # Documents visualizations
        X_features = topic_model.umap_model.transform(topic_model.embedding_model.embed_documents(X))

        plotly.offline.plot(
            topic_model.visualize_documents(X, reduced_embeddings=X_features),
            filename=os.path.join(path_output, f'visualization/documents_topics_2d[{OPTUNA_STUDY_NAME}].html')
        )

        # if len(hierarchical_topics):
        #     plotly.offline.plot(
        #         topic_model.visualize_hierarchical_documents(X, hierarchical_topics, reduced_embeddings=X_features),
        #         filename=os.path.join(path_output, f'visualization/documents_topics_hierarchy[{OPTUNA_STUDY_NAME}].html')
        #     )  # IndexError: index -1 is out of bounds for axis 0 with size 0 => fix in line 116 _hierarchical_documents.py then infinite loop?

        # 3D Plot
        # y_pred = np.array(topic_model.predict(X))
        y_pred, _ = topic_model.transform(X)
        y_pred = np.array(y_pred)

        umap_3d = UMAP(n_components=3, random_state=SEED, n_jobs=1)
        projections_umap_3d =  umap_3d.fit_transform(X_features)
        fig_umap_3d = px.scatter_3d(
            projections_umap_3d, x=0, y=1, z=2,
            title=f"3D plot with document vectors clustered by topics - {OPTUNA_STUDY_NAME}",
            labels={"color": f"Topics ({len(topic_labels[topic_labels >= 0])})"},
            color=[topic2shortname[l] if l >= 0 else "noise" for l in y_pred],
            # color=[f"topic_{l}" if l >= 0 else "noise" for l in y_pred],
        )
        plotly.offline.plot(fig_umap_3d, filename=os.path.join(path_output, f'visualization/documents_topics_3d[{OPTUNA_STUDY_NAME}].html'))

        # Plots of Clusters and Silhouette Coefficients
        umap = UMAP(n_components=2, random_state=SEED)
        X_umap = umap.fit_transform(X_features)

        fig, (ax1, ax2) = plt.subplots(1, 2)
        fig.set_size_inches(18, 7)
        ax1.set_xlim([-0.2, 1])
        ax1.set_ylim([0, len(X) + (n_topics + 1) * 10])

        try:
            silhouette_avg = metrics.silhouette_score(X_features, y_pred)
            sample_silhouette_values = metrics.silhouette_samples(X_features, y_pred)

            y_lower = 10
            for c_id in np.unique(y_pred):
                ith_cluster_silhouette_values = sample_silhouette_values[y_pred == c_id]

                ith_cluster_silhouette_values.sort()

                size_cluster_i = ith_cluster_silhouette_values.shape[0]
                y_upper = y_lower + size_cluster_i

                color = cm.nipy_spectral(float(c_id) / n_topics)
                ax1.fill_betweenx(
                    np.arange(y_lower, y_upper),
                    0,
                    ith_cluster_silhouette_values,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.7,
                )

                ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(c_id))
                y_lower = y_upper + 10

            ax1.set_title("Silhouette plot for each cluster")
            ax1.set_xlabel("Silhouette coefficient values")
            ax1.set_ylabel("Cluster id")
            ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
            ax1.set_yticks([])
            ax1.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1])

            colors = cm.nipy_spectral(y_pred.astype(float) / n_topics)
            ax2.scatter(
                X_umap[:, 0], X_umap[:, 1], marker=".", s=30, lw=0, alpha=0.7, c=colors, edgecolor="k"
            )

            if cmethod == "kmeans":
                centers = topic_model.hdbscan_model.cluster_centers_
                centers = umap.transform(centers)
                ax2.scatter(
                    centers[:, 0],
                    centers[:, 1],
                    marker="o",
                    c="white",
                    alpha=1,
                    s=200,
                    edgecolor="k",
                )

                for i, c in enumerate(centers):
                    ax2.scatter(c[0], c[1], marker="$%d$" % i, alpha=1, s=50, edgecolor="k")

            ax2.set_title("Data points and cluster visualization")
            ax2.set_xlabel("1st feature 2-d UMAP projection")
            ax2.set_ylabel("2nd feature 2-d UMAP projection")

            plt.suptitle(
                f"Obtained clustering using {n_topics} clusters (avg silhouette {silhouette_avg:.4f})",
                fontsize=14,
                fontweight="bold",
            )
            plt.savefig(os.path.join(path_output, f'visualization/documents_silhouette_score[{OPTUNA_STUDY_NAME}].png'))
        except ValueError:
            pass

        # Save model
        save_topic_model(topic_model, text_processor, os.path.join(path_output, "model/"))

        # Save predictions
        df_out = pd.DataFrame()
        if X_ids:
            df_out["id"] = X_ids
        df_out["document"] = X
        df_out["predicted_cluster_id"] = y_pred
        if hasattr(topic_model.hdbscan_model, "cluster_centers_"):
            df_out["distance_to_centroid"] = vq(X_features, topic_model.hdbscan_model.cluster_centers_)[1].tolist()
            df_out = df_out.sort_values(["predicted_cluster_id", "distance_to_centroid"])
        else:
            df_out = df_out.sort_values(["predicted_cluster_id"])

        path_output = os.path.join(output_folder, OPTUNA_STUDY_NAME)
        df_out.to_csv(os.path.join(path_output, f"predictions[{OPTUNA_STUDY_NAME}].csv"), index=False)

        # prep_cache.clear(warn=False)

        return topic_model, text_processor
