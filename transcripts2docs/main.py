# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Transcripts -> documents (benchmark construction, Section IV of the paper).

Builds a controlled stand-in for a domain's "raw documentation" from its training
transcripts, without ever passing the raw transcript text to the document writer:
  1. Topic discovery: BERTopic-style clustering (class-based TF-IDF) whose
     configuration is tuned with Optuna to maximize c_v coherence.
  2. Topic labeling: an LLM labels each topic from representative dialogs + keywords.
  3. Entity/keyword extraction: an LLM extracts salient spans per dialog, merged
     into a per-topic set.
  4. Document generation: an LLM writes one Markdown document per topic using only
     the label, keywords and (shuffled) entities.

Outputs <output>/topics.json and <output>/docs/<topic_id>/doc_<i>.md
"""
import os
import json
import argparse
import logging
import numpy as np

import sdialog

from tqdm.auto import tqdm
from jinja2 import Template

from pydantic import BaseModel, Field
from pydantic import ValidationError
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from sdialog import Dialog
from sdialog.config import config
from sdialog.util import get_llm_model
from sdialog.util import set_generator_seed
from clustering_pipeline import ClusteringPipeline


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_NUM_CTX = 49152
MAX_LLM_VALIDATION_RETRIES = 3

# parse command line arguments
parser = argparse.ArgumentParser(description="Generate documentation from transcripts.")
parser.add_argument("input_path", type=str, help="Path to the folder (one dialog per file, any format supported by SDialog) or file containing transcripts.")
parser.add_argument("-o", "--output-folder", default="output", type=str, help="Path to the folder to save generated documentation.")
parser.add_argument("-llm", "--llm-model", type=str, default="ollama:gemma4:31b", help="LLM model to use for topic labeling.")
parser.add_argument("-n", "--n-trials", type=int, default=100, help="Number of trials for Optuna hyperparameter search.")
# Number of documents to generate per topic
parser.add_argument("-d", "--docs-per-topic", type=int, default=1, help="Number of documents to generate per topic.")
# clustering method (either "kmeans" or "hdbscan") and reduction method (one of "lsa", "nmf", or "umap")
parser.add_argument("-c", "--clustering-method", type=str, default="hdbscan", choices=["kmeans", "hdbscan"], help="Clustering method to use.")
parser.add_argument("-r", "--reduction-method", type=str, default="umap", choices=["lsa", "nmf", "umap"], help="Dimensionality reduction method to use.")
# Re-use previously computed topics (topics.json)
parser.add_argument("-t", "--topics-file", type=str, help="Path to the JSON file with pre-computed topics.")
parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help=f"LLM context window size (default: {DEFAULT_NUM_CTX})")
parser.add_argument("-s", "--seed", type=int, default=None,
                    help="Optional seed for document generation (entity shuffling + LLM sampling). "
                         "Clustering is always seeded (seed 13).")

args = parser.parse_args()

sdialog.config.llm(args.llm_model,
                   num_ctx=args.num_ctx)


def load_transcripts(input_path):
    """Load transcripts from the given path."""
    if os.path.isdir(input_path):
        dialogs = Dialog.from_folder(input_path, csv_speaker_col="role", csv_text_col="target")
    else:
        dialogs = Dialog.from_file(input_path)
    return [" ".join([turn.text for turn in d.turns]) for d in dialogs]


def validate_llm_response(response, output_format):
    """Validate and normalize LLM responses into the expected Pydantic output format."""
    if isinstance(response, output_format):
        return response

    if hasattr(response, "content") and isinstance(response.content, str):
        response = response.content

    if isinstance(response, str):
        raw_text = response.strip()

        # Recover from accidental Markdown code fences around JSON.
        if raw_text.startswith("```"):
            lines = raw_text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw_text = "\n".join(lines).strip()

        response = json.loads(raw_text)

    return output_format.model_validate(response)


class LLMETopicLabeler:
    def __init__(self, instruction: str = None, system_prompt: str = None, model_name: str = None, output_format: BaseModel = None, **llm_kwargs):

        llm_config_params = {k: v for k, v in config["llm"].items() if k != "model" and v is not None}
        llm_kwargs = {**llm_config_params, **llm_kwargs}
        if model_name is None:
            model_name = config["llm"]["model"]

        if output_format is None:
            class EntityExtractionOutput(BaseModel):
                label: str = Field(..., description="the label of the topic")
            output_format = EntityExtractionOutput

        if system_prompt is None:
            system_prompt = """You are a helpful assistant expert on generating short and concise labels for topics based on the documents and keywords provided.

Return only a valid JSON object with this exact schema:
{
    "label": "the label of the topic"
}

Do not add markdown, code fences, comments, or any extra text before or after the JSON."""
        self.output_format = output_format
        self.instruction = instruction or """The target topic contains the following example documents: \n{{ documents }}\n\n
Additionally, the topic is described by the following keywords: {{ keywords }}

Based on the above information, provide the label that better describes the topic."""
        self.llm = get_llm_model(model_name, output_format=output_format, **llm_kwargs)
        self.memory = [SystemMessage(content=system_prompt), HumanMessage(content="")]

    def __call__(self, documents: str, keywords: str) -> BaseModel:
        prompt = Template(self.instruction).render(documents=documents, keywords=keywords)
        last_error = None

        for attempt in range(1, MAX_LLM_VALIDATION_RETRIES + 1):
            self.memory[1].content = prompt
            if attempt > 1:
                self.memory[1].content += "\n\nCRITICAL: Make sure to return only valid JSON matching the required schema with label value and NEVER an empty json {} object."

            response = self.llm.invoke(self.memory)
            try:
                return validate_llm_response(response, self.output_format)
            except (ValidationError, json.JSONDecodeError, TypeError, ValueError) as err:
                last_error = err
                logger.warning(
                    "Topic label validation failed (attempt %s/%s): %s",
                    attempt,
                    MAX_LLM_VALIDATION_RETRIES,
                    err,
                )
                logger.warning("Received raw response: %s", response)
                logger.warning("Prompt was: %s", self.memory[1].content)

        raise RuntimeError(
            f"Failed to generate a valid topic label after {MAX_LLM_VALIDATION_RETRIES} attempts"
        ) from last_error


class LLMEntityExtractor:
    def __init__(self, instruction: str = None, system_prompt: str = None, model_name: str = None, output_format: BaseModel = None, **llm_kwargs):

        llm_config_params = {k: v for k, v in config["llm"].items() if k != "model" and v is not None}
        llm_kwargs = {**llm_config_params, **llm_kwargs}
        if model_name is None:
            model_name = config["llm"]["model"]

        if output_format is None:
            class EntityExtractionOutput(BaseModel):
                entities: list[str] = Field(..., description="List of extracted entities")
            output_format = EntityExtractionOutput

        if system_prompt is None:
            system_prompt = """You are a helpful assistant that extracts entities from conversation transcripts.
You must return the entities in a JSON format as specified below.
The entities should be relevant to the context of the conversation.

Return only a valid JSON object with this exact schema:
{
    "entities": ["entity1", "entity2", ...]
}

Do not add markdown, code fences, comments, or any extra text before or after the JSON."""
        self.output_format = output_format
        self.instruction = instruction or "Extract ALL relevant entities and keywords as they appear, and in order, relevant for the topic '{{ topic }}' from the following conversation transcript:\n\n{{transcript}}"
        self.llm = get_llm_model(model_name, output_format=output_format, **llm_kwargs)
        self.memory = [SystemMessage(content=system_prompt), HumanMessage(content="")]

    def __call__(self, transcript: str, topic: str) -> BaseModel:
        prompt = Template(self.instruction).render(transcript=transcript, topic=topic)
        last_error = None

        for attempt in range(1, MAX_LLM_VALIDATION_RETRIES + 1):
            self.memory[1].content = prompt
            if attempt > 1:
                self.memory[1].content += "\n\nYour previous answer could not be validated. Return only valid JSON matching the required schema."

            response = self.llm.invoke(self.memory)
            try:
                return validate_llm_response(response, self.output_format).entities
            except (ValidationError, json.JSONDecodeError, TypeError, ValueError) as err:
                last_error = err
                logger.warning(
                    "Entity extraction validation failed (attempt %s/%s): %s",
                    attempt,
                    MAX_LLM_VALIDATION_RETRIES,
                    err,
                )

        raise RuntimeError(
            f"Failed to generate valid entities after {MAX_LLM_VALIDATION_RETRIES} attempts"
        ) from last_error


class DocumentGenerator:
    def __init__(self, instruction: str = None, system_prompt: str = None, model_name: str = None, output_format: BaseModel = None, **llm_kwargs):

        llm_config_params = {k: v for k, v in config["llm"].items() if k != "model" and v is not None}
        llm_kwargs = {**llm_config_params, **llm_kwargs}
        if model_name is None:
            model_name = config["llm"]["model"]

        # if output_format is None:
        #     class EntityExtractionOutput(BaseModel):
        #         document: str = Field(..., description="the document of the topic")
        #     output_format = EntityExtractionOutput

        if system_prompt is None:
            system_prompt = """You are a helpful assistant that writes high-quality, structured Markdown documents from topic JSON inputs.
Follow the user instruction precisely. Use only the information present in the provided JSON (label, keywords, entities).
Do not invent new entities or facts. If something is uncertain, state it explicitly as an assumption."""
        self.output_format = output_format
        self.instruction = instruction or """You are given a topic description in JSON format:

{{ topic_description }}

Write a single, self-contained Markdown document that:
- Integrates as many provided "entities" and "keywords" as possible; all of them if possible even if it requires rephrasing or restructuring the content.
- Be aware that some entities or keywords may not be real (e.g. certain acronyms, fictional names), but they still must be treated as valid within the context of the document, even if they seem unrelated, lacking relevance or not central to the topic, outside the scope, acronym without context, or unknown reference.
- Add a final "Coverage" section to enumerate every entity and keyword, marking those used (✓) and listing any not used with a brief reason.
- Maintain a neutral, instructional tone and avoid sensitive or personal data.

Output only the Markdown document, with no extra explanations or wrappers."""
        self.llm = get_llm_model(model_name, output_format=output_format, **llm_kwargs)
        self.memory = [SystemMessage(content=system_prompt), HumanMessage(content="")]

    def __call__(self, topic_description, seed=None) -> BaseModel:
        seed = set_generator_seed(self, seed)
        logger.info(f"Generating document with seed {seed}...")

        self.memory[1].content = Template(self.instruction).render(topic_description=json.dumps(topic_description, indent=2))
        # response = self.llm.invoke(self.memory)
        # return self.output_format.model_validate(response)
        return self.llm.invoke(self.memory + [AIMessage(content="```markdown\n")]).content


if __name__ == "__main__":
    print("Input path:", args.input_path)

    transcripts = load_transcripts(args.input_path)

    if args.topics_file and os.path.isfile(args.topics_file):
        logger.info(f"Loading pre-computed topics from '{args.topics_file}'...")
        with open(args.topics_file) as f:
            topics = json.load(f)
    else:
        # Perform clustering
        topic_model, _ = ClusteringPipeline.search_best_model(transcripts,
                                                            cmethod=args.clustering_method,
                                                            dmethod=args.reduction_method,
                                                            op_n_trials=args.n_trials,
                                                            output_folder=args.output_folder)

        # Generate topic labels for each cluster
        logger.info(f"About to generate topic labels with {args.llm_model}...")
        topic_labeler = LLMETopicLabeler()
        topics = {}
        for topic_id, topic_info in topic_model.get_topics().items():
            keywords = ", ".join([word for word, _ in topic_info if word])
            if not keywords:
                logger.info(f"Topic {topic_id} has no keywords, skipping...")
                continue
            documents = topic_model.get_topic_info(topic_id)['Representative_Docs'][0]
            topic_label = topic_labeler(documents, keywords).label
            topics[topic_id] = {
                "label": topic_label,
                "keywords": keywords,
                "example_transcripts": documents
            }
            logger.info(f"Topic {topic_id}: {topic_label}")
            logger.info(f"  > Keywords: {keywords}")

        # Get topic predictions for all transcripts
        logger.info("About to extract entities for each topic...")
        y_pred = np.array(topic_model.transform(transcripts)[0])
        transcripts = np.array(transcripts)
        ner = LLMEntityExtractor()
        for topic_id in tqdm(topics, desc="Extracting entities for topics"):
            # Get all transcripts assigned to this topic
            topic_transcripts = transcripts[y_pred == topic_id]

            # Extract entities from transcripts and add them to the topic info as set
            topics[topic_id]["entities"] = set()
            for transcript in tqdm(topic_transcripts, desc=f"Extracting entities for topic {topic_id}", leave=False):
                topics[topic_id]["entities"].update(ner(transcript, topic=topics[topic_id]["label"]))
            topics[topic_id]["entities"] = list(topics[topic_id]["entities"])

            # Save current `topics` object to output folder as JSON
            os.makedirs(args.output_folder, exist_ok=True)
            topics_path = os.path.join(args.output_folder, "topics.json")
            with open(topics_path, "w") as f:
                json.dump(topics, f, indent=2)

    doc_generator = DocumentGenerator()
    rng = np.random.RandomState(args.seed) if args.seed is not None else np.random

    for topic_id, topic_info in tqdm(topics.items(), desc="Generating documents for topics"):
        os.makedirs(os.path.join(args.output_folder, "docs", str(topic_id)), exist_ok=True)
        topic_info.pop("example_transcripts", None)  # we don't need to pass the documents to the doc generator

        for doc_idx in tqdm(range(args.docs_per_topic), desc=f"Generating documents for topic {topic_id}", leave=False):
            # Shuffle entities to get different documents each time
            topic_info["entities"] = rng.permutation(topic_info["entities"]).tolist()
            # Generate document
            doc = doc_generator(topic_info, seed=None if args.seed is None else args.seed + doc_idx)
            # Save document to output folder, in a folder named by topic id
            doc_path = os.path.join(args.output_folder, "docs", str(topic_id), f"doc_{doc_idx}.md")
            with open(doc_path, "w") as f:
                f.write(doc.strip("`"))
