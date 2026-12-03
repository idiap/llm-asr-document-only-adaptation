# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: MIT

"""
Documents -> synthetic conversational transcripts ("Conversational" condition).

Generates N synthetic AGENT/CUSTOMER dialogs from a folder of Markdown documents
with an instruction-tuned LLM (zero-shot by default). Each dialog independently
samples one document uniformly at random, so N is decoupled from the number of
documents. Optionally, the generated dialogs are compared against a set of
reference (real) dialogs with distributional metrics (turn length, n-gram PPL,
LUAR style embeddings), which is what we used to sanity-check the prompt design.

The pipeline supports:
    - Zero-shot (default) and few-shot generation with example dialogs
    - Custom system prompt templates (Jinja2), see prompts/
    - Optional customer persona conditioning (--persona)
    - Slurm job arrays (each task generates its own slice of dialogs)
    - Any LLM backend supported by SDialog (Ollama, OpenAI, HuggingFace, ...)

Example usage (paper setting, SlideSpeech Agriculture, N = 51 real dialogs):
    python main.py -d ../data/slidespeech/agriculture/documents/ -n 51 \
                   -o output/slidespeech/agriculture/0-shot/ -m ollama:gemma4:31b
"""
import os
import json
import math
import random
import argparse
import sdialog

from tqdm.auto import tqdm
from jinja2 import Template
from sklearn.model_selection import train_test_split
from collections import defaultdict, Counter

from sdialog import Dialog
from sdialog.personas import BasePersona
from sdialog.generators import DialogGenerator, PersonaGenerator
from sdialog.evaluation import BaseDialogScore, TurnLength, Comparator, KDEDistanceEvaluator
from sdialog.evaluation import SentenceTransformerDialogEmbedder, ReferenceCentroidEmbeddingEvaluator


class Customer(BasePersona):
    age_group: str
    gender: str
    tone: str
    communication_style: str

DEFAULT_NUM_CTX = 49152
PROMPT_TEMPLATE_INSTRUCTION = """Generate a transcript based on the following document:
````markdown
{{ document }}
```
{% if persona %}

Use the following customer persona definition to shape the CUSTOMER behavior style:
````markdown
{{ persona }}
```
{% endif %}
"""


class DocumentDialogGenerator(DialogGenerator):
    """Dialog generator that creates conversations from documentation content.

    This class extends the base DialogGenerator to generate dialogs based on
    markdown documentation files. It uses a Jinja2 template to format the
    instruction prompt with the document content.

    Attributes:
        system_prompt_template (Template): Jinja2 template for system prompts.
        instruction_template (Template): Jinja2 template for instruction prompts.
    """

    def __init__(self, system_prompt_template, instruction_template=PROMPT_TEMPLATE_INSTRUCTION, example_dialogs=None):
        """Initialize the DocumentDialogGenerator.

        Args:
            system_prompt_template (Template): Jinja2 template for the system prompt.
            instruction_template (str, optional): Jinja2 template string for formatting
                the instruction with the document. Defaults to PROMPT_TEMPLATE_INSTRUCTION.
            example_dialogs (list, optional): List of example Dialog objects for
                few-shot learning. Defaults to None.
        """
        super().__init__(instruction_template, example_dialogs=example_dialogs)
        self.system_prompt_template = system_prompt_template
        self.instruction_template = Template(instruction_template)

    def generate(self, document, example_dialogs=None, persona=None):
        """Generate a dialog based on the provided document.

        Args:
            document (str): The markdown document content to base the dialog on.
            example_dialogs (list, optional): List of example Dialog objects for
                few-shot learning. Overrides instance-level examples if provided.
                Defaults to None.
            persona (str, optional): Description string with persona definition to include
                in the instruction prompt. Defaults to None.

        Returns:
            Dialog: The generated dialog object.
        """
        return super().generate(self.instruction_template.render(document=document.strip("\n"), persona=persona),
                                example_dialogs=example_dialogs)


class PPLScore(BaseDialogScore):
    """Perplexity-based dialog scoring using n-gram language models.

    This class implements a dialog scorer that computes perplexity scores
    based on an n-gram language model trained on reference dialogs. Lower
    perplexity indicates that the dialog is more similar to the reference
    distribution.

    The language model uses interpolated Kneser-Ney smoothing, which is a
    much better default than Laplace smoothing for sparse word n-gram models.

    Attributes:
        n (int): The order of the n-gram model (default: 3 for trigrams).
        vocab (set): The vocabulary of tokens from reference dialogs.
        vocab_size (int): Size of the vocabulary.
        discount (float): Absolute discount used by Kneser-Ney interpolation.
    """

    def __init__(self, reference_dialogues, n_grams=3, discount=0.75, name="PPL"):
        """Initialize the PPLScore with a language model built from reference dialogs.

        Args:
            reference_dialogues (list): List of Dialog objects to build the
                language model from.
            n_grams (int, optional): The order of the n-gram model. Defaults to 3.
            discount (float, optional): Discount used by interpolated Kneser-Ney.
                Defaults to 0.75.
            name (str, optional): Name identifier for this scorer. Defaults to "PPL".
        """
        super().__init__(name=name)
        self._llm = None
        self.n = n_grams
        self.discount = discount
        self.vocab = set()
        self.__build_lm__(reference_dialogues, n_grams)

    def __build_lm__(self, dialogs, n_grams=3):
        """Build an interpolated Kneser-Ney n-gram language model.

        Constructs an n-gram language model from the provided dialogs by:
        1. Tokenizing all utterances (lowercase, whitespace-split)
        2. Building counts for all orders from 1..n
        3. Computing continuation statistics for Kneser-Ney smoothing

        Args:
            dialogs (list): List of Dialog objects to train the model on.
            n_grams (int, optional): The order of the n-gram model. Defaults to 3.
        """
        self.n = n_grams
        self.ngram_counts_by_order = {
            order: defaultdict(Counter)
            for order in range(1, n_grams + 1)
        }
        self.context_counts_by_order = {
            order: Counter()
            for order in range(1, n_grams + 1)
        }

        for dialog in dialogs:
            text = " ".join([turn.text for turn in dialog.turns])
            tokens = text.lower().split()
            self.vocab.update(tokens)
            tokens = ['<s>'] * (n_grams - 1) + tokens + ['</s>']

            for order in range(1, n_grams + 1):
                for i in range(len(tokens) - order + 1):
                    ngram = tuple(tokens[i:i + order])
                    context = ngram[:-1]
                    word = ngram[-1]
                    self.ngram_counts_by_order[order][context][word] += 1
                    self.context_counts_by_order[order][context] += 1

        self.vocab.add('<s>')
        self.vocab.add('</s>')
        self.vocab.add('<unk>')
        self.vocab_size = len(self.vocab)

        bigram_counts = self.ngram_counts_by_order[2] if n_grams >= 2 else defaultdict(Counter)
        self.continuation_counts = Counter()
        for context, next_words in bigram_counts.items():
            for word in next_words:
                self.continuation_counts[word] += 1

        self.total_continuation_types = sum(self.continuation_counts.values())

        self._llm = {
            'ngram_counts_by_order': self.ngram_counts_by_order,
            'context_counts_by_order': self.context_counts_by_order,
            'continuation_counts': self.continuation_counts,
            'total_continuation_types': self.total_continuation_types,
            'vocab_size': self.vocab_size,
            'vocab': self.vocab
        }

    def _get_probability(self, context, word):
        """Calculate Kneser-Ney probability of word given context.

        Uses interpolated Kneser-Ney smoothing recursively:

            P(w|h) = max(c(hw)-D, 0)/c(h) + lambda(h) P(w|h')

        where h' is the shortened context and

            lambda(h) = D * N1+(h, *) / c(h)

        Args:
            context (tuple): The (n-1)-gram context as a tuple of tokens.
            word (str): The word to compute probability for.

        Returns:
            float: The smoothed probability P(word | context).
        """
        if word not in self.vocab:
            word = '<unk>'

        if len(context) == 0:
            if self.total_continuation_types == 0:
                return 1.0 / self.vocab_size
            continuation_count = self.continuation_counts[word]
            if continuation_count > 0:
                return continuation_count / self.total_continuation_types
            return 1.0 / (self.total_continuation_types + self.vocab_size)

        order = len(context) + 1
        if order > self.n:
            context = context[-(self.n - 1):]
            order = self.n

        next_words = self.ngram_counts_by_order[order][context]
        context_count = self.context_counts_by_order[order][context]

        if context_count == 0:
            return self._get_probability(context[1:], word)

        discounted_count = max(next_words[word] - self.discount, 0.0)
        unique_continuations = len(next_words)
        lambda_weight = (self.discount * unique_continuations) / context_count
        lower_order_prob = self._get_probability(context[1:], word)

        return (discounted_count / context_count) + (lambda_weight * lower_order_prob)

    def score(self, dialog):
        """Compute perplexity score for a dialog.

        Calculates the perplexity of the dialog text based on the trained
        n-gram language model. Perplexity is computed as:
            PPL = exp(-1/N * sum(log(P(w_i | context_i))))

        Args:
            dialog (Dialog): The dialog object to score.

        Returns:
            float: The perplexity score. Lower values indicate the dialog
                is more similar to the reference distribution. Returns
                infinity if the dialog has no tokens.
        """
        text = " ".join([turn.text for turn in dialog.turns])
        tokens = [token if token in self.vocab else '<unk>' for token in text.lower().split()]

        tokens = ['<s>'] * (self.n - 1) + tokens + ['</s>']

        log_prob = 0
        N = 0

        for i in range(len(tokens) - self.n + 1):
            ngram = tuple(tokens[i:i + self.n])
            context = ngram[:-1]
            word = ngram[-1]

            prob = self._get_probability(context, word)
            log_prob += math.log(prob)
            N += 1

        if N == 0:
            return float('inf')

        return math.exp(-log_prob / N)


def load_documentation(path_documentation, group_by_topic=False):
    """Load markdown documentation files from a directory structure.

    Reads all markdown (.md) files from subdirectories of the given path.
    Each subdirectory is treated as a topic. The "## Coverage" section
    is stripped from documents if present.

    Args:
        path_documentation (str): Path to the root documentation directory.
            Expected structure: path_documentation/<topic>/<doc>.md
        group_by_topic (bool, optional): If True, returns a dict mapping
            topic names to lists of documents. If False, returns a flat
            list of all documents. Defaults to False.

    Returns:
        Union[dict, list]: Either a dictionary {topic: [doc1, doc2, ...]} if
            group_by_topic is True, or a flat list [doc1, doc2, ...] otherwise.
    """
    docs = {} if group_by_topic else []
    for topic in os.listdir(path_documentation):
        folder_path = os.path.join(path_documentation, topic)
        if not os.path.isdir(folder_path):
            continue
        for file_name in os.listdir(folder_path):
            if file_name.endswith(".md"):
                doc_file = os.path.join(folder_path, file_name)
                with open(doc_file, "r", encoding="utf-8") as f:
                    content = f.read()  # read the entire document
                    if "## Coverage" in content:
                        content = content.split("## Coverage")[0]
                    else:
                        print(f"WARNING: '## Coverage' section not found in {doc_file}. Using full content.")

                    if group_by_topic:
                        if topic not in docs:
                            docs[topic] = []
                        docs[topic].append(content)
                    else:
                        docs.append(content)
    return docs


def parse_args():
    """Parse command-line arguments for the dialog generation pipeline.

    Returns:
        argparse.Namespace: Parsed arguments containing:
            - path_reference (str): Path to reference dialogs folder
            - path_few_shot_examples (str): Path to few-shot examples folder
            - path_output (str): Path to output folder
            - path_documentation (str): Path to documentation folder
            - path_system_prompt_template (str): Path to system prompt template
            - num_dialogs (int): Number of dialogs to generate
            - k_shot (int): Number of few-shot examples to use
            - llm_model (str): LLM model identifier
            - num_ctx (int): LLM context window size
            - few_shot_portion (float): Portion of reference for few-shot
                        - target_score (str): Metric to optimize ('turn-length-diff', 'ppl-diff',
                            'centroid-distance-crud', or 'centroid-distance-mud')
            - seed (int): Random seed for reproducibility
    """
    parser = argparse.ArgumentParser(description="Generate and evaluate dialogs from documentation")
    parser.add_argument("-r", "--path-reference", type=str, default=None,
                        help="Path to a folder of reference (real) dialogs. Optional: only needed to (a) default "
                             "--num-dialogs to the number of reference dialogs, (b) sample few-shot examples "
                             "(-k > 0 without -f), and (c) compute the evaluation metrics. If omitted, -n is "
                             "required and evaluation is skipped.")
    parser.add_argument("-f", "--path-few-shot-examples", type=str, default=None,
                        help="Path to few-shot examples folder (if None, uses portion of reference)")
    parser.add_argument("-o", "--path-output", type=str,
                        default="output/",
                        help="Path to output folder")
    parser.add_argument("-d", "--path-documentation", type=str, required=True,
                        help="Path to documentation folder (expected layout: <path>/<topic>/<doc>.md)")
    parser.add_argument("-p", "--path-system-prompt-template", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "prompt_1.j2"),
                        help="Path to system prompt template file")
    parser.add_argument("-n", "--num-dialogs", type=int, default=None,
                        help="Number of dialogs to generate (default: number of loaded reference dialogs)")
    parser.add_argument("-k", "--k-shot", type=int, default=0,
                        help="Number of few-shot examples to use (default: 0 for zero-shot)")
    parser.add_argument("-m", "--llm-model", type=str, default="ollama:gemma4:31b",
                        help="LLM model to use")
    parser.add_argument("-mt", "--llm-temperature", type=float, default=2,
                        help="LLM model temperature setting")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX,
                        help=f"LLM context window size (default: {DEFAULT_NUM_CTX})")
    parser.add_argument("-g", "--generation-max-tries", type=int, default=3,
                        help="Maximum number of attempts to generate a valid dialog per index")
    parser.add_argument("-F", "--few-shot-portion", type=float, default=0.05,
                        help="Portion of reference dialogs to use for few-shot examples when --path-few-shot-examples is not provided")
    parser.add_argument("-t", "--target-score", type=str, default="ppl-diff",
                        choices=["turn-length-diff", "ppl-diff", "centroid-distance-crud", "centroid-distance-mud"],
                        help="The metric to optimize for")
    parser.add_argument("-s", "--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--array-task-id", type=int, default=None,
                        help="Array task id (defaults to SLURM_ARRAY_TASK_ID when available)")
    parser.add_argument("--array-task-count", type=int, default=None,
                        help="Total number of array tasks (defaults to SLURM_ARRAY_TASK_COUNT or max-min+1)")
    parser.add_argument("--array-task-min", type=int, default=None,
                        help="Minimum array task id (defaults to SLURM_ARRAY_TASK_MIN or 0)")
    parser.add_argument("--persona", action="store_true",
                        help="Sample a random customer persona per dialog and include it in the instruction prompt")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip the evaluation against reference dialogs even if --path-reference is given")
    return parser.parse_args()


def _resolve_array_runtime(args):
    """Resolve array runtime settings from CLI args and Slurm environment.

    Returns:
        dict: Runtime settings containing task identifiers and whether array
            mode is enabled.
    """
    env_task_id = os.getenv("SLURM_ARRAY_TASK_ID")
    env_task_min = os.getenv("SLURM_ARRAY_TASK_MIN")
    env_task_max = os.getenv("SLURM_ARRAY_TASK_MAX")
    env_task_count = os.getenv("SLURM_ARRAY_TASK_COUNT")

    task_id = args.array_task_id if args.array_task_id is not None else (int(env_task_id) if env_task_id is not None else 0)
    task_min = args.array_task_min if args.array_task_min is not None else (int(env_task_min) if env_task_min is not None else 0)

    if args.array_task_count is not None:
        task_count = args.array_task_count
    elif env_task_count is not None:
        task_count = int(env_task_count)
    elif env_task_min is not None and env_task_max is not None:
        task_count = int(env_task_max) - int(env_task_min) + 1
    else:
        task_count = 1

    if task_count < 1:
        raise ValueError(f"Invalid array task count: {task_count}. It must be >= 1")

    if task_id < task_min or task_id >= task_min + task_count:
        raise ValueError(
            f"Invalid array task id: {task_id}. Expected range is [{task_min}, {task_min + task_count - 1}]"
        )

    return {
        "array_mode": task_count > 1,
        "task_id": task_id,
        "task_min": task_min,
        "task_count": task_count,
        "task_rank": task_id - task_min,
    }


def _compute_dialog_slice(num_dialogs, task_rank, task_count):
    """Compute the [start, end) slice assigned to a task rank."""
    base = num_dialogs // task_count
    remainder = num_dialogs % task_count
    start = task_rank * base + min(task_rank, remainder)
    end = start + base + (1 if task_rank < remainder else 0)
    return start, end


def _select_generation_inputs(docs, dialogs_examples, k_shot, seed, dialog_index):
    """Deterministically select document and examples for a dialog index.

    Using per-index RNG keeps generation invariant to array partitioning,
    ensuring single-job and multi-job runs produce the same inputs.
    """
    rng = random.Random(seed + dialog_index)
    document = docs[rng.randrange(len(docs))]

    example_dialogs = None
    if k_shot is not None and k_shot > 0:
        example_dialogs = [dialogs_examples[rng.randrange(len(dialogs_examples))] for _ in range(k_shot)]

    return document, example_dialogs


if __name__ == "__main__":
    args = parse_args()
    if args.generation_max_tries < 1:
        raise ValueError("--generation-max-tries must be >= 1")
    if args.num_ctx < 1:
        raise ValueError("--num-ctx must be >= 1")

    array_runtime = _resolve_array_runtime(args)

    sdialog.config.llm(args.llm_model,
                       temperature=args.llm_temperature,
                       num_ctx=args.num_ctx)
    os.makedirs(args.path_output, exist_ok=True)

    print("Run arguments:")
    print(f"  - llm_model: {args.llm_model}")
    print(f"  - llm_temperature: {args.llm_temperature}")
    print(f"  - num_ctx: {args.num_ctx}")
    print(f"  - path_system_prompt_template: {args.path_system_prompt_template}")
    print(f"  - path_reference: {args.path_reference}")
    print(f"  - path_documentation: {args.path_documentation}")
    print(f"  - path_output: {args.path_output}")
    print(f"  - k_shot: {args.k_shot}")
    print(f"  - few_shot_portion: {args.few_shot_portion}")
    print(f"  - generation_max_tries: {args.generation_max_tries}")
    print(f"  - seed: {args.seed}")
    print(f"  - persona: {args.persona}")
    if args.path_few_shot_examples is not None:
        print(f"  - path_few_shot_examples: {args.path_few_shot_examples}")

    docs = load_documentation(args.path_documentation, group_by_topic=False)
    if len(docs) == 0:
        raise ValueError(f"No documentation files found in {args.path_documentation}")

    if args.path_reference is not None:
        all_dialogs_reference = Dialog.from_folder(args.path_reference, csv_speaker_col="role", csv_text_col="target")
    else:
        all_dialogs_reference = []
        if args.num_dialogs is None:
            raise ValueError("--num-dialogs is required when --path-reference is not provided")
        if args.k_shot > 0 and args.path_few_shot_examples is None:
            raise ValueError("Few-shot generation (-k > 0) requires either --path-reference or --path-few-shot-examples")

    if args.num_dialogs is None:
        args.num_dialogs = len(all_dialogs_reference)
        print(
            f"WARNING: --num-dialogs was not provided. Setting it to {args.num_dialogs} "
            f"(number of reference dialogs loaded from {args.path_reference})."
        )

    k = args.k_shot if args.k_shot is not None else 0
    use_few_shot = k > 0
    if use_few_shot:
        if args.path_few_shot_examples is None:
            # Split reference dialogs for few-shot examples vs evaluation.
            # Ensure the few-shot split contains at least k_shot dialogs,
            # while keeping at least one dialog for evaluation.
            portion_size = round(len(all_dialogs_reference) * args.few_shot_portion)
            if portion_size < k:
                print(
                    f"WARNING: --few-shot-portion {args.few_shot_portion} yields only {portion_size} dialog(s) "
                    f"but --k-shot is {k}. Increasing few-shot split to {k} dialog(s)."
                )
            train_size = max(portion_size, k)
            train_size = min(train_size, len(all_dialogs_reference) - 1)
            dialogs_examples, dialogs_reference = train_test_split(
                all_dialogs_reference,
                train_size=train_size,
                random_state=args.seed
            )
        else:
            dialogs_examples = Dialog.from_folder(args.path_few_shot_examples,
                                                  csv_speaker_col="role", csv_text_col="target")
            dialogs_reference = all_dialogs_reference
    else:
        print("INFO: --k-shot is not positive; skipping few-shot logic.")
        dialogs_examples = []
        dialogs_reference = all_dialogs_reference

    system_prompt_template = Template(open(args.path_system_prompt_template, "r").read())

    print(f"Total reference dialogs loaded: {len(all_dialogs_reference)}")
    print(f"  - LLM context window (num_ctx): {args.num_ctx}")
    if not use_few_shot:
        print("  - Few-shot examples: disabled")
    elif args.path_few_shot_examples is None:
        print(f"  - Few-shot examples: {len(dialogs_examples)} (using {args.few_shot_portion*100:.0f}% of reference dialogs)")
    else:
        print(f"  - Few-shot examples: {len(dialogs_examples)} (from {args.path_few_shot_examples})")
    print(f"  - Evaluation dialogs (used as reference): {len(dialogs_reference)}")

    gen = DocumentDialogGenerator(system_prompt_template=system_prompt_template)
    if args.persona:
        print("  - Persona generation: enabled")
        gen_persona = PersonaGenerator(Customer)
        gen_persona.set(
            age_group=["young adult", "middle-aged", "senior"],
            gender=["male", "female"],
            tone=["polite and patient", "friendly and casual", "polite but impatient",
                  "assertive and direct", "confused and anxious", "frustrated",
                  "skeptical", "enthusiastic"],
            communication_style=["brief and direct", "verbose and detailed",
                                 "hesitant, needs reassurance", "technical and precise",
                                 "informal and colloquial", "formal and structured"]
        )

    start_ix, end_ix = _compute_dialog_slice(
        num_dialogs=args.num_dialogs,
        task_rank=array_runtime["task_rank"],
        task_count=array_runtime["task_count"]
    )
    assigned_indices = range(start_ix, end_ix)

    print(
        f"Task {array_runtime['task_id']} (rank {array_runtime['task_rank']}/{array_runtime['task_count'] - 1}) "
        f"assigned dialogs [{start_ix}, {end_ix}) out of {args.num_dialogs}"
    )

    for ix in tqdm(assigned_indices, desc="Generating dialogs"):
        if os.path.exists(os.path.join(args.path_output, f"dialog_{ix}.json")):
            continue

        document, example_dialogs = _select_generation_inputs(
            docs=docs,
            dialogs_examples=dialogs_examples,
            k_shot=args.k_shot,
            seed=args.seed,
            dialog_index=ix,
        )

        generated = False
        for attempt in range(1, args.generation_max_tries + 1):
            try:
                dialog = gen.generate(
                    document=document,
                    example_dialogs=example_dialogs,
                    persona=gen_persona.generate().description() if args.persona else None,
                )
                dialog = dialog.upper()
                # dialog.print()
                dialog.to_file(os.path.join(args.path_output, f"dialog_{ix}.json"))
                generated = True
                break
            except Exception as exc:
                print(
                    f"WARNING: Failed to generate dialog_{ix}.json "
                    f"(attempt {attempt}/{args.generation_max_tries}): {exc}"
                )

        if not generated:
            print(
                f"WARNING: Giving up on dialog_{ix}.json after "
                f"{args.generation_max_tries} attempt(s). Continuing."
            )
            continue

    # Dynamic evaluation trigger: no dedicated finalizer task.
    # After generating its portion, each task checks whether all dialogs
    # are present. The first task that observes a complete set runs the
    # evaluation. If results already exist, evaluation is skipped entirely
    # (idempotent re-runs after full generation will exit immediately).
    if args.no_eval or not dialogs_reference:
        print(f"Task {array_runtime['task_id']}: no reference dialogs (or --no-eval). Skipping evaluation.")
        raise SystemExit(0)

    results_path = os.path.join(args.path_output, "results", "results.json")
    if os.path.exists(results_path):
        print(
            f"Task {array_runtime['task_id']}: results already exist at {results_path}. "
            "Skipping evaluation."
        )
        raise SystemExit(0)

    missing_dialogs = [
        ix for ix in range(args.num_dialogs)
        if not os.path.exists(os.path.join(args.path_output, f"dialog_{ix}.json"))
    ]
    if missing_dialogs:
        print(
            f"Task {array_runtime['task_id']} finished generation. "
            f"{len(missing_dialogs)} dialog(s) still missing: "
            "evaluation will be run by the task that generates the last dialog."
        )
        raise SystemExit(0)

    print(
        f"Task {array_runtime['task_id']}: all {args.num_dialogs} dialogs present. "
        "Running evaluation..."
    )

    candidate_dialogs = [
        Dialog.from_file(os.path.join(args.path_output, f"dialog_{ix}.json"))
        for ix in range(args.num_dialogs)
    ]

    comparator = Comparator(evaluators=[KDEDistanceEvaluator(TurnLength(),
                                                             reference_dialogues=dialogs_reference,
                                                             name="turn-length-diff"),
                                        KDEDistanceEvaluator(
                                            PPLScore(reference_dialogues=dialogs_reference),
                                            reference_dialogues=dialogs_reference,
                                            name="ppl-diff"
                                        ),
                                        ReferenceCentroidEmbeddingEvaluator(
                                            SentenceTransformerDialogEmbedder("gabrielloiseau/LUAR-CRUD-sentence-transformers"),
                                            dialogs_reference,
                                            name="centroid-similarity-crud"
                                        ),
                                        ReferenceCentroidEmbeddingEvaluator(
                                            SentenceTransformerDialogEmbedder("gabrielloiseau/LUAR-MUD-sentence-transformers"),
                                            dialogs_reference,
                                            name="centroid-similarity-mud"
                                        )])

    # Use the evaluation split (not the training split) as reference
    results = comparator({
        "reference": dialogs_reference,
        "candidate": candidate_dialogs
    })

    # Convert centroid similarities to distances so all saved metrics follow
    # the same direction (smaller is better): distance = 1 - similarity.
    for split in ["reference", "candidate"]:
        for model in ["crud", "mud"]:
            sim_key = f"centroid-similarity-{model}"
            dist_key = f"centroid-distance-{model}"
            if sim_key in results[split]:
                results[split][dist_key] = 1 - results[split][sim_key]

    comparator.plot(save_folder_path=os.path.join(args.path_output, "plots"))

    os.makedirs(os.path.join(args.path_output, "results"), exist_ok=True)
    with open(os.path.join(args.path_output, "results", "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    with open(os.path.join(args.path_output, "results", "ppl-diff.txt"), "w") as f:
        f.write(str(results["candidate"]["ppl-diff"]))

    with open(os.path.join(args.path_output, "results", "turn.txt"), "w") as f:
        f.write(str(results["candidate"]["turn-length-diff"]))

    with open(os.path.join(args.path_output, "results", "centroid-distance-crud.txt"), "w") as f:
        f.write(str(results["candidate"]["centroid-distance-crud"]))

    with open(os.path.join(args.path_output, "results", "centroid-distance-mud.txt"), "w") as f:
        f.write(str(results["candidate"]["centroid-distance-mud"]))

    print(f"Target metric value ({args.target_score}): {results['candidate'][args.target_score]}")
