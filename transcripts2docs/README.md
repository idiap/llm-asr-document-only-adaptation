<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: MIT
-->

# transcripts2docs: building documents from transcripts (benchmark construction)

No public corpus pairs audio, transcripts and documents. This pipeline builds a controlled stand-in for a domain's documentation from its **training** transcripts only (paper, Sec. IV).
The released SlideSpeech documents (see [`data/slidespeech/`](../data/slidespeech/)) were produced with it, so **you only need it to rebuild them, or to create documents for another corpus**.
The document-only adaptation itself never sees these transcripts.

The document writer never receives raw transcript text, only abstracted signals:

1. **Topic discovery.** BERTopic-style clustering (class-based TF-IDF). Preprocessing, vectorization, dimensionality reduction (LSA, NMF or UMAP) and clustering (KMeans or HDBSCAN) are tuned with Optuna to maximize c_v coherence.
2. **Topic labeling.** The LLM labels each topic from its representative dialogs and top keywords.
3. **Entity/keyword extraction.** The LLM extracts the salient domain-specific spans of every dialog, merged into a per-topic set.
4. **Document generation.** The LLM writes one Markdown document per topic from the label, keywords and (shuffled) entities only.

## Usage

```bash
# per-talk SlideSpeech training transcripts (input), from the llm-asr-text-only-adaptation partitions
python ../scripts/prepare_slidespeech_dialogs.py /path/to/llm-asr-text-only-adaptation/data/slidespeech ../data/slidespeech_train_dialogs

# the setting used for the released documents
python main.py ../data/slidespeech_train_dialogs/agriculture \
    -llm ollama:gemma4:31b -c kmeans -r lsa -o output/agriculture
```

The spaCy English pipeline is needed for preprocessing: `python -m spacy download en_core_web_sm`.

Outputs:

- `output/topics.json`: per topic, its `label`, `keywords`, `entities`, and the `example_transcripts` used for labeling. It is saved incrementally.
- `output/docs/<topic_id>/doc_<i>.md`: the generated documents (each ends with an LLM-written `## Coverage` checklist, which the downstream scripts ignore).
- `output/optimization.sqlite3`, `output/<METHOD>/`: the Optuna study and the selected clustering model.

To regenerate documents from existing topics, skipping clustering and extraction: `python main.py <input> -o output/agriculture -t output/agriculture/topics.json` (the released `topics.json` files work here).

| Option | Default | Description |
|---|---|---|
| `input_path` | | folder with one transcript file per dialog (any format SDialog reads: `.txt`, `.csv` with `role`/`target` columns, `.json`), or a single file |
| `-o, --output-folder` | `output` | where `topics.json` and `docs/` are written |
| `-llm, --llm-model` | `ollama:gemma4:31b` | LLM used for labeling, extraction and writing |
| `-c, --clustering-method` | `hdbscan` | `kmeans` or `hdbscan` (we used `kmeans`) |
| `-r, --reduction-method` | `umap` | `lsa`, `nmf` or `umap` (we used `lsa`) |
| `-n, --n-trials` | `100` | Optuna trials |
| `-d, --docs-per-topic` | `1` | documents per topic (entities are reshuffled for each) |
| `-t, --topics-file` | - | reuse a precomputed `topics.json` |
| `--num-ctx` | `49152` | LLM context window |
| `-s, --seed` | - | optional seed for document generation (clustering always uses seed 13) |
