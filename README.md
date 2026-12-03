<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: MIT
-->

# No Audio, No Transcripts, No Problem: LLM-based ASR Adaptation Using Only Domain Documents

> **Quick links:** [Overview](#-overview) · [What's in this repo](#-whats-in-this-repo) · [Installation](#-installation) · [Dataset](#-dataset) · [Reproducing the SlideSpeech results](#-reproducing-the-slidespeech-results) · [Expected results](#-expected-results) · [Regenerating the data](#-regenerating-the-data-from-scratch) · [DefinedAI and cross-domain](#-definedai-and-cross-domain-settings) · [Models](#-models) · [Citation](#-citation)

This repository accompanies our IEEE SLT 2026 paper *"No Audio, No Transcripts, No Problem: LLM-based ASR Adaptation Using Only Domain Documents"*.
It contains:

- the **documents → adaptation text** pipeline (the method),
- the **transcripts → documents** pipeline we used to build a controlled benchmark,
- the download script for the **released document-grounded SlideSpeech dataset** (documents + synthetic transcripts, [published on Zenodo](#-dataset)), and
- **recipes** to run every experiment with our text-only adaptation code, [idiap/llm-asr-text-only-adaptation](https://github.com/idiap/llm-asr-text-only-adaptation).

## 💡 Overview

Text-only adaptation of an ASR system normally assumes target-domain *transcripts*.
When onboarding a new customer, what you usually get is *documentation*: product descriptions, manuals, policies.
We adapt an LLM-based ASR (WavLM-Large → projector → Llama-3.2-3B-Instruct) to a new domain **from documents alone, with no target audio and no target transcripts**, in two ways:

- **Written**: use the documents' own sentences as target text.
- **Conversational**: have an LLM (Gemma 4 31B, zero-shot) turn the documents into *N* synthetic, spontaneous-speech call transcripts.

Either text is fed to the multi-view text-denoising adaptation of [Burdisso et al., Interspeech 2026](https://github.com/idiap/llm-asr-text-only-adaptation), with τ = 0.5 for every domain.

```
             benchmark construction (only to build the released documents)
 ┌─────────────────────────────────────────────────────────────────────────────────┐
 │ training transcripts → topics → labels → entities/keywords → Markdown documents │  transcripts2docs/
 └─────────────────────────────────────────────────────────────────────────────────┘
                                                               │
                         document-only adaptation              ▼
 documents ──► Written (sentences) / Conversational (LLM dialogs) ──► text-only adaptation ──► adapted ASR
            docs2transcripts/                                     llm-asr-text-only-adaptation (recipes/)
```

## 📁 What's in this repo

| Path | Content |
|---|---|
| [`docs2transcripts/`](docs2transcripts/) | documents → **Written** (`written.py`) and **Conversational** (`main.py`) adaptation text, plus `to_jsonl.py` |
| [`transcripts2docs/`](transcripts2docs/) | transcripts → documents (topic discovery, labeling, entity extraction, document writing) |
| [`data/slidespeech/`](data/slidespeech/) | where `scripts/download_data.sh` puts the **released dataset** (see [Dataset](#-dataset)) |
| [`recipes/`](recipes/) | configs + launcher to run each table cell with `llm-asr-text-only-adaptation` |
| [`scripts/`](scripts/) | dataset download, SlideSpeech per-talk transcripts, corpus statistics (Table II), Slurm/Ollama launcher |

## 🚀 Installation

**1. This repository** (data generation; tested with Python 3.10):

```bash
git clone https://github.com/idiap/llm-asr-document-only-adaptation.git
cd llm-asr-document-only-adaptation
pip install -r requirements.txt
pip install --no-deps octis==1.14.0      # its scikit-learn pin conflicts with HDBSCAN/UMAP; see requirements.txt
python -m spacy download en_core_web_sm   # only for transcripts2docs
bash scripts/download_data.sh             # the released dataset -> data/slidespeech/
```

All LLM calls go through [SDialog](https://github.com/idiap/sdialog). We ran Gemma 4 31B locally with [Ollama](https://ollama.com) (`ollama pull gemma4:31b`), but any backend supported by SDialog works (`-m openai:...`, `-m huggingface:...`).
The Python dependencies are only needed to *generate* new data: the released dataset is enough to run the experiments.

**2. The adaptation code** (training and decoding; needs a GPU cluster with Slurm):

```bash
git clone https://github.com/idiap/llm-asr-text-only-adaptation.git
cd llm-asr-text-only-adaptation
conda env create -f environment.yml && conda activate slam_llm
```

Then follow its README: point `scripts/common/config_defaults.sh` at your WavLM-Large and Llama-3.2-3B-Instruct copies, and link the bundled SlideSpeech partitions to your copy of the audio with `bash scripts/prepare_slidespeech.sh /path/to/slidespeech/audio`.

## 💾 Dataset

The [Document-Grounded SlideSpeech](https://www.idiap.ch/dataset/document-grounded-slidespeech) dataset is published on Zenodo (CC BY-SA 4.0): DOI [10.34777/vqw7-sh04](https://doi.org/10.34777/vqw7-sh04).
It contains the generated documents and topic files of all the SlideSpeech domains used in the paper (Life/Talent/English, Agriculture, Animation, Musical Instruments), and the Written and Conversational adaptation text of the three target domains.
Download it into `data/slidespeech/`, where the recipes expect it:

```bash
bash scripts/download_data.sh
```

See [`data/slidespeech/README.md`](data/slidespeech/README.md) for the contents and file format.

## ▶️ Reproducing the SlideSpeech results

Everything for the in-corpus SlideSpeech table (Table IV) is public. With both repositories installed and the dataset downloaded:

```bash
export TOA_REPO=/path/to/llm-asr-text-only-adaptation

#                          <setting>   <target domain>  <condition>
bash recipes/run.sh slidespeech agriculture  written
bash recipes/run.sh slidespeech agriculture  transcripts           # real transcripts (text-only upper bound)
bash recipes/run.sh slidespeech animation    conversational_1k
```

`recipes/run.sh` sets the data paths and τ = 0.5, then calls `$TOA_REPO/scripts/common/run_all.sh`, which queues the chained Slurm jobs: base training → base decoding → adaptation → decoding.
The base model is trained once and reused by every later run. Each run writes its WER to

```
$TOA_REPO/exp/doc_only_slidespeech/TOA/prompt_llama/<domain>_<condition>_tau_0.5/epoch_5/WER.txt
```

The base model is decoded on the source test set (`decode_output_*`) and on each target test set (`decode_output<domain>_*`), inside `$TOA_REPO/exp/doc_only_slidespeech/base/prompt_llama/epoch_5/`.
Both decodes write `WER.txt` there, so the last one to finish overwrites it. Get the base WER for one set with `python $TOA_REPO/wer_result.py <that folder>/decode_output<domain>`.

Available conditions:

| Condition | Adaptation text | Domains |
|---|---|---|
| `transcripts` | real target training transcripts | all |
| `written` | `data/slidespeech/<domain>/written.jsonl` | all |
| `conversational` | `data/slidespeech/<domain>/conversational.jsonl` | all |
| `conversational_1k` | `data/slidespeech/<domain>/conversational_1k.jsonl` (1,000 dialogs, Sec. VI-B) | Ag, An |
| `audio` | fine-tunes on the target *audio* (supervised topline, Fig. 3; not text-only) | all |

Every variable of the adaptation code can be overridden as an environment variable, e.g. `TOA_TAU_T=0.3 bash recipes/run.sh slidespeech animation written`; see its [`scripts/README.md`](https://github.com/idiap/llm-asr-text-only-adaptation/blob/main/scripts/README.md).
The SlideSpeech base model is the same as Table 3 of the Interspeech paper. If you have already trained it there, symlink `exp/table3/base` to `exp/doc_only_slidespeech/base` to skip training it again.

> [!NOTE]
> During adaptation, validation runs on the *target* dev set, as in our experiments. It only monitors the loss (epoch_5 is always the checkpoint decoded).
> Set `TOA_VAL_DATA_PATH` to the source dev set to keep target audio out of the loop entirely.

## 📊 Expected results

WER (%) as reported in the paper. τ = 0.5 for every run; the epoch_5 checkpoint unless stated otherwise.

**Table IV: SlideSpeech** (source Life/Talent/English; all targets unseen)

| Domain | Base | Transcripts | Written | Conversational | Conversational, 1k dialogs |
|---|---:|---:|---:|---:|---:|
| Agriculture | 16.25 | 16.01 | **16.09** | 16.27 | 16.17 |
| Animation | 16.45 | 15.55 ¹ | 16.22 | 16.13 | 15.68 |
| Musical Instr. | 15.16 | 14.09 | 14.84 | **14.15** | - |

The 1k column is reported in the text of Sec. VI-B (condition `conversational_1k`).
¹ epoch_4 checkpoint (`TOA_CKPT_FOLDER=epoch_4`).

Retrained models may differ from these numbers by a few tenths of WER (GPU non-determinism and Slurm/hardware differences).

**Table III: DefinedAI** and **Table V: cross-domain (DefinedAI → SlideSpeech)**: see [below](#-definedai-and-cross-domain-settings).

| Table III: DefinedAI | Base | Transcripts | Written | Conversational |
|---|---:|---:|---:|---:|
| Banking | 10.90 | 9.13 | 10.93 | 9.41 |
| Insurance | 10.15 | 8.84 | 9.87 | 8.89 |
| Healthcare | 6.85 | 6.13 | 7.63 | 6.29 |
| Telco (ood) | 20.12 | 17.61 | 19.19 | 17.86 |
| Retail (ood) | 20.48 | 17.59 | 18.79 | 17.18 |

| Table V: cross-domain | Base | Transcripts | Written | Conversational |
|---|---:|---:|---:|---:|
| Agriculture | 59.40 | 29.98 | 33.22 | 32.70 |
| Animation | 48.18 | 29.12 | 29.86 | 27.36 |
| Musical Instr. | 47.02 | 25.76 | 25.73 | 28.25 |

## 🔁 Regenerating the data from scratch

The released dataset (`bash scripts/download_data.sh`) is all you need to run the experiments; these steps show how to generate new data.
LLM generation is sampled, so new documents and dialogs will differ in wording from the released ones.

**0. Per-talk training transcripts** (the input of both pipelines; 51 / 141 / 20 talks):

```bash
python scripts/prepare_slidespeech_dialogs.py $TOA_REPO/data/slidespeech data/slidespeech_train_dialogs
```

**1. Documents** (benchmark construction; LSA + KMeans, 100 Optuna trials):

```bash
for d in agriculture animation musical_instruments; do
  python transcripts2docs/main.py data/slidespeech_train_dialogs/$d \
      -llm ollama:gemma4:31b -c kmeans -r lsa -o output/transcripts2docs/$d
done
```

**2. Written** text:

```bash
cd docs2transcripts
for d in agriculture animation musical_instruments; do
  python written.py -d ../data/slidespeech/$d/documents -o output/$d/written
  python to_jsonl.py output/$d/written output/$d/written.jsonl --tag $d
done
```

**3. Conversational** text. N defaults to the number of real dialogs when `-r` is given (51 / 141 / 20):

```bash
cd docs2transcripts
for d in agriculture animation musical_instruments; do
  python main.py -d ../data/slidespeech/$d/documents -r ../data/slidespeech_train_dialogs/$d \
                 -m ollama:gemma4:31b -o output/$d/0-shot
  python to_jsonl.py output/$d/0-shot output/$d/conversational.jsonl --tag $d
done

# 1,000 dialogs (Sec. VI-B)
for d in agriculture animation; do
  python main.py -d ../data/slidespeech/$d/documents -n 1000 -m ollama:gemma4:31b -o output/$d/0-shot-1k
  python to_jsonl.py output/$d/0-shot-1k output/$d/conversational_1k.jsonl --tag $d
done
```

With `-r`, `main.py` also writes the turn-length, perplexity and style-similarity metrics against the real dialogs to `output/<domain>/0-shot/results/`.
On a Slurm cluster, `scripts/slurm/submit.sh` starts a private Ollama server per job and splits the dialogs across a job array:

```bash
bash scripts/slurm/submit.sh --num-jobs 10 --sbatch "--partition=gpu" docs2transcripts/main.py \
     -d data/slidespeech/agriculture/documents -n 1000 -m ollama:gemma4:31b -o output/agriculture/0-shot-1k
```

**Utilities:** `python scripts/corpus_stats.py` prints the Table II statistics of `data/slidespeech/`.

## 🏢 DefinedAI and cross-domain settings

DefinedAI is a commercial corpus ([defined.ai](https://defined.ai)): we can distribute neither its audio and transcripts nor the documents and dialogs derived from them.
If you have access, `recipes/definedai/config.sh` and `recipes/cross_domain/config.sh` describe the expected file layout (`DEFINEDAI_DIR`, `DEFINEDAI_SYNTH_DIR`). Build the synthetic text with the same commands as above:

```bash
python transcripts2docs/main.py /path/to/definedai/banking_train_dialogs -llm ollama:gemma4:31b -c kmeans -r lsa -o output/definedai/banking
python docs2transcripts/main.py -d output/definedai/banking/docs -r /path/to/definedai/banking_train_dialogs -m ollama:gemma4:31b -o output/definedai/banking/0-shot
# + written.py / to_jsonl.py as above, then:
DEFINEDAI_DIR=... DEFINEDAI_SYNTH_DIR=... bash recipes/run.sh definedai banking conversational
DEFINEDAI_DIR=... DEFINEDAI_SYNTH_DIR=... bash recipes/run.sh definedai banking audio   # Fig. 3 topline
DEFINEDAI_DIR=... bash recipes/run.sh cross_domain agriculture written       # SlideSpeech target data ships here
```

**Few-shot prompting (Fig. 3, Banking).** Each *n*-shot condition is generated with three seeds, which select both the documents and the real example dialogs, and the WER is averaged over the three runs:

```bash
for k in 1 3 10; do for s in 42 9803 1123; do
  python docs2transcripts/main.py -d output/definedai/banking/docs -r /path/to/definedai/banking_train_dialogs \
         -k $k -s $s -m ollama:gemma4:31b -o output/definedai/banking/$k-shot_seed$s
  python docs2transcripts/to_jsonl.py output/definedai/banking/$k-shot_seed$s output/definedai/banking/$k-shot_seed$s.jsonl --tag banking
  DEFINEDAI_DIR=... TOA_TRAIN_DATA_PATH=$PWD/output/definedai/banking/$k-shot_seed$s.jsonl \
  EXPERIMENT_SETUP_NAME=banking_${k}shot_seed${s}_tau_0.5 bash recipes/run.sh definedai banking conversational
done; done
```

The source model is trained on DefinedAI Banking/Insurance/Healthcare (≈38 h). The targets are disjoint subsets of those three domains plus the unseen Telco and Retail.
The cross-domain setting trains the same DefinedAI base model and adapts it with the released SlideSpeech text.

## 📚 Citation

```bibtex
@inproceedings{burdisso26_slt,
  title     = {{No Audio, No Transcripts, No Problem: LLM-based ASR Adaptation Using Only Domain Documents}},
  author    = {Sergio Burdisso and Dairazalia Sánchez-Cortés and Esaú Villatoro-Tello and Thibault Bañeras-Roux and Manjunath K E and Kadri Hacioglu and Petr Motlicek and Andreas Stolcke},
  booktitle = {Proc. IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
}
```

The adaptation method itself:

```bibtex
@inproceedings{burdisso26_interspeech,
  title     = {{Avoiding Catastrophic Forgetting in Text-Only Adaptation of LLM-based ASR via Multi-View Text Denoising}},
  author    = {Sergio Burdisso and Esaú Villatoro-Tello and Thibault Bañeras-Roux and Shashi Kumar and Srikanth Madikeri and Pradeep Rangappa and Manjunath K E and Petr Motlicek and Andreas Stolcke},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {4597--4602},
  doi       = {10.21437/Interspeech.2026-3422},
}
```

If you use the released dataset, please also cite SlideSpeech (entry in [`data/slidespeech/README.md`](data/slidespeech/README.md)).

## 🧩 Models

This repository trains no models of its own. It uses the following public ones; none is redistributed here.

| Model | Used for | Location | License |
|---|---|---|---|
| Gemma 4 31B (instruction-tuned) | all LLM steps of both pipelines | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) (Ollama: `gemma4:31b`) | Apache-2.0 |
| LUAR-CRUD / LUAR-MUD | optional style-similarity evaluation (`docs2transcripts/main.py`) | [gabrielloiseau/LUAR-CRUD-sentence-transformers](https://huggingface.co/gabrielloiseau/LUAR-CRUD-sentence-transformers), [gabrielloiseau/LUAR-MUD-sentence-transformers](https://huggingface.co/gabrielloiseau/LUAR-MUD-sentence-transformers) | Apache-2.0 |
| spaCy `en_core_web_sm` | text preprocessing (`transcripts2docs/`) | [spacy/en_core_web_sm](https://huggingface.co/spacy/en_core_web_sm) | MIT |
| WavLM-Large | ASR speech encoder (in llm-asr-text-only-adaptation) | [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/wavlm) | MIT |
| Llama-3.2-3B-Instruct | ASR LLM decoder (in llm-asr-text-only-adaptation) | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Llama 3.2 Community License |

## 📄 License

Code: [MIT](LICENSE). The [dataset](#-dataset) is distributed separately under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as it is derived from the SlideSpeech transcripts.

This work was supported by the Idiap Research Institute and Uniphore collaboration project, and in part by the EU Horizon Europe project ELOQUENCE (grant number 101135916).
