<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: MIT
-->

# Document-Grounded SlideSpeech

The [dataset](https://www.idiap.ch/dataset/document-grounded-slidespeech) is published on Zenodo (CC BY-SA 4.0, DOI [10.34777/vqw7-sh04](https://doi.org/10.34777/vqw7-sh04)) and is not stored in this repository.
Download it into this folder, where the recipes expect it, from the repository root:

```bash
bash scripts/download_data.sh
```

Synthetic domain documents and document-derived adaptation text for [SlideSpeech](https://slidespeech.github.io/), released with the IEEE SLT 2026 paper *"No Audio, No Transcripts, No Problem: LLM-based ASR Adaptation Using Only Domain Documents"*.

SlideSpeech pairs audio with transcripts but has no documents.
This dataset provides the missing side for all the SlideSpeech domains used in the paper:
- **synthetic domain documents**, built from the training transcripts only, for the source mixture (Life/Talent/English) and the three target domains (Agriculture, Animation, Musical Instruments);
- the **adaptation text** used for the target domains.

Combined with the audio and transcripts of SlideSpeech, they form aligned audio-transcript-document triples.

No audio and no original transcripts are included.
The SlideSpeech partitions (utterance ids + normalized transcripts) are the ones shipped with [llm-asr-text-only-adaptation](https://github.com/idiap/llm-asr-text-only-adaptation/tree/main/data/slidespeech).

## Contents

```
<domain>/
├── documents/<topic_id>/doc_0.md   one Markdown document per discovered topic
├── topics.json                     topic label, keywords, extracted entities and representative transcripts
├── written.jsonl                   "Written" adaptation text (the documents' sentences)            [target domains]
├── conversational.jsonl            "Conversational" text: N zero-shot dialogs, N = #real training dialogs  [target domains]
└── conversational_1k.jsonl         1,000 zero-shot dialogs (Sec. VI-B)                           [agriculture, animation]

life_talent_english/                source domains: documents/ and topics.json only
```

| Domain | #Docs | Written #Sent | Conversational #Dlg / #Utt | 1k #Dlg / #Utt |
|---|---:|---:|---:|---:|
| Life/Talent/English (source) | 25 | - | - | - |
| Agriculture | 21 | 1,527 | 51 / 1,804 | 1,000 / 40,045 |
| Animation | 25 | 3,018 | 141 / 4,394 | 1,000 / 30,611 |
| Musical Instruments | 19 | 1,168 | 20 / 600 | - |

## Generation setup

The pipelines run on [SDialog](https://github.com/idiap/sdialog) 0.4.9, with Gemma 4 31B as in the paper.

- **Documents** (`documents/`, `topics.json`): transcripts → topics (LSA + KMeans clustering tuned by Optuna, 100 trials) → topic labels → entities/keywords → one Markdown document per topic.
  Each document ends with a `## Coverage` checklist written by the LLM. Our generation scripts drop it before use (split on `## Coverage`).
- **Written** (`written.jsonl`): the documents' sentences normalized to the ASR transcript format, each in two normalizations (v1 spells out `#`/`-` as `NUMBER`/`DASH`, v2 drops them).
- **Conversational** (`conversational*.jsonl`): zero-shot LLM-generated call transcripts, each grounded in one document sampled at random (temperature 2, document-sampling seed 42).

## JSONL format

One utterance per line, in the format read by the text-only adaptation code:

```json
{"key": "dialog_0_banking_AGENT_0.json", "source": "empty.wav", "target": "HELLO THANK YOU FOR CALLING THE ECOLOGICAL INNOVATION HELP LINE", "keywords": []}
```

Only `target` is used during adaptation; `source` is a placeholder and is never opened.
`key` is `dialog_<i>_<tag>_<speaker>_<turn>.json`; the tag (`banking`) is just a label and has no effect.
Speaker labels (`AGENT`, `CUSTOMER`) are not part of the text, since they are not spoken.

## Usage

Clone the code repository and run `bash scripts/download_data.sh`, which places these files in `data/slidespeech/`, where the experiment recipes expect them.
See the code repository's README for the experiments.

## License

The documents, topic files and synthetic transcripts are derived from the SlideSpeech training transcripts, which are distributed under CC BY-SA 4.0 ([OpenSLR 144](https://www.openslr.org/144/)).
This dataset is therefore distributed under the same license, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see `LICENSE`).

## Citation

If you use this dataset, please cite our paper and SlideSpeech:

```bibtex
@inproceedings{burdisso26_slt,
  title     = {{No Audio, No Transcripts, No Problem: LLM-based ASR Adaptation Using Only Domain Documents}},
  author    = {Sergio Burdisso and Dairazalia Sánchez-Cortés and Esaú Villatoro-Tello and Thibault Bañeras-Roux and Manjunath K E and Kadri Hacioglu and Petr Motlicek and Andreas Stolcke},
  booktitle = {Proc. IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
}

@inproceedings{wang2024slidespeech,
  title     = {{SlideSpeech}: A Large Scale Slide-Enriched Audio-Visual Corpus},
  author    = {Wang, Haoxu and Yu, Fan and Shi, Xian and Wang, Yuezhang and Zhang, Shiliang and Li, Ming},
  booktitle = {ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {11076--11080},
  year      = {2024},
  organization = {IEEE}
}
```
