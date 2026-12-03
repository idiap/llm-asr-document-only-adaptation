<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: MIT
-->

# Recipes: running the experiments

Training and decoding are done by [idiap/llm-asr-text-only-adaptation](https://github.com/idiap/llm-asr-text-only-adaptation), unmodified.
This folder only provides the per-setting configuration it needs, in its own `config.sh` format:

| Folder | Paper table | Source (base model) | Targets |
|---|---|---|---|
| `slidespeech/` | IV | SlideSpeech Life/Talent/English | SlideSpeech Agriculture, Animation, Musical Instruments |
| `definedai/` | III | DefinedAI Banking/Insurance/Healthcare | DefinedAI Banking, Insurance, Healthcare, Telco, Retail |
| `cross_domain/` | V | DefinedAI Banking/Insurance/Healthcare | SlideSpeech Agriculture, Animation, Musical Instruments |

```bash
TOA_REPO=/path/to/llm-asr-text-only-adaptation bash recipes/run.sh <setting> <target_domain> <condition>
```

`run.sh` exports `TABLE_DIR=recipes/<setting>` and calls `$TOA_REPO/scripts/common/run_all.sh`.
That script sources `$TOA_REPO/scripts/common/config_defaults.sh`, which in turn sources our `config.sh`, which uses `common.sh`. The condition (`transcripts`, `written`, `conversational`, ...) selects the target-domain training file.

All settings use the adaptation code's defaults, with one change: **τ = 0.5 for every domain and condition** (σ<sub>a</sub> = σ<sub>ta</sub> = σ<sub>t</sub> ≈ 0.17).
The defaults are: projector-only base training and LoRA (r = 16, α = 32, q/v projections) adaptation, 5 epochs each, learning rate 1e-4, 1,000 warm-up steps, batch size 10, the prompt `Transcribe speech to text. Speech: <speech>.`, and "naive" noise.
Override any of them with environment variables (see the adaptation code's [`scripts/README.md`](https://github.com/idiap/llm-asr-text-only-adaptation/blob/main/scripts/README.md)), for example:

```bash
TOA_TAU_T=0.3 TOA_CKPT_FOLDER=epoch_4 bash recipes/run.sh slidespeech animation transcripts
TOA_TRAIN_DATA_PATH=/my/own/synthetic.jsonl bash recipes/run.sh slidespeech agriculture conversational
```
