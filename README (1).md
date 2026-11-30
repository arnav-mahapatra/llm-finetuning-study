# When Is Fine-Tuning Worth It?

### An empirical study of parameter-efficient language model adaptation for noisy structured information extraction

![Status](https://img.shields.io/badge/status-planned%20%2F%20early%20development-orange) ![Focus](https://img.shields.io/badge/focus-LLM%20fine--tuning-blue) ![Method](https://img.shields.io/badge/method-LoRA%20%2F%20QLoRA-purple)

> **Project status:** Experimental design and implementation plan. The architecture, model choices, datasets, and hyperparameters described below are **proposed**, not completed experiments. Results will be added only after they have been measured.

## Overview

**When Is Fine-Tuning Worth It?** investigates a practical question: **When does parameter-efficient fine-tuning provide enough improvement over prompting to justify its additional training and operational cost?**

The case study is **structured information extraction from noisy invoice-like text**, with an interest in Indian B2B/GST invoice formats where appropriate datasets are available. The system takes unstructured or OCR-like *text* and aims to produce schema-valid JSON containing fields such as invoice number, date, parties, amounts, tax information, and line items—subject to what the selected dataset can reliably support.

This is an **independent empirical engineering study**, not a claim of a new fine-tuning algorithm. Negative or inconclusive results are meaningful outcomes.

**Scope:** Text-based extraction only. Building an OCR model, a frontend, and a production API are outside the initial scope.

## Research questions

| Question | What will be measured |
|---|---|
| **RQ1 · Prompting vs. fine-tuning** | Do LoRA/QLoRA adapters improve extraction and JSON validity over zero-shot and few-shot prompting? |
| **RQ2 · Data efficiency** | How does performance change with the number of labeled training examples? |
| **RQ3 · Adapter rank** | How do LoRA rank, trainable parameter count, quality, and compute interact? |
| **RQ4 · Robustness** | How well do methods generalize to controlled text noise and unseen invoice templates? |
| **RQ5 · Cost–benefit** | When are deterministic rules or prompting sufficient, and when is training worthwhile? |

## Proposed system architecture

The project is an **experimental ML pipeline**, not a microservices application. Dataset construction comes before model comparisons; all methods use a **shared evaluation contract**.

```text
                         RAW TEXT DATASETS
                      (invoices / receipts)
                                │
                                ▼
                    Inspect → Clean → Label
                                │
                                ▼
                    Define & validate JSON schema
                                │
                                ▼
                 Group-aware split / leakage checks
                                │
               ┌────────────────┼──────────────────┐
               ▼                ▼                  ▼
             TRAIN          VALIDATION            TEST
               │                │                  │
               ▼                │                  ▼
       Controlled augmentation  │       ┌─────────────────────────┐
       + instruction formatting │       │ Evaluation partitions   │
               │                │       │ • Clean                │
               │                │       │ • Noisy (paired)       │
               │                │       │ • Unseen templates/OOD │
               │                │       └────────────┬────────────┘
               │                │                    │
               ├────────────────┐                    │
               │                │                    │
               ▼                ▼                    │
      Prompting baselines   LoRA / QLoRA SFT         │
       • Zero-shot         • Frozen base model       │
       • Few-shot          • Trainable adapters      │
               │            • Checkpoints           │
               │                │                    │
               └────────┬───────┘                    │
                        ▼                            │
             Unified model inference ◄───────────────┘
                        │
                        ▼
              JSON parsing & schema validation
                        │
                        ▼
               Unified extraction evaluator
                        │
                        ▼
           Quality + robustness + compute metrics
                        │
                        ▼
               Error analysis & comparisons
                        │
                        ▼
             Figures / reports / reproducibility

  Additional independent paths:
  • Rule-based extractor ─────────► same evaluation inputs/metrics
  • From-scratch LoRALinear ──────► mathematical/unit tests only
                                   (not the production SFT trainer)
```

### Architecture decisions

1. **Data and schema first.** Final extraction fields are determined by the actual dataset and label quality, not by an aspirational invoice schema.
2. **Leakage-resistant evaluation.** Split original documents and template/vendor groups *before* generating noisy variants. Training demonstrations never come from the test set.
3. **Comparable baselines.** Use the same base model/revision, schema, evaluation inputs, decoding settings, and hardware for primary model comparisons where applicable.
4. **Separate learning implementation from training.** A small `LoRALinear` layer will be built and tested in PyTorch for conceptual understanding; actual supervised fine-tuning will use Hugging Face PEFT/TRL.
5. **One evaluator.** Deterministic extraction, zero-shot, few-shot, and fine-tuned predictions flow through shared validation and metrics. The rule-based baseline is evaluated only on fields it supports, with coverage reported.
6. **Reproducibility over scale.** Record seeds, data versions, model revisions, hyperparameters, training steps, and compute measurements. Favor a small controlled study over large untracked runs.

## Task example

Illustrative input (not necessarily a dataset example):

```text
Invoice No: INV-1023
Date: 12/11/2026
Seller: ABC Traders
Product: Wireless Mouse
Qty: 2
Rate: Rs. 500
GST: 18%
Total: Rs. 1,180
```

Illustrative normalized output (the **final schema is not yet fixed**):

```json
{
  "invoice_number": "INV-1023",
  "invoice_date": "2026-11-12",
  "seller_name": "ABC Traders",
  "currency": "INR",
  "line_items": [
    {
      "description": "Wireless Mouse",
      "quantity": 2,
      "unit_price": 500,
      "tax_rate": 18
    }
  ],
  "grand_total": 1180
}
```

## Methodology

### 1. Dataset preparation

Potential sources include public invoice/receipt extraction datasets such as **CORD**, **SROIE**, appropriate public invoice collections, and carefully documented synthetic examples. These datasets are **not assumed to be equivalent to Indian B2B invoices**. Dataset selection will consider license, text availability, labels, target domain, and reliable field coverage.

The data pipeline will:

- Assign stable example/source identifiers and track provenance.
- Validate each ground-truth JSON object against the chosen schema.
- Keep near-duplicates and all variants of a source document in the same split.
- Hold out template/vendor groups for out-of-distribution (OOD) evaluation where feasible.
- Generate controlled OCR-*like* text perturbations without silently altering label meaning.
- Track whether each sample is real or synthetic and preserve paired clean/noisy examples.

**Provisional data target:** Up to 1,000 training examples, approximately 50–100 validation examples, approximately 100 in-distribution test examples, and approximately 50–100 unseen-template examples, subject to data quality and feasibility.

### 2. Baselines

| Method | Description |
|---|---|
| **Deterministic rules** | Regular expressions/parsers for suitable fields (e.g., explicit invoice IDs, dates, GSTIN, totals); report field coverage. |
| **Zero-shot prompting** | Task instruction and target schema, without demonstrations. |
| **Few-shot prompting** | Same instruction/schema plus representative examples sourced only from training data (initially up to five). |
| **LoRA/QLoRA SFT** | Same base model adapted using supervised fine-tuning, evaluated using a consistent inference contract. |

### 3. Model adaptation

**Provisional candidate family:** Qwen2.5 Instruct, beginning with a smaller model for smoke tests and evaluating a 1.5B model if resources permit. Model and revision will be finalized after checking license, available GPU memory, quantization support, and runtime.

LoRA introduces a low-rank update to frozen pretrained weights:

```text
W_adapted = W_frozen + (alpha / r) × B × A
```

An educational PyTorch implementation will test output dimensions, zero-initialized adaptation behavior, gradient flow, frozen base weights, parameter counts, and optimizer updates. For experimental training, the intended stack is **Transformers + PEFT + TRL**, with **4-bit NF4 QLoRA** only where compatible and feasible.

The following are **starting hypotheses for configuration**, not validated settings: rank 16, alpha 32, dropout 0.05, approximately 2e-4 learning rate, and 1–3 epochs. Batch size, sequence length, precision, and quantization are hardware- and dataset-dependent.

### 4. Controlled experiments

| Experiment | Initial comparison | Priority |
|---|---|---|
| **Prompting vs SFT** | Rules, zero-shot, few-shot, fine-tuned | P0 |
| **Data efficiency** | Smaller vs larger nested training subsets (candidate sizes: 50 / 250 / 1,000) | P0 |
| **LoRA rank** | Lower vs baseline rank (candidate ranks: 4 / 16 / 64) | P0 |
| **Robustness** | Clean, paired noisy, unseen-template inputs | P0 |
| **When not to fine-tune** | Quality and compute trade-offs by document/field difficulty | P0 analysis |
| **Adapter placement** | q/v only vs all supported linear modules | P1 |
| **Capability retention** | Base vs adapted model on an unrelated task subset | P1 |

The minimum intended training matrix is **three meaningful configurations**, subject to measured compute limits. Experimental findings will be marked preliminary until stronger baselines and repeated seeds support broader claims.

## Evaluation

All comparable approaches will use the same evaluation code and held-out data.

| Dimension | Planned metrics |
|---|---|
| **Structure** | JSON parse rate, schema validation rate, missing/extra fields, type errors |
| **Extraction** | Field-level exact match, precision/recall/F1, document-level exact match, line-item F1 where applicable |
| **Numbers** | Amount/quantity/tax accuracy; explicitly defined numeric tolerances |
| **Generalization** | Clean-to-noisy degradation, in-distribution vs unseen-template performance |
| **Efficiency** | Trainable parameters, training time, peak GPU memory, input/output tokens, inference latency |

Evaluation rules will be fixed before inspecting test results. Invalid JSON counts as an end-to-end failure; missing/ambiguous labels will not be silently treated as model errors. Results will include representative error categories, not only aggregate scores.

**Results:** Not yet available. No performance gains or training runs are claimed here.

## Proposed repository structure

The following layout is **a target structure, not a claim that every file currently exists**. Modules may be combined where simpler.

```text
llm-finetuning-study/
├── configs/
│   ├── base.yaml
│   └── experiments/
├── data/
│   ├── README.md                  # Data sources, licenses, preparation
│   ├── raw/                       # Local/untracked when restricted
│   └── processed/
├── src/
│   ├── schema.py                  # Output models and validation
│   ├── data_preparation.py        # Cleaning, splits, augmentation
│   ├── deterministic_baseline.py  # Rule-based extraction
│   ├── prompting.py               # Zero/few-shot prompts
│   ├── lora_from_scratch.py       # Educational adapter + tests
│   ├── model_loader.py            # Base/tokenizer initialization
│   ├── trainer.py                 # PEFT/TRL supervised fine-tuning
│   ├── inference.py               # Shared prediction interface
│   ├── metrics.py                 # Structured extraction metrics
│   └── evaluator.py               # Evaluation orchestration
├── experiments/
│   ├── run_baselines.py
│   ├── run_training.py
│   └── run_evaluation.py
├── tests/
├── notebooks/
├── results/
│   ├── metrics/
│   ├── predictions/
│   └── figures/
├── reports/
├── PROJECT_STATUS.md
├── requirements.txt
├── .gitignore
└── README.md
```

Large model weights, restricted datasets, credentials, and private invoices should **not** be committed.

## Planned technology stack

**Core:** Python, PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL, NumPy, pandas, Pydantic, pytest, Matplotlib, Git/GitHub.

**Conditional:** bitsandbytes for compatible quantized training, Hugging Face Hub for adapter publication, Kaggle/Colab or an available local GPU for compute. Weights & Biases or Unsloth may be considered only if they materially improve the experiment.

This list describes **intended tooling**, not packages already installed or verified.

## Reproducibility plan

Each run will record the dataset version, split strategy, model/revision, tokenizer, seed, adapter rank/alpha/target modules, quantization, learning rate, epochs, training steps, effective batch size, sequence length, trainable parameters, checkpoint path, evaluation results, elapsed time, and peak memory.

Reproduction commands and environment setup instructions will be added **after the first working end-to-end pipeline**. Until then, this README is an architecture and experiment plan rather than a runnable benchmark.

## Roadmap

- [ ] Finalize dataset, field schema, license checks, and compute environment
- [ ] Prepare validated, leakage-resistant dataset splits
- [ ] Implement and test `LoRALinear` from scratch
- [ ] Implement deterministic, zero-shot, and few-shot baselines
- [ ] Implement the shared schema-aware evaluator
- [ ] Complete a PEFT LoRA/QLoRA training smoke test
- [ ] Evaluate the first fine-tuned adapter
- [ ] Run reduced data-size and rank ablations
- [ ] Evaluate clean/noisy/unseen-template robustness
- [ ] Produce metrics tables, plots, and error analysis
- [ ] Publish reproducibility instructions and a technical report
- [ ] Optionally release an adapter/model card where licensing permits

**Priority rule:** Finish a valid P0 comparison before undertaking P1 reliability work or P2 extensions (larger models, other PEFT variants, production APIs, advanced statistics).

## Constraints and limitations

- Initial target: **20–25 focused hours**, excluding unpredictable GPU availability and queue/download time.
- Prefer free compute; adapt model size and experiment count to actual resources.
- The selected dataset may not support all Indian GST invoice fields.
- OCR-like text noise is **simulated input corruption**, not image recognition.
- A single model, narrow dataset, and single-seed runs will limit external validity.
- Training cost must be measured; a quality improvement alone does not prove fine-tuning is economical.
- No claims of research novelty, publication, robustness, or superiority will be made without supporting evidence.

## References

These papers inform the proposed methodology; this project does **not** claim to reproduce them:

1. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
2. Liu et al., [Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638).
3. Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
4. Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673).

---

*This repository will document both successful and unsuccessful experiments. The goal is to understand **when adaptation is warranted**, not to assume that fine-tuning always wins.*
