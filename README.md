# ESM-C3

**Training, calibration, and inference code for C3 homotrimer sequence screening and AlphaFold 3 multi-state structural gating.**

ESM-C3 combines a fast sequence-level classifier (frozen **ESM-2 150M** + **MLP**) with an interpretable, biophysically constrained **AlphaFold 3 (AF3) multi-state hard gate** (`C1 / C2 / C3 / C4`) to screen and identify C3-specific homotrimeric proteins.

> This repository contains the training, calibration, and inference code, calibrated threshold configuration, and the TriP dataset PDB entry list (`data/Positive and negative data.xlsx`; 484 positive and 481 negative PDB IDs). Pretrained model weights are not bundled.

---

## Overview

This work presents an integrated computational workflow combining protein-language-model-based sequence classification, symmetry-constrained scaffold redesign, and multi-model structural/developability evaluation. First, a TriP dataset was assembled from PDB entries containing 484 positive and 481 negative sequences, and ESM-C3 was developed by encoding sequences with a pretrained protein language model (ESM) and attaching a fine-tuned MLP downstream classifier, with the best configuration reaching an F1 score of 0.945. For AI-guided trimer scaffold redesign, RFdiffusion3 generated alternative backbones with threefold rotational symmetry, ProteinMPNN proposed compatible sequences, and ESM-C3 provided an additional sequence filter; candidates were then evaluated using multiple models, including AlphaFold 3, SAP proxy, GraphSol, and GROMACS, to assess interface quality, solubility, and structural stability. Machine learning using L2-regularized logistic regression was used to optimize workflow parameters and thresholds, achieving a precision of 0.901 and an accuracy of 0.869. Computationally, the designed sequences showed 0.57–0.67 sequence identity to parent 3OL0 but predicted TM-scores of 0.91–0.95; in particular, TriP3 retained a predicted structure highly similar to 3OL0 (TM-score 0.95) despite only 0.67 sequence identity, indicating that the workflow can preserve the overall threefold-symmetric architecture while remodeling local sequence and interface features.

---

## Architecture Overview

```text
Monomer FASTA
  │
  ▼
[Stage 1] Sequence-Only C3 Classifier (esm_c3 + scripts/sequence/)
  ├── Frozen ESM-2 150M (esm2_t30_150M_UR50D, D = 640)
  ├── Concatenated pooling: [mean; max; BOS] -> 1920-d
  ├── MLP head: LayerNorm -> Linear(1920, 1024) -> GELU -> Dropout(0.2)
  │                       -> Linear(1024, 256)  -> GELU -> Dropout(0.2)
  │                       -> Linear(256, 1)     -> Sigmoid
  └── Gate: standard 20 AA AND P(C3 | sequence) >= 0.5
  │
  ▼
[Stage 2] AlphaFold 3 Multi-State Structural Gate (scripts/af3_gate/)
  ├── Explicit homooligomer inputs: C1, C2, C3, C4
  ├── State metrics: C1 pLDDT, C3 pLDDT, C3 ipAE, ΔpLDDT = C3 - max(C2, C4)
  ├── C3 assembly metrics: BSA/chain, inter-chain atom contacts (5 Å),
  │                        interface pLDDT (8 Å), assembly ipAE, n_chains == 3, homomeric
  └── Calibrated interpretable hard gate (configs/calibrated_hard_gate_v1.json)
```

---

## Repository Structure

```text
ESM-C3/
├── configs/
│   └── calibrated_hard_gate_v1.json         # Calibrated biophysical hard-gate thresholds
├── data/
│   └── Positive and negative data.xlsx      # TriP dataset PDB entry list (484 Positive, 481 Negative)
├── esm_c3/
│   ├── config.py                            # Default architecture & training hyperparameters
│   ├── model/
│   │   ├── encoder.py                       # Frozen ESM-2 encoder wrapper
│   │   ├── pooling.py                       # [mean; max; BOS] pooling
│   │   └── classifier.py                    # MLPClassifier, C3Classifier, checkpoint loader
│   ├── data/
│   │   ├── dataset.py                       # PyTorch Dataset for CSV splits
│   │   └── make_dataset.py                  # Deduplication & train/val/test split builder
│   ├── utils/
│   │   ├── metrics.py                       # AUROC, AUPRC, Balanced Acc, Precision/Recall, MCC
│   │   ├── seed.py                          # Deterministic seeding
│   │   └── seq_utils.py                     # FASTA I/O, 20-AA validation, monomerization
│   └── structure/
│       └── struct_utils.py                  # Shrake-Rupley BSA, contacts, interface pLDDT, ipAE
├── scripts/
│   ├── sequence/
│   │   ├── train.py                         # Train ESM-2 + MLP on train/val/test splits
│   │   ├── train_5fold.py                   # 5-fold CV OOF training & optional joint gate eval
│   │   ├── evaluate.py                      # Evaluate checkpoint on labeled CSV
│   │   ├── predict_fasta.py                 # Run sequence-only C3 inference on FASTA
│   │   ├── merge_mpnn_fastas.py             # Optional: merge ProteinMPNN FASTAs
│   │   └── filter_mpnn_score.py             # Optional: ProteinMPNN global_score pre-filter
│   └── af3_gate/
│       ├── make_af3_multistate_inputs.py          # Generate C1/C2/C3/C4 AF3 JSON inputs
│       ├── make_multistate_inputs_from_c1_data.py # Reuse C1 MSA/template JSONs for C2/C3/C4
│       ├── collect_af3_state_metrics.py           # Extract per-state pLDDT, ipAE, chain checks
│       ├── screen_c3_states.py                    # Level 1.5 / 2 / 3 multi-state screening
│       ├── collect_c3_models.py                   # Flatten passing C3 CIF/JSON files
│       ├── filter_c3_assembly.py                  # Level 4 C3 geometry & interface assembly gate
│       ├── evaluate_c3_reference.py               # Optional reference-aware CA RMSD check
│       ├── summarize_c3_final.py                  # Final C3 specificity summary
│       ├── tune_hard_thresholds.py                # Constrained 5-fold OOF hard-gate calibration
│       ├── tune_joint_af3_ml.py                   # Optional baseline: staged joint AF3 LR tuning
│       └── apply_joint_af3_ml.py                  # Optional baseline: apply joint AF3 LR gate
├── pipelines/
│   ├── run_sequence_screen.sh               # Stage 1 end-to-end sequence screening wrapper
│   ├── run_af3_c3_gate.sh                   # Stage 2 end-to-end AF3 C3 hard-gate wrapper
│   └── run_af3_multi_gpu.sh                 # Configurable multi-GPU AF3 batch launcher
├── pyproject.toml
└── requirements.txt
```

---

## Installation

Python >= 3.10 is recommended.

```bash
pip install -r requirements.txt
# Optional editable install
pip install -e .
```

The frozen ESM-2 backbone (`esm2_t30_150M_UR50D`) is downloaded automatically by `fair-esm` on first use, or you may pass a local `.pt` weight path via `--model-name`.

---

## Stage 1: Sequence Classifier Training & Inference

### 1. Prepare Train / Validation / Test Splits

Given positive (C3 homotrimer) and negative (non-C3) FASTA files:

```bash
python -m esm_c3.data.make_dataset \
  --positive-fasta /path/to/c3_positive.fasta \
  --negative-fasta /path/to/non_c3_negative.fasta \
  --output-dir data/splits \
  --seed 42
```

### 2. Train the ESM-C3 Classifier

```bash
python scripts/sequence/train.py \
  --splits-dir data/splits \
  --output-dir outputs/esm_c3_mlp \
  --model-name esm2_t30_150M_UR50D \
  --epochs 50 \
  --batch-size 32 \
  --lr 2e-4 \
  --weight-decay 1e-2 \
  --seed 42 \
  --device cuda \
  --precompute-embeddings \
  --save-head-only
```

- `--precompute-embeddings` caches frozen ESM-2 pooled embeddings once before training the MLP head (numerically equivalent, substantially faster).
- `--save-head-only` saves only the trainable MLP head (`best_mlp_head.pt`, ~9 MB). Omit it to save the full state dictionary (`best_model.pt`). Both formats are supported seamlessly by `evaluate.py` and `predict_fasta.py`.

### 3. 5-Fold Cross-Validation (OOF Training & Evaluation)

```bash
python scripts/sequence/train_5fold.py \
  --positive-fasta /path/to/c3_positive.fasta \
  --negative-fasta /path/to/non_c3_negative.fasta \
  --output-dir outputs/cv5_esm150m_mlp \
  --epochs 50 \
  --seed 42 \
  --device cuda
```

To use pre-defined folds (e.g., to align with AF3 benchmark tables for joint hard-gate evaluation), pass `--splits-csv /path/to/folds.csv` (columns `id,label,fold[,sequence]`) and optionally `--stage-table` and `--level4-table`.

### 4. Evaluate on a Labeled Test Set

```bash
python scripts/sequence/evaluate.py \
  --checkpoint outputs/esm_c3_mlp/best_mlp_head.pt \
  --test-csv data/splits/test.csv \
  --require-standard-aa20 \
  --out-csv outputs/esm_c3_mlp/eval_predictions.csv \
  --out-json outputs/esm_c3_mlp/eval_summary.json
```

### 5. Run Sequence-Only Inference on New Candidates

```bash
python scripts/sequence/predict_fasta.py \
  --fasta /path/to/candidates.fasta \
  --checkpoint outputs/esm_c3_mlp/best_mlp_head.pt \
  --threshold 0.5 \
  --device cuda \
  --out-csv outputs/screen/sequence_only_predictions.csv \
  --out-keep-fasta outputs/screen/sequence_only.keep.fasta \
  --out-keep-ids outputs/screen/sequence_only.keep_ids.txt \
  --out-drop-ids outputs/screen/sequence_only.drop_ids.txt
```

Or use the Stage 1 shell wrapper (supports optional ProteinMPNN FASTA merging and `global_score` pre-filtering):

```bash
CHECKPOINT=outputs/esm_c3_mlp/best_mlp_head.pt \
INPUT_FASTA=/path/to/candidates.fasta \
OUT_DIR=outputs/screen \
DEVICE=cuda \
bash pipelines/run_sequence_screen.sh
```

---

## Stage 2: AlphaFold 3 Multi-State Screening & Hard-Gate Calibration

### Calibrated Interpretable Hard-Gate Thresholds (`configs/calibrated_hard_gate_v1.json`)

A candidate passing Stage 1 (`pred_label == 1`) is accepted as C3-specific when all of the following conditions hold:

| Criterion | Threshold |
| --- | --- |
| Monomer `C1 pLDDT` | `>= 80.0` |
| Trimer `C3 pLDDT` | `>= 76.282667` |
| Trimer `C3 ipAE` | `<= 14.225889 Å` |
| `C3 pLDDT - max(C2, C4) pLDDT` | `>= -6.6628` (non-informative if `C2`/`C4` missing) |
| Mean BSA per chain | `>= 500.0 Å²` |
| Inter-chain heavy-atom contacts (5 Å) | `>= 100` |
| Interface residue CA pLDDT (8 Å) | `>= 79.4442` |
| Assembly `ipAE` | `<= 24.0 Å` |
| Chain count & stoichiometry | `n_chains == 3` and `homomeric_by_atoms == 1` |

### 1. Run Multi-State AF3 Screening Pipeline

```bash
# Generate C1/C2/C3/C4 AF3 JSONs and evaluate existing AF3 outputs (RUN_AF3=0),
# or execute AF3 via your local runner script (RUN_AF3=1 RUN_AF3_SCRIPT=/path/to/runner.sh):
INPUT_FASTA=outputs/screen/sequence_only.keep.fasta \
OUT_DIR=outputs/af3_c3_gate \
RUN_AF3=0 \
bash pipelines/run_af3_c3_gate.sh
```

Final decisions are written to:
- `outputs/af3_c3_gate/tables/final_c3_summary.tsv`
- `outputs/af3_c3_gate/ids/final_c3.keep_ids.txt`
- `outputs/af3_c3_gate/ids/final_c3.drop_ids.txt`

### 2. Calibrate Hard-Gate Thresholds (Constrained 5-Fold OOF)

Given labeled 5-fold sequence predictions and collected AF3 benchmark tables:

```bash
python scripts/af3_gate/tune_hard_thresholds.py \
  --seq-predictions outputs/cv5_esm150m_mlp/sequence_only_oof_predictions.csv \
  --stage-table /path/to/level3_c3_state_screen.tsv \
  --level4-table /path/to/level4_c3_assembly.tsv \
  --outdir outputs/hard_threshold_calibration \
  --preset constrained_design_reasonable \
  --objective balanced \
  --seed 42
```

### 3. Optional Baseline: Joint AF3 Logistic Regression Gate

For comparative benchmarking against the interpretable hard gate, staged Logistic Regression tuning and inference scripts are provided in:
- `scripts/af3_gate/tune_joint_af3_ml.py`
- `scripts/af3_gate/apply_joint_af3_ml.py`
