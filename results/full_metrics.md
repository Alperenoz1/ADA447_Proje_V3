# All Models — Detailed Metrics Report (Test Set)

**Test set**: 2024-01-02 → 2026-05, 1424 samples (THYAO+GARAN+AKBNK, non-neutral days).
Classes: **UP (+1)** and **DOWN (0)**. ↑=UP class, ↓=DOWN class.

## Main Metrics Table

| Model | Acc | Bal.Acc | MacroF1 | MCC | Kappa | AUC |
|-------|-----|---------|---------|-----|-------|-----|
| **LSTM** | 0.4803 | 0.4741 | 0.4624 | -0.0548 | -0.0524 | 0.4833 |
| **ALSTM** | 0.5190 | 0.5000 | 0.3417 | +0.0000 | +0.0000 | 0.4860 |
| **Adv-ALSTM** | 0.5162 | 0.5150 | 0.5149 | +0.0300 | +0.0300 | 0.5151 |
| **Persistence** | 0.5197 | 0.5190 | 0.5190 | +0.0380 | +0.0380 | 0.5190 |
| **Majority** | 0.5190 | 0.5000 | 0.3417 | +0.0000 | +0.0000 | 0.5000 |

## Per-Class Metrics

| Model | Prec↑ | Rec↑ | F1↑ | Prec↓ | Rec↓ | F1↓ | Specificity |
|-------|-------|------|-----|-------|------|-----|-------------|
| **LSTM** | 0.443 | 0.309 | 0.364 | 0.499 | 0.639 | 0.561 | 0.639 |
| **ALSTM** | 0.000 | 0.000 | 0.000 | 0.519 | 1.000 | 0.683 | 1.000 |
| **Adv-ALSTM** | 0.497 | 0.485 | 0.491 | 0.533 | 0.545 | 0.539 | 0.545 |
| **Persistence** | 0.501 | 0.502 | 0.501 | 0.537 | 0.536 | 0.537 | 0.536 |
| **Majority** | 0.000 | 0.000 | 0.000 | 0.519 | 1.000 | 0.683 | 1.000 |

## Confusion Matrix (TN / FP / FN / TP)

| Model | TN | FP | FN | TP |
|-------|----|----|----|----|
| **LSTM** | 472 | 267 | 473 | 212 |
| **ALSTM** | 739 | 0 | 685 | 0 |
| **Adv-ALSTM** | 403 | 336 | 353 | 332 |
| **Persistence** | 396 | 343 | 341 | 344 |
| **Majority** | 739 | 0 | 685 | 0 |

## Figures

- `figures/metrics_confusion.png` — all confusion matrices
- `figures/metrics_heatmap.png` — predictor × metric heatmap (everything in one frame)
- `figures/metrics_bars.png` — summary metric bar chart
- `figures/metrics_perclass.png` — per-class P/R/F1
- `figures/metrics_roc.png` — ROC curves

## Interpretation

- **Majority** always predicts DOWN → Rec↑=0, F1↑=0; never catches the UP class (MCC=0).
- **Persistence** is balanced: non-zero recall on both classes, highest MCC/Kappa.
- Deep models have AUC ≈ 0.5 → raw logit scores are close to random in ranking power.
- No model clearly beats naive persistence → weak-form EMH cannot be rejected.