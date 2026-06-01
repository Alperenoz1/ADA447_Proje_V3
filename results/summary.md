# BIST LSTM, ALSTM and Adv-ALSTM Training Results

**Data**: THYAO + GARAN + AKBNK (USD-based), 2015-2026, 2904 trading days
**Split**: Train 2016-01 -> 2023-01 (4261), Val 2023-01 -> 2024-01 (651), Test 2024-01 -> 2026-05 (1424)
**Academic reference**: Feng et al. (2019) IJCAI, *Enhancing Stock Movement Prediction with Adversarial Training*

## Results Table

| Model | Best Val Acc | Best Val MCC | Best Test Acc | Best Test MCC |
|-------|--------------|--------------|---------------|---------------|
| **LSTM** | 0.5607 | +0.1017 | 0.4803 | -0.0548 |
| **ALSTM** | 0.5376 | +0.0449 | 0.5190 | +0.0000 |
| **Adv-ALSTM** | 0.5438 | +0.0792 | 0.5162 | +0.0300 |
| _Naive: Persistence_ | _-_ | _-_ | _0.5197_ | _+0.0380_ |
| _Naive: Majority-class_ | _-_ | _-_ | _0.5190_ | _+0.0000_ |
| _Random (theoretical)_ | _0.5000_ | _0.0000_ | _0.5000_ | _0.0000_ |

> **Naive baselines were computed on the test set, over the SAME set (1424 samples) as the models** (`08_naive_baseline.py`).
> Persistence = "tomorrow = last known direction" (momentum carry); Majority-class = constant prediction of the dominant train direction.

## Hyperparameters

### LSTM (Vanilla)
- Attention: OFF (-a 0)
- Sliding window: 10 days, Hidden: 32, L2: 10
- 50 epochs, batch 1024, Adam lr=0.01, Hinge loss

### ALSTM (Attention)
- Attention: ON (-a 1)
- Sliding window: 5 days, Hidden: 4, L2: 1
- 50 epochs, Adam lr=0.01, Hinge loss

### Adv-ALSTM (Adversarial + Attention)
- Attention: ON (-a 1), Adversarial training: ON
- beta_adv=0.01, epsilon_adv=0.05
- Sliding window: 5 days, Hidden: 4, L2: 1
- 50 epochs, Adam lr=0.01, Hinge loss

## Interpretation (for presentation)

- **LSTM** has the lowest test performance (~0.4803, below random) — a sign of overfitting.
- **ALSTM** beats LSTM on test accuracy (~0.5190); the attention mechanism contributes, albeit modestly.
- **Adv-ALSTM** is close to ALSTM on test accuracy (~0.5162), but has the **highest test MCC among the three at +0.0300** — the only positive test MCC.
- Adversarial training, even without an absolute accuracy gain, improves the model's **class balance and robustness**; this partially supports the Feng et al. (2019) paper claim for BIST.

### Naive Baseline Comparison (critical finding)

- **Persistence naive** (tomorrow = last known direction): Test Acc ~0.5197, MCC +0.0380 — **beats all three deep models on both accuracy and MCC.**
- **Majority-class naive** (always the dominant direction): Test Acc ~0.5190, MCC 0.0000 — note: this is almost identical to ALSTM's test result (~0.5190 / +0.0000), showing that ALSTM has practically **collapsed to the majority class** (learned no real signal).
- The only meaningful positive deep-model signal is Adv-ALSTM's MCC +0.0300; yet simple persistence (+0.0380) still beats it.
- **Conclusion**: No deep model meaningfully beats a trivial naive baseline → **weak-form EMH cannot be rejected for BIST daily direction prediction.** This is an honest, literature-consistent finding that would be invisible without the naive comparison.

## Figures (figures/)
- `accuracy_curves.png` - per-epoch accuracy (3 panels)
- `mcc_curves.png` - per-epoch MCC (3 panels)
- `comparison_bar.png` - best results bar chart (3 models)