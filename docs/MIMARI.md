# Architecture Summary — LSTM / ALSTM / Adv-ALSTM

**Deep Learning Course Project — Borsa İstanbul next-day direction prediction**
**Reference:** Feng et al. (2019), *Enhancing Stock Movement Prediction with Adversarial Training*, IJCAI.

A short, plain overview of how the model is built. (For the full metric breakdown see `Metrics.html`.)

---

## 1. What the model does

We show the network a short window of recent trading days. Each day is described by **11 numbers** (price-movement and momentum features). The network reads the window in order and outputs **one guess**: will the stock close **UP** or **DOWN** tomorrow? It is a binary (two-class) classifier.

Three model variants share the **same backbone** and differ only in what is added on top:

- **LSTM** — the plain version.
- **ALSTM** — LSTM **+ attention**.
- **Adv-ALSTM** — ALSTM **+ adversarial training**.

---

## 2. The pipeline (ALSTM / Adv-ALSTM)

```
   INPUT          PROJECTION        LSTM              ATTENTION          CONCAT            CLASSIFIER     OUTPUT
 ┌─────────┐    ┌───────────┐    ┌───────────┐    ┌──────────────┐   ┌──────────────┐   ┌──────────┐   ┌─────────┐
 │ 5 days  │ -> │ Linear    │ -> │ memory    │ -> │ weight the   │ ->│ h_T  +  a_con│ ->│ Linear   │-> │ sign()  │
 │ × 11    │    │ 11 -> 11  │    │ units     │    │ 5 days, then │   │ (last day +  │   │ → 1      │   │ UP/DOWN │
 │ features│    │ + tanh    │    │ (4 or 32) │    │ blend (a_con)│   │  context)    │   │ = logit  │   │         │
 └─────────┘    └───────────┘    └───────────┘    └──────────────┘   └──────────────┘   └──────────┘   └─────────┘
                                                        │  (ALSTM / Adv-ALSTM only)  │
                                                        └────────────────────────────┘

 Adv-ALSTM only:  a tiny worst-case nudge (ε·δ) is added to the CONCAT vector
                  before the classifier, and the SAME classifier is reused.

 Vanilla LSTM:    skips ATTENTION and CONCAT — only the last day's memory (h_T)
                  goes straight to the classifier.
```

*(A high-resolution version of this diagram is in `results/figures/architecture.png`.)*

---

## 3. Layer by layer

1. **Input** — a window of recent days, shape `[batch, days, 11]`. The window slides one day at a time, so each prediction uses the days just before the target day.

2. **Input Projection** — a small learned layer, `Linear(11 → 11)` followed by `tanh`. It keeps the size the same; it just reshapes the raw features into a form the LSTM digests more easily.

3. **LSTM** — the memory engine. It reads the days in order and keeps a running memory (the "hidden state"). Its size is the **unit** count: **32** for Vanilla LSTM, **4** for the two attention models. It produces one memory vector per day.

4. **Attention** *(ALSTM / Adv-ALSTM only)* — instead of using only the last day, attention scores **how important each day is**, turns those scores into weights that sum to 1 (softmax), and blends all the days into a single **context vector** `a_con`.

5. **Concatenation** *(ALSTM / Adv-ALSTM only)* — the last day's memory `h_T` and the attention context `a_con` are glued together into one longer vector, `fea_con`, so the model uses both "what just happened" and "what mattered most".

6. **Classifier** — a final `Linear(… → 1)` layer collapses everything into a single number, the **logit**.

7. **Output** — the **sign** of the logit is the answer: positive → **UP**, negative → **DOWN**.

**Adversarial step (Adv-ALSTM only):** during training, a tiny worst-case perturbation `ε·δ` (ε = 0.05) is added to `fea_con` and pushed through the **same** classifier. Forcing the model to stay correct on this hardened version makes its decisions more robust.

---

## 4. The three models at a glance

| Feature | Vanilla LSTM | ALSTM | Adv-ALSTM |
|---|---|---|---|
| Attention | – | ✓ | ✓ |
| Adversarial training | – | – | ✓ |
| Memory units (U) | 32 | 4 | 4 |
| Window length | 10 days | 5 days | 5 days |
| Classifier input | last day `h_T` | `h_T` + context | `h_T` + context |

---

## 5. Shapes at a glance (ALSTM / Adv-ALSTM)

```
[B, 5, 11] → (projection) → [B, 5, 11] → (LSTM) → [B, 5, 4]
           → (attention + concat) → fea_con [B, 8] → (classifier) → logit [B, 1] → UP / DOWN
```

`B` = batch size · 11 = features per day · 5 = days in the window · 4 = memory units · 8 = 2 × 4 (last day + context).

---

## 6. Training in one line

Hinge loss · Adam optimizer (learning rate 0.01) · 50 epochs · batch size 1024. The model is selected on the validation set and reported on a held-out test set it never saw during training.
