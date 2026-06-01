================================================================
 BIST Stock Direction Prediction with LSTM / ALSTM / Adv-ALSTM
 Deep Learning Course Project
================================================================

Next-day UP/DOWN direction prediction for Borsa Istanbul (BIST)
stocks, using the LSTM, Attention-LSTM, and Adversarial-ALSTM
architectures from Feng et al. (2019, IJCAI).

----------------------------------------------------------------
ACADEMIC REFERENCE
----------------------------------------------------------------
Feng, F., Chen, H., He, X., Ding, J., Sun, M., & Chua, T. S. (2019).
"Enhancing Stock Movement Prediction with Adversarial Training."
IJCAI 2019.  arXiv:1810.09936
Official repo: https://github.com/fulifeng/Adv-ALSTM

----------------------------------------------------------------
DATA
----------------------------------------------------------------
- Stocks : THYAO (Turkish Airlines), GARAN (Garanti), AKBNK (Akbank)
- Source : yfinance (Yahoo Finance)
- Range  : 2015-01-01 -> 2026-05-26  (2904 trading days)
- USD conversion : every OHLC value divided by the daily USD/TRY
  rate, to remove the inflation scale effect.
- Features : 11 ratio features per day (3 intraday moves,
  2 daily returns, 6 SMA-momentum), train-only z-score normalized.
- Label : UP if daily return >= +0.55%, DOWN if <= -0.50%,
  neutral days are dropped.
- Split : Train 4261 / Validation 651 / Test 1424 (chronological).

----------------------------------------------------------------
MODELS (all from the same code base, repos/Adv-ALSTM/pred_lstm.py)
----------------------------------------------------------------
1. LSTM       - vanilla LSTM (unit=32, window=10 days)
2. ALSTM      - Attention LSTM (unit=4, window=5 days)
3. Adv-ALSTM  - ALSTM + adversarial training (unit=4, window=5 days)

----------------------------------------------------------------
PIPELINE (scripts/)
----------------------------------------------------------------
01_fetch_bist.py       Fetch OHLCV + USD/TRY, convert prices to USD
02_convert_format.py   OHLCV -> Adv-ALSTM 13-column EOD format
                       (11 features + label + RSI), train-only z-score
03_train_lstm.py       Train Vanilla LSTM
04_train_alstm.py      Train Attention LSTM
07_train_advalstm.py   Train Adv-ALSTM (adversarial training)
05_collect_results.py  Parse logs -> training-curve figures + summary
08_naive_baseline.py   Persistence & Majority naive baselines
09_full_metrics.py     Re-inference + full metric suite + 5 figures
10_metrics_html.py     full metrics -> Metrics.html (figures embedded)
11_arch_diagram.py     Clean architecture diagram PNG

(The deliverable documents in docs/ are already generated and
 included; the scripts that built them are not needed to use them.)

----------------------------------------------------------------
KEY RESULT (Test set, n=1424)
----------------------------------------------------------------
Model        Acc      MCC       Note
LSTM         0.4803   -0.0548   below random; overfit
ALSTM        0.5190   +0.0000   collapsed to "always DOWN"
Adv-ALSTM    0.5162   +0.0300   only deep model that learns a signal
Persistence  0.5197   +0.0380   naive baseline - beats all deep models
Majority     0.5190   +0.0000   naive baseline

Takeaway: no deep model meaningfully beats a trivial naive baseline,
so weak-form EMH cannot be rejected for BIST daily direction.

----------------------------------------------------------------
SETUP
----------------------------------------------------------------
conda env create -f environment.yml
conda activate advalstm
cd repos && git clone https://github.com/fulifeng/Adv-ALSTM.git
(Models were run on TensorFlow 2.15 with a TF 1.x -> 2.x compat shim.)

----------------------------------------------------------------
FOLDER STRUCTURE
----------------------------------------------------------------
data/      raw + converted data
scripts/   all pipeline scripts (see README_SCRIPTS.txt)
results/   training logs, metrics (JSON), figures
docs/      deliverables:
             Arch.html      architecture summary (rendered from MIMARI.md)
             Metrics.html   full metrics report + embedded figures
             MIMARI.md      markdown source of the architecture summary
repos/     Adv-ALSTM clone (model code)
