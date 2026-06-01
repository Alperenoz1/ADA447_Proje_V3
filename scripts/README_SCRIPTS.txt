================================================================
 SCRIPTS GUIDE  -  Adv-ALSTM-BIST
================================================================

All scripts are run from the scripts/ folder. UTF-8 output is set
automatically (PYTHONIOENCODING=utf-8).

----------------------------------------------------------------
RUN ORDER
----------------------------------------------------------------
  1) 01_fetch_bist.py
  2) 02_convert_format.py
  3) 03_train_lstm.py
  4) 04_train_alstm.py
  5) 07_train_advalstm.py
  6) 08_naive_baseline.py
  7) 05_collect_results.py
  8) 09_full_metrics.py
  9) 11_arch_diagram.py
 10) 10_metrics_html.py

----------------------------------------------------------------
DATA PREP
----------------------------------------------------------------
01_fetch_bist.py
  Downloads THYAO / GARAN / AKBNK and the USD/TRY rate from yfinance,
  divides every OHLC value by the daily rate (TL -> USD), and saves
  data/bist_raw/<TICKER>.csv.

02_convert_format.py
  Turns raw OHLCV into the Adv-ALSTM 13-column EOD format:
  11 normalized features + label + RSI. z-score statistics are fit on
  the TRAIN period only (before 2023-01-02) to avoid data leakage.
  Output: data/advalstm_format/ourpped/<TICKER>.csv + trading_dates.csv

----------------------------------------------------------------
TRAINING  (calls repos/Adv-ALSTM/pred_lstm.py)
----------------------------------------------------------------
03_train_lstm.py      Vanilla LSTM   (-a 0 -l 10 -u 32 -l2 10 -e 50)
04_train_alstm.py     Attention LSTM (-a 1 -l 5  -u 4  -l2 1  -e 50)
07_train_advalstm.py  Adv-ALSTM      (-a 1 -v 1 -la 0.01 -le 0.05
                                      -l 5 -u 4 -l2 1 -e 50)
  Each writes results/<model>/training_log.txt and a checkpoint at
  results/<model>/model. Batch size 1024, Adam lr=0.01, hinge loss.

----------------------------------------------------------------
EVALUATION & FIGURES
----------------------------------------------------------------
08_naive_baseline.py
  Computes Persistence ("tomorrow = last known direction") and
  Majority-class baselines on the exact same test set as the models.
  Output: results/naive_baseline.json

05_collect_results.py
  Parses the three training logs; produces accuracy_curves.png,
  mcc_curves.png, comparison_bar.png, summary.md and metrics.json.

09_full_metrics.py
  Restores the three checkpoints, re-runs inference, and computes the
  full metric suite (accuracy, balanced acc, precision/recall/F1 per
  class, MCC, Cohen kappa, ROC-AUC, confusion matrix) for all five
  predictors. Output: results/full_metrics.json + .md and 5 figures
  (metrics_confusion / heatmap / bars / perclass / roc).

11_arch_diagram.py
  Draws the clean architecture flow diagram -> results/figures/architecture.png

----------------------------------------------------------------
DOCUMENT BUILDERS  (docs/)
----------------------------------------------------------------
10_metrics_html.py  full_metrics.json   -> Metrics.html (figures embedded as base64)

Other items in docs/ are already generated and included; their build
scripts are not needed to use them:
  Arch.html   (architecture summary, rendered from MIMARI.md)
  MIMARI.md   (markdown source of Arch.html)

----------------------------------------------------------------
ENVIRONMENT
----------------------------------------------------------------
- Python 3.x with TensorFlow 2.15 (a TF 1.x -> 2.x compat shim is
  applied at the top of pred_lstm.py), numpy, pandas, scikit-learn,
  matplotlib, yfinance, markdown.
