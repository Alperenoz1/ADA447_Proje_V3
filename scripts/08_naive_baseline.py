#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_naive_baseline.py - Naive Baseline Karsilastirmasi

Modelin (LSTM/ALSTM/Adv-ALSTM) test edildigi TAM AYNI test seti uzerinde
iki klasik naive tahminci hesaplar ve accuracy/MCC dondurur:

  1) Majority-class (cogunluk sinifi): train'deki baskin yonu (up/down)
     her test ornegi icin sabit tahmin eder. MCC ~ 0 (sabit tahmin).
  2) Persistence (suregenlik / momentum carry): "yarin = son bilinen yon".
     Her test gunu icin bir onceki notr-olmayan gunun yonunu tahmin eder.

Test seti, repos/Adv-ALSTM/load.py mantigiyla birebir kurulur:
  - 13 kolon: 0-10 feature, 11=label, 12=rsi (kullanilmaz)
  - sadece notr-olmayan etiketler (|label| > 1e-8 -> +1/-1)
  - seq penceresinde sentinel (-123321) olmamali
  - gt = (label + 1) / 2  ->  +1 -> 1 (up), -1 -> 0 (down)
  - test araligi: tes_date (2024-01-02) -> seri sonu

Cikti: results/naive_baseline.json + konsol tablosu

Kullanim: python 08_naive_baseline.py
"""

import os
import json
import numpy as np
from datetime import datetime
from sklearn.metrics import accuracy_score, matthews_corrcoef

# ─── Sabitler (load.py + BIST patch ile ayni) ────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT    = os.path.join(SCRIPT_DIR, "..")
DATA_PATH  = os.path.join(PROJECT, "data", "advalstm_format", "ourpped")
DATES_PATH = os.path.join(PROJECT, "data", "advalstm_format", "trading_dates.csv")
OUT_JSON   = os.path.join(PROJECT, "results", "naive_baseline.json")

TRA_DATE = "2016-01-04"
VAL_DATE = "2023-01-02"
TES_DATE = "2024-01-02"
SEQ      = 5          # ALSTM/Adv-ALSTM seq; test periyodunda sentinel yok -> sonuc seq'ten bagimsiz
SENTINEL_THRESH = -123320.0


def load_eod():
    """Her ticker icin EOD matrisini ve ortak tarih indeksini yukle."""
    fnames = sorted(f for f in os.listdir(DATA_PATH)
                    if os.path.isfile(os.path.join(DATA_PATH, f)))
    data = []
    for f in fnames:
        arr = np.genfromtxt(os.path.join(DATA_PATH, f), dtype=float, delimiter=",")
        data.append(arr)
    dates = np.genfromtxt(DATES_PATH, dtype=str, delimiter=",")
    dates_index = {d: i for i, d in enumerate(dates)}
    return fnames, data, dates, dates_index


def collect_labels(data, lo, hi):
    """[lo, hi) araligindaki tum (ticker, gun) icin notr-olmayan etiketleri topla."""
    labels = []
    for date_ind in range(lo, hi):
        if date_ind < SEQ:
            continue
        for tic in range(len(data)):
            lab = data[tic][date_ind][-2]
            if abs(lab) > 1e-8 and data[tic][date_ind - SEQ:date_ind, :].min() > SENTINEL_THRESH:
                labels.append(lab)
    return np.array(labels)


def prev_direction(data, tic, date_ind):
    """date_ind'den geriye dogru ilk notr-olmayan etiketin yonu (+1/-1).
    Hic bulunamazsa +1 (up) varsay."""
    j = date_ind - 1
    while j >= 0:
        lab = data[tic][j][-2]
        if abs(lab) > 1e-8 and lab > SENTINEL_THRESH:
            return 1.0 if lab > 0 else -1.0
        j -= 1
    return 1.0


def main():
    print("=" * 64)
    print("Naive Baseline Karsilastirmasi")
    print("=" * 64)

    fnames, data, dates, dates_index = load_eod()
    tra_ind = dates_index[TRA_DATE]
    val_ind = dates_index[VAL_DATE]
    tes_ind = dates_index[TES_DATE]
    n_dates = len(dates)
    print(f"Ticker sayisi : {len(fnames)} ({', '.join(f.replace('.csv','') for f in fnames)})")
    print(f"Tarih araligi : {dates[0]} -> {dates[-1]}  ({n_dates} gun)")
    print(f"Index         : tra={tra_ind} val={val_ind} tes={tes_ind}")

    # ── Train etiketlerinden cogunluk sinifini bul ───────────────────────────
    tra_labels = collect_labels(data, tra_ind, val_ind)
    n_up_tra   = int((tra_labels > 0).sum())
    n_dn_tra   = int((tra_labels < 0).sum())
    majority   = 1.0 if n_up_tra >= n_dn_tra else -1.0
    print(f"\nTrain ornek   : {len(tra_labels)}  (up={n_up_tra}, down={n_dn_tra})")
    print(f"Cogunluk sinifi: {'UP (+1)' if majority > 0 else 'DOWN (-1)'}")

    # ── Test seti: gercek etiket + iki naive tahmin ──────────────────────────
    y_true, y_majority, y_persist = [], [], []
    for date_ind in range(tes_ind, n_dates):
        if date_ind < SEQ:
            continue
        for tic in range(len(data)):
            lab = data[tic][date_ind][-2]
            if abs(lab) > 1e-8 and data[tic][date_ind - SEQ:date_ind, :].min() > SENTINEL_THRESH:
                y_true.append(lab)
                y_majority.append(majority)
                y_persist.append(prev_direction(data, tic, date_ind))

    y_true     = np.array(y_true)
    y_majority = np.array(y_majority)
    y_persist  = np.array(y_persist)
    n_test     = len(y_true)
    n_up_tes   = int((y_true > 0).sum())
    print(f"Test ornek    : {n_test}  (up={n_up_tes}, down={n_test - n_up_tes})")

    # ── {0,1} uzayina cevir (evaluator.py ile ayni) ──────────────────────────
    def to01(a):
        return (a + 1) / 2

    gt   = to01(y_true)
    maj  = to01(y_majority)
    per  = to01(y_persist)

    results = {}
    for name, pred in [("majority_class", maj), ("persistence", per)]:
        acc = accuracy_score(gt, pred)
        mcc = matthews_corrcoef(gt, pred)
        results[name] = {"acc": round(float(acc), 4), "mcc": round(float(mcc), 4)}

    # ── Teorik referanslar ───────────────────────────────────────────────────
    results["random_theoretical"] = {"acc": 0.5, "mcc": 0.0}
    results["meta"] = {
        "n_test_instances": n_test,
        "test_up_ratio": round(n_up_tes / n_test, 4),
        "majority_class": "up" if majority > 0 else "down",
        "tes_date": TES_DATE,
        "seq": SEQ,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ── Konsol tablosu ────────────────────────────────────────────────────────
    print("\n" + "-" * 64)
    print(f"{'Baseline':<22}{'Test Acc':<12}{'Test MCC':<12}")
    print("-" * 64)
    print(f"{'Majority-class':<22}{results['majority_class']['acc']:<12.4f}{results['majority_class']['mcc']:<+12.4f}")
    print(f"{'Persistence':<22}{results['persistence']['acc']:<12.4f}{results['persistence']['mcc']:<+12.4f}")
    print(f"{'Random (teorik)':<22}{0.5:<12.4f}{0.0:<+12.4f}")
    print("-" * 64)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {OUT_JSON}")


if __name__ == "__main__":
    main()
