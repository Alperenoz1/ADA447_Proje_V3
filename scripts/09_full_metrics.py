#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_full_metrics.py - TUM MODELLER ICIN TAM METRIK PAKETI + FIGURLER

3 derin model (LSTM/ALSTM/Adv-ALSTM) icin kayitli checkpoint'lerden bellek-ici
inference yapar; 2 naive baseline (Persistence/Majority) icin test tahminlerini
uretir. Hepsine ayni zengin metrik paketini uygular:

  Accuracy, Balanced Accuracy, Precision/Recall/F1 (her sinif + makro/agirlikli),
  Specificity, MCC, Cohen's Kappa, ROC-AUC, Average Precision, Confusion Matrix.

Cikti:
  results/full_metrics.json
  results/full_metrics.md
  results/figures/metrics_confusion.png   (tum confusion matrix'ler)
  results/figures/metrics_heatmap.png     (predictor x metrik isi haritasi)
  results/figures/metrics_bars.png        (ozet metrik bar grafigi)
  results/figures/metrics_perclass.png    (sinif-bazli P/R/F1)
  results/figures/metrics_roc.png         (ROC egrileri)

Kullanim: python 09_full_metrics.py
"""

import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix,
    roc_auc_score, average_precision_score, roc_curve,
)

# ─── Yollar ──────────────────────────────────────────────────────────────────
HERE      = os.path.dirname(os.path.abspath(__file__))
PROJECT   = os.path.abspath(os.path.join(HERE, ".."))
REPO      = os.path.join(PROJECT, "repos", "Adv-ALSTM")
OURPPED   = os.path.join(PROJECT, "data", "advalstm_format", "ourpped")
DATES_CSV = os.path.join(PROJECT, "data", "advalstm_format", "trading_dates.csv")
RESULTS   = os.path.join(PROJECT, "results")
FIGDIR    = os.path.join(RESULTS, "figures")

TRA_DATE, VAL_DATE, TES_DATE = "2016-01-04", "2023-01-02", "2024-01-02"
SENTINEL_THRESH = -123320.0

# Repo'yu import yoluna ekle (pred_lstm + load + evaluator)
sys.path.insert(0, REPO)
os.chdir(REPO)  # load.py goreli '..'/trading_dates icin guvenli calisma dizini degil; mutlak yol kullaniyoruz
import pred_lstm                      # TF patch'i burada uygulanir
tf     = pred_lstm.tf                 # patched tf.compat.v1 alias
AWLSTM = pred_lstm.AWLSTM


# ─── Derin model inference (checkpoint restore) ──────────────────────────────
def infer_deep(name, att, adv, seq, unit, alp):
    """Kayitli checkpoint'i restore edip val+test ham logit tahminlerini dondur."""
    params = {"seq": seq, "unit": unit, "alp": alp, "bet": 0.01, "eps": 0.05, "lr": 0.01}
    ckpt = os.path.join(RESULTS, name, "model")
    m = AWLSTM(
        data_path=OURPPED, model_path=ckpt, model_save_path=ckpt,
        parameters=params, epochs=1, batch_size=1024, gpu=False,
        tra_date=TRA_DATE, val_date=VAL_DATE, tes_date=TES_DATE,
        att=att, hinge=1, fix_init=1, adv=adv, reload=1,
    )
    m.construct_graph()
    sess = tf.Session()
    saver = tf.train.Saver()
    saver.restore(sess, ckpt)
    tes_logit = sess.run(m.pred, {m.pv_var: m.tes_pv, m.wd_var: m.tes_wd, m.gt_var: m.tes_gt})
    val_logit = sess.run(m.pred, {m.pv_var: m.val_pv, m.wd_var: m.val_wd, m.gt_var: m.val_gt})
    sess.close()
    tf.reset_default_graph()
    return (tes_logit.flatten(), m.tes_gt.flatten().astype(int),
            val_logit.flatten(), m.val_gt.flatten().astype(int))


def logit_to_class(logit):
    """evaluator.py ile ayni: class = (sign(logit)+1)/2; 0.5'e esit olan -> 0 (DOWN)."""
    p = (np.sign(logit) + 1.0) / 2.0
    p[np.abs(p - 0.5) < 1e-8] = 0.0
    return p.astype(int)


# ─── Naive baseline'lar (08 ile ayni load.py mantigi) ────────────────────────
def naive_predictions(seq=5):
    fnames = sorted(f for f in os.listdir(OURPPED) if os.path.isfile(os.path.join(OURPPED, f)))
    data = [np.genfromtxt(os.path.join(OURPPED, f), dtype=float, delimiter=",") for f in fnames]
    dates = np.genfromtxt(DATES_CSV, dtype=str, delimiter=",")
    di = {d: i for i, d in enumerate(dates)}
    tra_i, val_i, tes_i, n = di[TRA_DATE], di[VAL_DATE], di[TES_DATE], len(dates)

    # train cogunluk sinifi
    up = dn = 0
    for d in range(tra_i, val_i):
        if d < seq:
            continue
        for t in range(len(data)):
            lab = data[t][d][-2]
            if abs(lab) > 1e-8 and data[t][d - seq:d, :].min() > SENTINEL_THRESH:
                up += lab > 0
                dn += lab < 0
    majority = 1.0 if up >= dn else -1.0

    def prev_dir(t, d):
        j = d - 1
        while j >= 0:
            lab = data[t][j][-2]
            if abs(lab) > 1e-8 and lab > SENTINEL_THRESH:
                return 1.0 if lab > 0 else -1.0
            j -= 1
        return 1.0

    y, p_persist, p_major = [], [], []
    for d in range(tes_i, n):
        if d < seq:
            continue
        for t in range(len(data)):
            lab = data[t][d][-2]
            if abs(lab) > 1e-8 and data[t][d - seq:d, :].min() > SENTINEL_THRESH:
                y.append(1 if lab > 0 else 0)
                p_persist.append(1 if prev_dir(t, d) > 0 else 0)
                p_major.append(1 if majority > 0 else 0)
    return np.array(y), np.array(p_persist), np.array(p_major)


# ─── Metrik paketi ───────────────────────────────────────────────────────────
def compute_all(y_true, y_pred, scores=None):
    """Ikili siniflandirma (0=DOWN, 1=UP) icin tum metrikleri hesapla."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    pr, rc, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weigh = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    out = {
        "n": int(len(y_true)),
        "n_up": int((y_true == 1).sum()),
        "n_down": int((y_true == 0).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_up": float(pr[1]), "recall_up": float(rc[1]), "f1_up": float(f1[1]),
        "precision_down": float(pr[0]), "recall_down": float(rc[0]), "f1_down": float(f1[0]),
        "specificity": float(rc[0]),                # DOWN recall = TNR
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_f1": float(weigh[2]),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }
    if scores is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, scores))
            out["avg_precision"] = float(average_precision_score(y_true, scores))
        except Exception:
            out["roc_auc"] = None; out["avg_precision"] = None
    else:
        # sert tahmin: ROC-AUC = balanced accuracy
        out["roc_auc"] = float(balanced_accuracy_score(y_true, y_pred))
        out["avg_precision"] = None
    return out


# ─── Figurler ────────────────────────────────────────────────────────────────
ORDER = ["LSTM", "ALSTM", "Adv-ALSTM", "Persistence", "Majority"]
COLS  = [("accuracy","Acc"), ("balanced_accuracy","Bal.Acc"),
         ("precision_up","Prec↑"), ("recall_up","Rec↑"), ("f1_up","F1↑"),
         ("precision_down","Prec↓"), ("recall_down","Rec↓"), ("f1_down","F1↓"),
         ("macro_f1","MacroF1"), ("weighted_f1","WeigF1"),
         ("mcc","MCC"), ("cohen_kappa","Kappa"), ("roc_auc","AUC")]


def fig_confusion(M):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, name in zip(axes.ravel(), ORDER):
        cm = M[name]["confusion"]
        mat = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
        im = ax.imshow(mat, cmap="Blues")
        ax.set_title(f"{name}\nAcc={M[name]['accuracy']:.3f}  MCC={M[name]['mcc']:+.3f}", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred DOWN", "Pred UP"], fontsize=9)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual DOWN", "Actual UP"], fontsize=9)
        tot = mat.sum()
        lo, hi = mat.min(), mat.max()
        for i in range(2):
            for j in range(2):
                c = mat[i, j]
                shade = 0.0 if hi == lo else (c - lo) / (hi - lo)   # hücrenin gerçek koyuluğu
                ax.text(j, i, f"{c}\n({c/tot*100:.1f}%)", ha="center", va="center",
                        fontsize=11, color="white" if shade > 0.55 else "black", fontweight="bold")
    axes.ravel()[-1].axis("off")
    fig.suptitle("Confusion Matrix — All Models (Test set, n=1424)", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, "metrics_confusion.png"), dpi=110, bbox_inches="tight"); plt.close()


def fig_heatmap(M):
    data = np.array([[ (M[n][k] if M[n][k] is not None else np.nan) for k,_ in COLS] for n in ORDER], dtype=float)
    # sutun-bazli renk normalizasyonu (ham deger annotate)
    norm = np.zeros_like(data)
    for j in range(data.shape[1]):
        col = data[:, j]; lo, hi = np.nanmin(col), np.nanmax(col)
        norm[:, j] = 0.5 if hi - lo < 1e-9 else (col - lo) / (hi - lo)
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.imshow(norm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels([c[1] for c in COLS], fontsize=10)
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER, fontsize=11)
    for i in range(len(ORDER)):
        for j in range(len(COLS)):
            v = data[i, j]
            ax.text(j, i, "—" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title("All Metrics — Predictor × Metric (color: column-relative; ↑=UP, ↓=DOWN class)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, "metrics_heatmap.png"), dpi=110, bbox_inches="tight"); plt.close()


def fig_bars(M):
    keys = [("accuracy","Accuracy"), ("balanced_accuracy","Balanced Acc"),
            ("macro_f1","Macro F1"), ("mcc","MCC"), ("cohen_kappa","Cohen κ")]
    x = np.arange(len(ORDER)); w = 0.16
    fig, ax = plt.subplots(figsize=(12, 5.5))
    colors = ["#0074D9","#2ECC40","#FF851B","#B10DC9","#FF4136"]
    for idx,(k,lab) in enumerate(keys):
        vals = [M[n][k] for n in ORDER]
        ax.bar(x + (idx-2)*w, vals, w, label=lab, color=colors[idx])
    ax.axhline(0.5, color="gray", ls="--", alpha=.5); ax.axhline(0, color="gray", ls="-", alpha=.3)
    ax.set_xticks(x); ax.set_xticklabels(ORDER, fontsize=11)
    ax.set_title("Summary Metric Comparison", fontsize=13, fontweight="bold")
    ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y", ls="--", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, "metrics_bars.png"), dpi=110, bbox_inches="tight"); plt.close()


def fig_perclass(M):
    x = np.arange(len(ORDER)); w = 0.13
    groups = [("precision_up","P↑","#0074D9"),("recall_up","R↑","#7FDBFF"),("f1_up","F1↑","#001f3f"),
              ("precision_down","P↓","#FF851B"),("recall_down","R↓","#FFDC00"),("f1_down","F1↓","#85144b")]
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for idx,(k,lab,c) in enumerate(groups):
        ax.bar(x + (idx-2.5)*w, [M[n][k] for n in ORDER], w, label=lab, color=c)
    ax.set_xticks(x); ax.set_xticklabels(ORDER, fontsize=11)
    ax.set_ylim(0,1); ax.set_title("Per-Class Precision / Recall / F1 (↑=UP, ↓=DOWN)", fontsize=13, fontweight="bold")
    ax.legend(ncol=6, fontsize=9, loc="upper center", bbox_to_anchor=(0.5,-0.08))
    ax.grid(axis="y", ls="--", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, "metrics_perclass.png"), dpi=110, bbox_inches="tight"); plt.close()


def fig_roc(roc_data, M):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    colors = {"LSTM":"#0074D9","ALSTM":"#2ECC40","Adv-ALSTM":"#FF851B"}
    for name, (fpr, tpr) in roc_data.items():
        ax.plot(fpr, tpr, lw=2.2, color=colors.get(name,"#999"),
                label=f"{name} (AUC={M[name]['roc_auc']:.3f})")
    # naive: sert tahmin -> tek nokta (FPR, TPR)
    for name, mk in [("Persistence","P"), ("Majority","s")]:
        cm = M[name]["confusion"]
        tpr = cm["TP"]/(cm["TP"]+cm["FN"]) if (cm["TP"]+cm["FN"])>0 else 0
        fpr = cm["FP"]/(cm["FP"]+cm["TN"]) if (cm["FP"]+cm["TN"])>0 else 0
        ax.scatter([fpr],[tpr], s=90, marker=mk, zorder=5,
                   label=f"{name} (Bal.Acc={M[name]['balanced_accuracy']:.3f})", edgecolor="k")
    ax.plot([0,1],[0,1], "--", color="gray", label="Random (AUC=0.5)")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — UP class (Test)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right"); ax.grid(ls="--", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, "metrics_roc.png"), dpi=110, bbox_inches="tight"); plt.close()


# ─── Markdown rapor ──────────────────────────────────────────────────────────
def write_md(M):
    L = ["# All Models — Detailed Metrics Report (Test Set)", "",
         "**Test set**: 2024-01-02 → 2026-05, 1424 samples (THYAO+GARAN+AKBNK, non-neutral days).",
         "Classes: **UP (+1)** and **DOWN (0)**. ↑=UP class, ↓=DOWN class.", "",
         "## Main Metrics Table", "",
         "| Model | Acc | Bal.Acc | MacroF1 | MCC | Kappa | AUC |",
         "|-------|-----|---------|---------|-----|-------|-----|"]
    for n in ORDER:
        m = M[n]
        L.append(f"| **{n}** | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {m['macro_f1']:.4f} | "
                 f"{m['mcc']:+.4f} | {m['cohen_kappa']:+.4f} | {m['roc_auc']:.4f} |")
    L += ["", "## Per-Class Metrics", "",
          "| Model | Prec↑ | Rec↑ | F1↑ | Prec↓ | Rec↓ | F1↓ | Specificity |",
          "|-------|-------|------|-----|-------|------|-----|-------------|"]
    for n in ORDER:
        m = M[n]
        L.append(f"| **{n}** | {m['precision_up']:.3f} | {m['recall_up']:.3f} | {m['f1_up']:.3f} | "
                 f"{m['precision_down']:.3f} | {m['recall_down']:.3f} | {m['f1_down']:.3f} | {m['specificity']:.3f} |")
    L += ["", "## Confusion Matrix (TN / FP / FN / TP)", "",
          "| Model | TN | FP | FN | TP |", "|-------|----|----|----|----|"]
    for n in ORDER:
        c = M[n]["confusion"]
        L.append(f"| **{n}** | {c['TN']} | {c['FP']} | {c['FN']} | {c['TP']} |")
    L += ["", "## Figures", "",
          "- `figures/metrics_confusion.png` — all confusion matrices",
          "- `figures/metrics_heatmap.png` — predictor × metric heatmap (everything in one frame)",
          "- `figures/metrics_bars.png` — summary metric bar chart",
          "- `figures/metrics_perclass.png` — per-class P/R/F1",
          "- `figures/metrics_roc.png` — ROC curves", "",
          "## Interpretation", "",
          "- **Majority** always predicts DOWN → Rec↑=0, F1↑=0; never catches the UP class (MCC=0).",
          "- **Persistence** is balanced: non-zero recall on both classes, highest MCC/Kappa.",
          "- Deep models have AUC ≈ 0.5 → raw logit scores are close to random in ranking power.",
          "- No model clearly beats naive persistence → weak-form EMH cannot be rejected."]
    with open(os.path.join(RESULTS, "full_metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ─── Ana akis ────────────────────────────────────────────────────────────────
def main():
    os.makedirs(FIGDIR, exist_ok=True)
    M = {}
    roc_data = {}

    deep = [("LSTM", "lstm", 0, 0, 10, 32, 10.0),
            ("ALSTM", "alstm", 1, 0, 5, 4, 1.0),
            ("Adv-ALSTM", "advalstm", 1, 1, 5, 4, 1.0)]
    for disp, name, att, adv, seq, unit, alp in deep:
        print(f"[*] Inference: {disp} (checkpoint: results/{name}/model)")
        tes_logit, tes_gt, _, _ = infer_deep(name, att, adv, seq, unit, alp)
        y_pred = logit_to_class(tes_logit)
        M[disp] = compute_all(tes_gt, y_pred, scores=tes_logit)
        fpr, tpr, _ = roc_curve(tes_gt, tes_logit)
        roc_data[disp] = (fpr, tpr)
        print(f"    acc={M[disp]['accuracy']:.4f} mcc={M[disp]['mcc']:+.4f} auc={M[disp]['roc_auc']:.4f}")

    print("[*] Naive baseline tahminleri...")
    y, p_persist, p_major = naive_predictions(seq=5)
    M["Persistence"] = compute_all(y, p_persist, scores=None)
    M["Majority"]    = compute_all(y, p_major, scores=None)
    print(f"    Persistence acc={M['Persistence']['accuracy']:.4f} mcc={M['Persistence']['mcc']:+.4f}")
    print(f"    Majority    acc={M['Majority']['accuracy']:.4f} mcc={M['Majority']['mcc']:+.4f}")

    print("[*] Figürler...")
    fig_confusion(M); fig_heatmap(M); fig_bars(M); fig_perclass(M); fig_roc(roc_data, M)

    with open(os.path.join(RESULTS, "full_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, indent=2, ensure_ascii=False)
    write_md(M)

    print("\n" + "=" * 64)
    print(f"{'Model':<13}{'Acc':<9}{'BalAcc':<9}{'MacroF1':<9}{'MCC':<10}{'AUC':<8}")
    print("-" * 64)
    for n in ORDER:
        m = M[n]
        print(f"{n:<13}{m['accuracy']:<9.4f}{m['balanced_accuracy']:<9.4f}{m['macro_f1']:<9.4f}"
              f"{m['mcc']:<+10.4f}{m['roc_auc']:<8.4f}")
    print("=" * 64)
    print("Kaydedildi: results/full_metrics.json + .md + 5 figür (results/figures/)")


if __name__ == "__main__":
    main()
