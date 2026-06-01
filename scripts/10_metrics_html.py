#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_metrics_html.py - Detayli Metrik Raporunu kendine-yeten HTML'e dok

results/full_metrics.json + results/figures/metrics_*.png dosyalarini okur,
figurleri base64 ile GOMER (portable, internet/dosya bagimsiz) ve tablolarla
birlikte docs/Metrics.html uretir.

Kullanim: python 10_metrics_html.py
"""

import os
import json
import base64

HERE    = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(PROJECT, "results")
FIGDIR  = os.path.join(RESULTS, "figures")
OUT     = os.path.join(PROJECT, "docs", "Metrics.html")

ORDER = ["LSTM", "ALSTM", "Adv-ALSTM", "Persistence", "Majority"]
FIGS = [
    ("metrics_heatmap.png",   "All Metrics — Heatmap", "Predictor × 13 metrics in one frame. Color is column-relative (green = best in column)."),
    ("metrics_confusion.png", "Confusion Matrix — All Models", "Actual/predicted distribution per model. ALSTM and Majority are identical (always DOWN)."),
    ("metrics_bars.png",      "Summary Metric Comparison", "Accuracy, Balanced Accuracy, Macro F1, MCC, Cohen κ."),
    ("metrics_perclass.png",  "Per-Class Precision / Recall / F1", "↑=UP class, ↓=DOWN class."),
    ("metrics_roc.png",       "ROC Curves", "Deep models (logit score) + naive baseline point positions."),
]


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def row(M, n, keys, fmt):
    cells = "".join(f"<td>{fmt(M[n][k], k)}</td>" for k in keys)
    cls = ' class="hl"' if n in ("Persistence", "Adv-ALSTM") else ""
    return f"<tr{cls}><th>{n}</th>{cells}</tr>"


def main():
    with open(os.path.join(RESULTS, "full_metrics.json"), encoding="utf-8") as f:
        M = json.load(f)

    def f3(v, k=None): return "—" if v is None else f"{v:.3f}"
    def f4(v, k=None): return "—" if v is None else f"{v:.4f}"
    def fsigned(v, k=None): return "—" if v is None else f"{v:+.4f}"
    def fint(v, k=None): return str(v)

    # Ana metrik tablosu
    main_keys = ["accuracy", "balanced_accuracy", "macro_f1", "mcc", "cohen_kappa", "roc_auc"]
    main_hdr = ["Acc", "Bal.Acc", "Macro F1", "MCC", "Kappa", "ROC-AUC"]
    def mainfmt(v, k):
        if v is None: return "—"
        return f"{v:+.4f}" if k in ("mcc", "cohen_kappa") else f"{v:.4f}"
    main_rows = "".join(row(M, n, main_keys, mainfmt) for n in ORDER)

    # Sinif-bazli
    pc_keys = ["precision_up", "recall_up", "f1_up", "precision_down", "recall_down", "f1_down", "specificity"]
    pc_hdr = ["Prec↑", "Rec↑", "F1↑", "Prec↓", "Rec↓", "F1↓", "Specificity"]
    pc_rows = "".join(row(M, n, pc_keys, f3) for n in ORDER)

    # Confusion
    cm_rows = ""
    for n in ORDER:
        c = M[n]["confusion"]
        cls = ' class="hl"' if n in ("Persistence", "Adv-ALSTM") else ""
        cm_rows += f"<tr{cls}><th>{n}</th><td>{c['TN']}</td><td>{c['FP']}</td><td>{c['FN']}</td><td>{c['TP']}</td></tr>"

    def th(hdr): return "".join(f"<th>{h}</th>" for h in hdr)

    figs_html = ""
    for fname, title, cap in FIGS:
        p = os.path.join(FIGDIR, fname)
        if not os.path.exists(p):
            continue
        figs_html += f"""
        <figure>
          <h3>{title}</h3>
          <img src="data:image/png;base64,{b64(p)}" alt="{title}">
          <figcaption>{cap}</figcaption>
        </figure>"""

    n = M["LSTM"]["n"]; nup = M["LSTM"]["n_up"]; ndn = M["LSTM"]["n_down"]

    html = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Detaylı Metrik Raporu — Tüm Modeller</title>
<style>
  body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    color:#1f2933; line-height:1.55; max-width:1100px; margin:0 auto; padding:24px; background:#f7f9fc;}}
  h1{{font-size:24px; color:#0b3d91; margin-bottom:4px}}
  h2{{font-size:19px; color:#0074D9; border-bottom:2px solid #e1e8f0; padding-bottom:6px; margin-top:38px}}
  h3{{font-size:15px; margin:0 0 10px}}
  .meta{{color:#52606d; font-size:14px; background:#eef3fb; padding:12px 16px; border-radius:10px; border-left:4px solid #0074D9}}
  table{{border-collapse:collapse; width:100%; margin:14px 0; font-size:13.5px; background:#fff;
    box-shadow:0 1px 6px rgba(13,40,80,.06); border-radius:8px; overflow:hidden}}
  th,td{{border:1px solid #e4ebf3; padding:8px 10px; text-align:center}}
  thead th, tbody th{{background:#f0f4fa; font-weight:700}}
  tbody th{{text-align:left}}
  tr.hl td, tr.hl th{{background:#eafaf0}}
  figure{{margin:24px 0; background:#fff; padding:16px; border-radius:12px; box-shadow:0 2px 10px rgba(13,40,80,.06)}}
  figure img{{width:100%; height:auto; border-radius:6px}}
  figcaption{{color:#52606d; font-size:13px; margin-top:8px}}
  .key{{background:#fff8e6; border-left:4px solid #FF851B; padding:12px 16px; border-radius:8px; margin:18px 0; font-size:14px}}
  .key b{{color:#8a5a00}}
  footer{{color:#90a0b0; font-size:12px; text-align:center; margin-top:40px}}
</style></head><body>

<h1>Detailed Metrics Report — All Models</h1>
<p class="meta"><b>Test set:</b> 2024-01-02 → 2026-05, <b>{n}</b> samples (UP={nup}, DOWN={ndn}) ·
THYAO + GARAN + AKBNK, non-neutral days. Deep-model predictions were produced by re-inference from
saved checkpoints (exactly consistent with the training logs). Naive baselines on the same test set.</p>

<div class="key">
<b>Critical diagnosis:</b> the ALSTM and Majority rows are <b>identical</b> (every sample predicted DOWN → Rec↑=0, F1↑=0).
ALSTM collapsed to the majority class and learned no real signal — visible only through detailed metrics.
<b>Adv-ALSTM</b> is the only deep model that predicts both classes (AUC>0.5). <b>Persistence (naive)</b> still
has the highest Macro F1 / MCC / Kappa.
</div>

<h2>1 · Main Metrics</h2>
<table><thead><tr><th>Model</th>{th(main_hdr)}</tr></thead><tbody>{main_rows}</tbody></table>

<h2>2 · Per-Class Metrics (↑=UP, ↓=DOWN)</h2>
<table><thead><tr><th>Model</th>{th(pc_hdr)}</tr></thead><tbody>{pc_rows}</tbody></table>

<h2>3 · Confusion Matrix (TN / FP / FN / TP)</h2>
<table><thead><tr><th>Model</th><th>TN</th><th>FP</th><th>FN</th><th>TP</th></tr></thead><tbody>{cm_rows}</tbody></table>

<h2>4 · Figures</h2>
{figs_html}

<footer>Adv-ALSTM-BIST · docs/Metrics.html · scripts/09_full_metrics.py + 10_metrics_html.py · figures embedded as base64 (portable)</footer>
</body></html>"""

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[OK] {OUT}  ({os.path.getsize(OUT)//1024} KB)")


if __name__ == "__main__":
    main()
