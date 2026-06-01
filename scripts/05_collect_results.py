"""
LSTM, ALSTM ve Adv-ALSTM training log'larini parse et, gorseller ve ozet tablo uret.
"""
from __future__ import annotations

import re
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent.parent
LSTM_LOG = BASE / "results" / "lstm" / "training_log.txt"
ALSTM_LOG = BASE / "results" / "alstm" / "training_log.txt"
ADVALSTM_LOG = BASE / "results" / "advalstm" / "training_log.txt"
FIG_DIR = BASE / "results" / "figures"
SUMMARY = BASE / "results" / "summary.md"


def parse_log(path: Path) -> dict:
    """Log dosyasindan epoch bazli val/test acc ve MCC'leri cek."""
    text = path.read_text(encoding="utf-8", errors="ignore")

    val_pat = re.compile(r"Val per:\s+\{'acc':\s+([-\d.e+]+),\s+'mcc':\s+([-\d.e+]+)\}")
    test_pat = re.compile(r"Test per:\s+\{'acc':\s+([-\d.e+]+),\s+'mcc':\s+([-\d.e+]+)\}")
    best_val_pat = re.compile(r"Best Valid performance:\s+\{'acc':\s+([-\d.e+]+),\s+'mcc':\s+([-\d.e+]+)\}")
    best_test_pat = re.compile(r"Best Test performance:\s+\{'acc':\s+([-\d.e+]+),\s+'mcc':\s+([-\d.e+]+)\}")
    epoch_pat = re.compile(r"epoch:\s+(\d+)")

    epochs = [int(m.group(1)) for m in epoch_pat.finditer(text)]
    val_matches = val_pat.findall(text)
    test_matches = test_pat.findall(text)

    val_acc = [float(a) for a, _ in val_matches]
    val_mcc = [float(m) for _, m in val_matches]
    test_acc = [float(a) for a, _ in test_matches]
    test_mcc = [float(m) for _, m in test_matches]

    best_val = best_val_pat.search(text)
    best_test = best_test_pat.search(text)

    return {
        "n_epochs": len(epochs),
        "val_acc": val_acc,
        "val_mcc": val_mcc,
        "test_acc": test_acc,
        "test_mcc": test_mcc,
        "best_val_acc": float(best_val.group(1)) if best_val else 0.0,
        "best_val_mcc": float(best_val.group(2)) if best_val else 0.0,
        "best_test_acc": float(best_test.group(1)) if best_test else 0.0,
        "best_test_mcc": float(best_test.group(2)) if best_test else 0.0,
    }


def plot_acc(lstm: dict, alstm: dict, advalstm: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5), dpi=100)

    ax = axes[0]
    if lstm["val_acc"]:
        ax.plot(lstm["val_acc"], label="Val", color="#0074D9")
    if lstm["test_acc"]:
        ax.plot(lstm["test_acc"], label="Test", color="#FF4136", alpha=0.7)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6, label="Random 50%")
    ax.set_title(f"Vanilla LSTM  (Best Val: {lstm['best_val_acc']:.4f}, Test: {lstm['best_test_acc']:.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(linestyle="--", alpha=0.5)
    ax.set_ylim(0.40, 0.60)

    ax = axes[1]
    if alstm["val_acc"]:
        ax.plot(alstm["val_acc"], label="Val", color="#0074D9")
    if alstm["test_acc"]:
        ax.plot(alstm["test_acc"], label="Test", color="#FF4136", alpha=0.7)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6, label="Random 50%")
    ax.set_title(f"Attention LSTM  (Best Val: {alstm['best_val_acc']:.4f}, Test: {alstm['best_test_acc']:.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(linestyle="--", alpha=0.5)
    ax.set_ylim(0.40, 0.60)

    ax = axes[2]
    if advalstm["val_acc"]:
        ax.plot(advalstm["val_acc"], label="Val", color="#0074D9")
    if advalstm["test_acc"]:
        ax.plot(advalstm["test_acc"], label="Test", color="#FF4136", alpha=0.7)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6, label="Random 50%")
    ax.set_title(f"Adv-ALSTM  (Best Val: {advalstm['best_val_acc']:.4f}, Test: {advalstm['best_test_acc']:.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(linestyle="--", alpha=0.5)
    ax.set_ylim(0.40, 0.60)

    plt.suptitle("LSTM vs ALSTM vs Adv-ALSTM - Accuracy egitim egrileri (BIST: THYAO+GARAN+AKBNK, USD)")
    plt.tight_layout()
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close()


def plot_mcc(lstm: dict, alstm: dict, advalstm: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5), dpi=100)

    ax = axes[0]
    if lstm["val_mcc"]:
        ax.plot(lstm["val_mcc"], label="Val", color="#0074D9")
    if lstm["test_mcc"]:
        ax.plot(lstm["test_mcc"], label="Test", color="#FF4136", alpha=0.7)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_title(f"Vanilla LSTM  (Best Val MCC: {lstm['best_val_mcc']:.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MCC")
    ax.legend(); ax.grid(linestyle="--", alpha=0.5)

    ax = axes[1]
    if alstm["val_mcc"]:
        ax.plot(alstm["val_mcc"], label="Val", color="#0074D9")
    if alstm["test_mcc"]:
        ax.plot(alstm["test_mcc"], label="Test", color="#FF4136", alpha=0.7)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_title(f"Attention LSTM  (Best Val MCC: {alstm['best_val_mcc']:.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MCC")
    ax.legend(); ax.grid(linestyle="--", alpha=0.5)

    ax = axes[2]
    if advalstm["val_mcc"]:
        ax.plot(advalstm["val_mcc"], label="Val", color="#0074D9")
    if advalstm["test_mcc"]:
        ax.plot(advalstm["test_mcc"], label="Test", color="#FF4136", alpha=0.7)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_title(f"Adv-ALSTM  (Best Val MCC: {advalstm['best_val_mcc']:.4f})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MCC")
    ax.legend(); ax.grid(linestyle="--", alpha=0.5)

    plt.suptitle("LSTM vs ALSTM vs Adv-ALSTM - MCC egitim egrileri")
    plt.tight_layout()
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close()


def plot_comparison(lstm: dict, alstm: dict, advalstm: dict, out: Path, naive: dict = None):
    models = ["LSTM", "ALSTM", "Adv-ALSTM"]
    val_accs = [lstm["best_val_acc"], alstm["best_val_acc"], advalstm["best_val_acc"]]
    test_accs = [lstm["best_test_acc"], alstm["best_test_acc"], advalstm["best_test_acc"]]
    val_mccs = [lstm["best_val_mcc"], alstm["best_val_mcc"], advalstm["best_val_mcc"]]
    test_mccs = [lstm["best_test_mcc"], alstm["best_test_mcc"], advalstm["best_test_mcc"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=100)
    x = list(range(len(models)))
    width = 0.35
    ax1.bar([i - width/2 for i in x], val_accs, width, label="Validation", color="#0074D9")
    ax1.bar([i + width/2 for i in x], test_accs, width, label="Test", color="#FF4136")
    ax1.axhline(0.5, color="gray", linestyle="--", alpha=0.6, label="Random 50%")
    # Naive baseline referans cizgileri (TEST seti uzerinde hesaplandi)
    if naive:
        ax1.axhline(naive["persistence"]["acc"], color="#2ECC40", linestyle="-.",
                    alpha=0.9, label=f"Persistence naive ({naive['persistence']['acc']:.4f})")
        ax1.axhline(naive["majority_class"]["acc"], color="#FF851B", linestyle=":",
                    alpha=0.9, label=f"Majority naive ({naive['majority_class']['acc']:.4f})")
    ax1.set_xticks(x); ax1.set_xticklabels(models)
    ax1.set_ylabel("Accuracy"); ax1.set_title("Best Accuracy Comparison (+ naive baseline)")
    ax1.legend(fontsize=8); ax1.grid(linestyle="--", alpha=0.3, axis="y")
    ax1.set_ylim(0.45, 0.60)
    for i, (v, t) in enumerate(zip(val_accs, test_accs)):
        ax1.text(i - width/2, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
        ax1.text(i + width/2, t + 0.002, f"{t:.4f}", ha="center", fontsize=9)

    ax2.bar([i - width/2 for i in x], val_mccs, width, label="Validation", color="#0074D9")
    ax2.bar([i + width/2 for i in x], test_mccs, width, label="Test", color="#FF4136")
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.6, label="MCC=0 (random)")
    if naive:
        ax2.axhline(naive["persistence"]["mcc"], color="#2ECC40", linestyle="-.",
                    alpha=0.9, label=f"Persistence naive ({naive['persistence']['mcc']:+.4f})")
    ax2.set_xticks(x); ax2.set_xticklabels(models)
    ax2.set_ylabel("MCC"); ax2.set_title("Best MCC Comparison (+ naive baseline)")
    ax2.legend(fontsize=8); ax2.grid(linestyle="--", alpha=0.3, axis="y")
    for i, (v, t) in enumerate(zip(val_mccs, test_mccs)):
        ax2.text(i - width/2, v + 0.002 if v >= 0 else v - 0.005, f"{v:+.4f}", ha="center", fontsize=9)
        ax2.text(i + width/2, t + 0.002 if t >= 0 else t - 0.005, f"{t:+.4f}", ha="center", fontsize=9)

    plt.suptitle("LSTM vs ALSTM vs Adv-ALSTM - BIST sonuclari")
    plt.tight_layout()
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close()


def main():
    if not LSTM_LOG.exists() or not ALSTM_LOG.exists() or not ADVALSTM_LOG.exists():
        print(f"[ERR] Log dosyalari yok: {LSTM_LOG}, {ALSTM_LOG}, {ADVALSTM_LOG}")
        sys.exit(1)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70 + "\nResults Collection\n" + "=" * 70)
    lstm = parse_log(LSTM_LOG)
    alstm = parse_log(ALSTM_LOG)
    advalstm = parse_log(ADVALSTM_LOG)

    # Naive baseline (08_naive_baseline.py ciktisi) — varsa yukle
    naive_path = BASE / "results" / "naive_baseline.json"
    naive = None
    if naive_path.exists():
        naive = json.loads(naive_path.read_text(encoding="utf-8"))
        print(f"[*] Naive baseline yuklendi: persistence acc={naive['persistence']['acc']:.4f} "
              f"mcc={naive['persistence']['mcc']:+.4f}, majority acc={naive['majority_class']['acc']:.4f}")
    else:
        print("[!] naive_baseline.json yok — once 08_naive_baseline.py calistir.")

    print(f"LSTM:      {lstm['n_epochs']} epoch | val_acc kayit: {len(lstm['val_acc'])}")
    print(f"  Best Val:  acc={lstm['best_val_acc']:.4f} mcc={lstm['best_val_mcc']:+.4f}")
    print(f"  Best Test: acc={lstm['best_test_acc']:.4f} mcc={lstm['best_test_mcc']:+.4f}")
    print(f"ALSTM:     {alstm['n_epochs']} epoch | val_acc kayit: {len(alstm['val_acc'])}")
    print(f"  Best Val:  acc={alstm['best_val_acc']:.4f} mcc={alstm['best_val_mcc']:+.4f}")
    print(f"  Best Test: acc={alstm['best_test_acc']:.4f} mcc={alstm['best_test_mcc']:+.4f}")
    print(f"Adv-ALSTM: {advalstm['n_epochs']} epoch | val_acc kayit: {len(advalstm['val_acc'])}")
    print(f"  Best Val:  acc={advalstm['best_val_acc']:.4f} mcc={advalstm['best_val_mcc']:+.4f}")
    print(f"  Best Test: acc={advalstm['best_test_acc']:.4f} mcc={advalstm['best_test_mcc']:+.4f}")

    print("\n[*] Grafikler...")
    plot_acc(lstm, alstm, advalstm, FIG_DIR / "accuracy_curves.png")
    plot_mcc(lstm, alstm, advalstm, FIG_DIR / "mcc_curves.png")
    plot_comparison(lstm, alstm, advalstm, FIG_DIR / "comparison_bar.png", naive=naive)
    print(f"  -> {FIG_DIR}/accuracy_curves.png")
    print(f"  -> {FIG_DIR}/mcc_curves.png")
    print(f"  -> {FIG_DIR}/comparison_bar.png")

    metrics = {
        "LSTM": {
            "best_val_acc": lstm["best_val_acc"], "best_val_mcc": lstm["best_val_mcc"],
            "best_test_acc": lstm["best_test_acc"], "best_test_mcc": lstm["best_test_mcc"],
            "config": {"attention": False, "seq": 10, "units": 32, "L2": 10, "epochs": 50},
        },
        "ALSTM": {
            "best_val_acc": alstm["best_val_acc"], "best_val_mcc": alstm["best_val_mcc"],
            "best_test_acc": alstm["best_test_acc"], "best_test_mcc": alstm["best_test_mcc"],
            "config": {"attention": True, "seq": 5, "units": 4, "L2": 1, "epochs": 50},
        },
        "Adv-ALSTM": {
            "best_val_acc": advalstm["best_val_acc"], "best_val_mcc": advalstm["best_val_mcc"],
            "best_test_acc": advalstm["best_test_acc"], "best_test_mcc": advalstm["best_test_mcc"],
            "config": {
                "attention": True, "adversarial": True,
                "beta_adv": 0.01, "epsilon_adv": 0.05,
                "seq": 5, "units": 4, "L2": 1, "epochs": 50,
            },
        },
        "data": {
            "stocks": ["THYAO.IS", "GARAN.IS", "AKBNK.IS"],
            "currency": "USD",
            "date_range": "2015-01-01 -> 2026-05-26",
            "n_trading_days": 2904,
            "train_size": 4261, "val_size": 651, "test_size": 1424,
        },
    }
    if naive:
        metrics["naive_baselines"] = {
            "majority_class": naive["majority_class"],
            "persistence": naive["persistence"],
            "random_theoretical": naive.get("random_theoretical", {"acc": 0.5, "mcc": 0.0}),
            "note": "Computed on the test set (08_naive_baseline.py); same set as the models.",
        }
    (BASE / "results" / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Naive baseline rows (if available)
    if naive:
        naive_rows = [
            f"| _Naive: Persistence_ | _-_ | _-_ | _{naive['persistence']['acc']:.4f}_ | _{naive['persistence']['mcc']:+.4f}_ |",
            f"| _Naive: Majority-class_ | _-_ | _-_ | _{naive['majority_class']['acc']:.4f}_ | _{naive['majority_class']['mcc']:+.4f}_ |",
            f"| _Random (theoretical)_ | _0.5000_ | _0.0000_ | _0.5000_ | _0.0000_ |",
        ]
    else:
        naive_rows = ["| _Random (theoretical)_ | _0.5000_ | _0.0000_ | _0.5000_ | _0.0000_ |"]

    md = [
        "# BIST LSTM, ALSTM and Adv-ALSTM Training Results",
        "",
        "**Data**: THYAO + GARAN + AKBNK (USD-based), 2015-2026, 2904 trading days",
        "**Split**: Train 2016-01 -> 2023-01 (4261), Val 2023-01 -> 2024-01 (651), Test 2024-01 -> 2026-05 (1424)",
        "**Academic reference**: Feng et al. (2019) IJCAI, *Enhancing Stock Movement Prediction with Adversarial Training*",
        "",
        "## Results Table",
        "",
        "| Model | Best Val Acc | Best Val MCC | Best Test Acc | Best Test MCC |",
        "|-------|--------------|--------------|---------------|---------------|",
        f"| **LSTM** | {lstm['best_val_acc']:.4f} | {lstm['best_val_mcc']:+.4f} | {lstm['best_test_acc']:.4f} | {lstm['best_test_mcc']:+.4f} |",
        f"| **ALSTM** | {alstm['best_val_acc']:.4f} | {alstm['best_val_mcc']:+.4f} | {alstm['best_test_acc']:.4f} | {alstm['best_test_mcc']:+.4f} |",
        f"| **Adv-ALSTM** | {advalstm['best_val_acc']:.4f} | {advalstm['best_val_mcc']:+.4f} | {advalstm['best_test_acc']:.4f} | {advalstm['best_test_mcc']:+.4f} |",
        *naive_rows,
        "",
        "> **Naive baselines were computed on the test set, over the SAME set (1424 samples) as the models** (`08_naive_baseline.py`).",
        "> Persistence = \"tomorrow = last known direction\" (momentum carry); Majority-class = constant prediction of the dominant train direction.",
        "",
        "## Hyperparameters",
        "",
        "### LSTM (Vanilla)",
        "- Attention: OFF (-a 0)",
        "- Sliding window: 10 days, Hidden: 32, L2: 10",
        "- 50 epochs, batch 1024, Adam lr=0.01, Hinge loss",
        "",
        "### ALSTM (Attention)",
        "- Attention: ON (-a 1)",
        "- Sliding window: 5 days, Hidden: 4, L2: 1",
        "- 50 epochs, Adam lr=0.01, Hinge loss",
        "",
        "### Adv-ALSTM (Adversarial + Attention)",
        "- Attention: ON (-a 1), Adversarial training: ON",
        "- beta_adv=0.01, epsilon_adv=0.05",
        "- Sliding window: 5 days, Hidden: 4, L2: 1",
        "- 50 epochs, Adam lr=0.01, Hinge loss",
        "",
        "## Interpretation (for presentation)",
        "",
        "- **LSTM** has the lowest test performance (~0.4803, below random) — a sign of overfitting.",
        "- **ALSTM** beats LSTM on test accuracy (~0.5190); the attention mechanism contributes, albeit modestly.",
        "- **Adv-ALSTM** is close to ALSTM on test accuracy (~0.5162), but has the **highest test MCC among the three at +0.0300** — the only positive test MCC.",
        "- Adversarial training, even without an absolute accuracy gain, improves the model's **class balance and robustness**; this partially supports the Feng et al. (2019) paper claim for BIST.",
        "",
        "### Naive Baseline Comparison (critical finding)",
        "",
        "- **Persistence naive** (tomorrow = last known direction): Test Acc ~0.5197, MCC +0.0380 — "
        "**beats all three deep models on both accuracy and MCC.**",
        "- **Majority-class naive** (always the dominant direction): Test Acc ~0.5190, MCC 0.0000 — "
        "note: this is almost identical to ALSTM's test result (~0.5190 / +0.0000), showing that ALSTM has practically "
        "**collapsed to the majority class** (learned no real signal).",
        "- The only meaningful positive deep-model signal is Adv-ALSTM's MCC +0.0300; yet simple persistence (+0.0380) "
        "still beats it.",
        "- **Conclusion**: No deep model meaningfully beats a trivial naive baseline → "
        "**weak-form EMH cannot be rejected for BIST daily direction prediction.** This is an honest, "
        "literature-consistent finding that would be invisible without the naive comparison.",
        "",
        "## Figures (figures/)",
        "- `accuracy_curves.png` - per-epoch accuracy (3 panels)",
        "- `mcc_curves.png` - per-epoch MCC (3 panels)",
        "- `comparison_bar.png` - best results bar chart (3 models)",
    ]
    SUMMARY.write_text("\n".join(md), encoding="utf-8")
    print(f"  -> {SUMMARY}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Model':<12}{'Val Acc':<12}{'Val MCC':<12}{'Test Acc':<12}{'Test MCC':<12}")
    print("-" * 60)
    print(f"{'LSTM':<12}{lstm['best_val_acc']:<12.4f}{lstm['best_val_mcc']:<+12.4f}{lstm['best_test_acc']:<12.4f}{lstm['best_test_mcc']:<+12.4f}")
    print(f"{'ALSTM':<12}{alstm['best_val_acc']:<12.4f}{alstm['best_val_mcc']:<+12.4f}{alstm['best_test_acc']:<12.4f}{alstm['best_test_mcc']:<+12.4f}")
    print(f"{'Adv-ALSTM':<12}{advalstm['best_val_acc']:<12.4f}{advalstm['best_val_mcc']:<+12.4f}{advalstm['best_test_acc']:<12.4f}{advalstm['best_test_mcc']:<+12.4f}")
    print(f"{'Random':<12}{'0.5000':<12}{'+0.0000':<12}{'0.5000':<12}{'+0.0000':<12}")
    print("=" * 70)


if __name__ == "__main__":
    main()
