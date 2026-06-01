#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_train_advalstm.py - Adv-ALSTM (Adversarial Attention LSTM) Egitim Scripti

BIST hisseleri (THYAO, GARAN, AKBNK) icin Adv-ALSTM (-a 1 -v 1) egit.
Adversarial training: gradient yonunde perturbation ile robust egitim.
Sifirdan egitim (reload yok), joint adversarial training varyanti.

Kullanim: python 07_train_advalstm.py
"""

import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime


def train_advalstm():
    """Adv-ALSTM egitim komutunu calistir."""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    adv_alstm_repo = project_root / "repos" / "Adv-ALSTM"
    results_dir = project_root / "results" / "advalstm"
    log_file = results_dir / "training_log.txt"

    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Adv-ALSTM (Adversarial Attention LSTM) Training Baslat")
    print("=" * 70)
    print(f"Repo: {adv_alstm_repo}")
    print(f"Log: {log_file}")
    print(f"Baslama: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Egitim komutu — ALSTM tabani + adversarial training
    cmd = [
        "python", "pred_lstm.py",
        "-p", "../../data/advalstm_format/ourpped",
        "-a", "1",                     # ALSTM (attention enabled)
        "-v", "1",                     # ADVERSARIAL training acik
        "-la", "0.01",                 # beta_adv (adversarial loss katsayisi)
        "-le", "0.05",                 # epsilon_adv (perturbation olcegi)
        "-l", "5",                     # Sequence length
        "-u", "4",                     # Hidden units
        "-l2", "1",                    # L2 regularization
        "-f", "1",                     # fix_init
        "-e", "50",                    # Epoch sayisi
        "-qs", "../../results/advalstm/model"  # Model kayit yolu
    ]

    try:
        with open(log_file, "w", encoding="utf-8") as f:
            process = subprocess.Popen(
                cmd,
                cwd=str(adv_alstm_repo),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"}
            )
            for line in process.stdout:
                f.write(line)
                print(line, end="")
            returncode = process.wait()
    except Exception as e:
        print(f"[ERROR] Egitim sirasinda hata: {e}", file=sys.stderr)
        return False

    if returncode != 0:
        print(f"\n[ERROR] Proces hata koduyla sonlandi: {returncode}", file=sys.stderr)
        return False

    print("\n" + "=" * 70)
    print(f"Adv-ALSTM Egitim Bitti: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print(f"Log dosyasi kaydedildi: {log_file}")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = train_advalstm()
    sys.exit(0 if success else 1)
