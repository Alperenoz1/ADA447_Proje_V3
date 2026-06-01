#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_train_alstm.py - ALSTM (Attention LSTM) Eğitim Scripti

BIST hisseleri (THYAO, GARAN, AKBNK) için ALSTM (-a 1) eğit.
Adv-ALSTM/pred_lstm.py'yi çağır, stdout'u log dosyasına kaydet.

Kullanım: python 04_train_alstm.py
"""

import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime

def train_alstm():
    """ALSTM eğitim komutunu çalıştır."""

    # Çalışma dizinleri
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    adv_alstm_repo = project_root / "repos" / "Adv-ALSTM"
    results_dir = project_root / "results" / "alstm"
    log_file = results_dir / "training_log.txt"

    # results/alstm dizinini oluştur
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ALSTM (Attention LSTM) Training Başlat")
    print("=" * 70)
    print(f"Repo: {adv_alstm_repo}")
    print(f"Log: {log_file}")
    print(f"Başlama: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Eğitim komutu
    cmd = [
        "python", "pred_lstm.py",
        "-p", "../../data/advalstm_format/ourpped",
        "-a", "1",                    # ALSTM (attention enabled)
        "-l", "5",                    # Sequence length
        "-u", "4",                    # Hidden units
        "-l2", "1",                   # L2 regularization
        "-f", "1",                    # Frequency (varsayılan)
        "-e", "50",                   # Epoch sayısı
        "-qs", "../../results/alstm/model"  # Model kayıt yolu
    ]

    # Subprocess çalıştır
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

            # Stdout'u hem dosyaya hem console'a yaz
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
    print(f"ALSTM Egitim Bitti: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print(f"Log dosyasi kaydedildi: {log_file}")
    print("=" * 70)

    return True

if __name__ == "__main__":
    success = train_alstm()
    sys.exit(0 if success else 1)
