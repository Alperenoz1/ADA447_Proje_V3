"""
02_convert_format.py
BIST ham verisini Adv-ALSTM (ourpped) formatına dönüştürür.

Giriş  : data/bist_raw/<TICKER>.csv  (date, open, high, low, close, volume)
Çıkış  : data/advalstm_format/ourpped/<TICKER>.csv  (13 kolon, header yok)
         data/advalstm_format/trading_dates.csv      (YYYY-MM-DD, header yok)

Kolon düzeni (Adv-ALSTM / Feng et al. / StockNet konvansiyonu):
  0  zz_open        – intraday hareket: (close - open) / open → train-only z-score
  1  zz_high        – intraday hareket: (high  - open) / open → train-only z-score
  2  zz_low         – intraday hareket: (low   - open) / open → train-only z-score
  3  zz_close       – günlük return: close.pct_change()        → train-only z-score
  4  zz_adj_close   – zz_close ile aynı (adj_close yok)        → train-only z-score
  5  zz_ret_5       – momentum: close / SMA(5)  - 1            → train-only z-score
  6  zz_ret_10      – momentum: close / SMA(10) - 1
  7  zz_ret_15      – momentum: close / SMA(15) - 1
  8  zz_ret_20      – momentum: close / SMA(20) - 1
  9  zz_ret_25      – momentum: close / SMA(25) - 1
  10 zz_ret_30      – momentum: close / SMA(30) - 1
  11 label          – +1.0 / 0.0 / -1.0  (normalize edilmez)
  12 rsi_14         – ham RSI             (normalize edilmez)

Z-score: SADECE train bölümü (index < train_cutoff) üzerinden fit edilir,
         tüm seriye uygulanır → data leakage yok.

NaN satırları (ilk ~30 gün) sentinel ile doldurulur: -123321.000000
"""

import os
import sys
import pandas as pd
import numpy as np

# ─── Sabitler ────────────────────────────────────────────────────────────────

TICKERS   = ["THYAO", "GARAN", "AKBNK"]
RAW_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "bist_raw")
OUT_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "advalstm_format")
OUR_DIR   = os.path.join(OUT_DIR, "ourpped")

SENTINEL  = -123321.0

# Label eşikleri (paper konvansiyonu)
UP_THRESH   =  0.0055   # +%0.55 ve üzeri → +1
DOWN_THRESH = -0.005    # -%0.50 ve altı   → -1

MOMENTUM_WINDOWS = [5, 10, 15, 20, 25, 30]

# ─── Yardımcı Fonksiyonlar ───────────────────────────────────────────────────

def train_only_zscore(series: pd.Series, train_mask: pd.Series) -> pd.Series:
    """
    Train-only z-score: mean/std SADECE train_mask=True olan satırlardan hesaplanır,
    sonuç TÜM seriye (train + val + test) uygulanır → data leakage yoktur.

    Parametreler
    ------------
    series     : normalize edilecek ham feature serisi
    train_mask : boolean Series/Index — date < train_cutoff olan satırlar True

    Dönüş
    -----
    (series - train_mean) / train_std  — NaN değerler NaN olarak korunur.
    """
    train_vals = series[train_mask]
    mu  = train_vals.mean()
    sig = train_vals.std(ddof=0)
    if sig == 0 or np.isnan(sig):
        return series * 0.0
    return (series - mu) / sig


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder RSI hesaplar.
    İlk `period` satır NaN olur (yeterli veri yok).
    """
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)

    # Wilder smoothing (EMA alpha = 1/period)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_label(daily_ret: pd.Series) -> pd.Series:
    """
    Paper konvansiyonu:
      +1.0  eğer daily_return >= +0.0055
      -1.0  eğer daily_return <= -0.005
       0.0  diğer (nötr)
    """
    label = pd.Series(0.0, index=daily_ret.index)
    label[daily_ret >= UP_THRESH]   =  1.0
    label[daily_ret <= DOWN_THRESH] = -1.0
    return label


def load_raw(ticker: str) -> pd.DataFrame:
    """
    data/bist_raw/<TICKER>.csv oku.
    Beklenen kolonlar: date, open, high, low, close, volume
    """
    path = os.path.join(RAW_DIR, f"{ticker}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Ham veri bulunamadı: {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)
    # Küçük harf garantisi
    df.columns = [c.lower() for c in df.columns]
    print(f"  [{ticker}] {len(df)} satır okundu ({df.index[0].date()} – {df.index[-1].date()})")
    return df


def build_features(
    df: pd.DataFrame,
    common_dates: pd.DatetimeIndex,
    train_cutoff: str = "2023-01-02",
) -> pd.DataFrame:
    """
    Tek hisse için tüm feature kolonlarını hesapla.
    Ortak tarih kümesine reindex yap, eksik satırlar sentinel olur.

    Feature formülleri (Feng et al. / StockNet konvansiyonu):
      - Intraday hareketler (o günün açılışına göre):
          c_open  = (close - open) / open
          c_high  = (high  - open) / open
          c_low   = (low   - open) / open
      - Günlük return (önceki kapanışa göre):
          c_close = close.pct_change()
          c_adj   = c_close  (adj_close yoksa close ile aynı)
      - Momentum (k-günlük SMA kıyası):
          mom_k   = close / close.rolling(k).mean() - 1   k ∈ {5,10,15,20,25,30}

    Z-score: train_cutoff öncesi satırlardan fit → tüm seriye uygulanır (leakage yok).
    Label ve RSI normalize edilmez.

    Parametreler
    ------------
    df           : ham OHLCV verisi (date indeksli)
    common_dates : tüm hisselerde ortak işlem günleri
    train_cutoff : bu tarihten ÖNCESİ train olarak kabul edilir (varsayılan "2023-01-02")
    """

    # ── Intraday hareketler (o günün open'ına göre) ────────────────────────
    # Feng et al. / StockNet konvansiyonu: günlük open referans nokta
    c_open  = (df["close"] - df["open"]) / df["open"]   # kapanış - açılış / açılış
    c_high  = (df["high"]  - df["open"]) / df["open"]   # gün içi yüksek hareketi
    c_low   = (df["low"]   - df["open"]) / df["open"]   # gün içi düşük hareketi

    # ── Günlük return (önceki güne göre — label hesabıyla tutarlı) ─────────
    c_close = df["close"].pct_change()
    # adj_close yoksa close ile aynı
    c_adj   = c_close.copy()

    # ── Momentum: close / SMA(k) - 1 ──────────────────────────────────────
    # pct_change(periods=k) değil; k-günlük hareketli ortalamaya göre konum
    momentum = {}
    for w in MOMENTUM_WINDOWS:
        sma_w       = df["close"].rolling(window=w).mean()
        momentum[w] = df["close"] / sma_w - 1

    # ── Train maskesi: index < train_cutoff ────────────────────────────────
    # Z-score istatistikleri YALNIZCA bu maskeli satırlardan hesaplanır
    cutoff_ts  = pd.Timestamp(train_cutoff)
    train_mask = df.index < cutoff_ts   # boolean Index

    # ── Train-only z-score (11 feature; label ve RSI hariç) ───────────────
    zz_open  = train_only_zscore(c_open,  train_mask)
    zz_high  = train_only_zscore(c_high,  train_mask)
    zz_low   = train_only_zscore(c_low,   train_mask)
    zz_close = train_only_zscore(c_close, train_mask)
    zz_adj   = train_only_zscore(c_adj,   train_mask)
    zz_mom   = {w: train_only_zscore(momentum[w], train_mask) for w in MOMENTUM_WINDOWS}

    # ── Label & RSI (normalize edilmez) ───────────────────────────────────
    label  = compute_label(c_close)
    rsi_14 = compute_rsi(df["close"], period=14)

    # ── DataFrame birleştir ───────────────────────────────────────────────
    out = pd.DataFrame({
        "zz_open":    zz_open,
        "zz_high":    zz_high,
        "zz_low":     zz_low,
        "zz_close":   zz_close,
        "zz_adj":     zz_adj,
        "zz_ret_5":   zz_mom[5],
        "zz_ret_10":  zz_mom[10],
        "zz_ret_15":  zz_mom[15],
        "zz_ret_20":  zz_mom[20],
        "zz_ret_25":  zz_mom[25],
        "zz_ret_30":  zz_mom[30],
        "label":      label,
        "rsi_14":     rsi_14,
    }, index=df.index)

    # ── Ortak tarihlere reindex → eksik günler NaN ─────────────────────────
    out = out.reindex(common_dates)

    # ── NaN → sentinel ────────────────────────────────────────────────────
    out.fillna(SENTINEL, inplace=True)

    return out


# ─── Ana Akış ────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Adv-ALSTM format dönüştürücü başlatılıyor...")
    print(f"  Giriş dizini : {os.path.abspath(RAW_DIR)}")
    print(f"  Çıkış dizini : {os.path.abspath(OUT_DIR)}")
    print("=" * 60)

    # ── 1. Tüm hisseleri oku ──────────────────────────────────────────────
    dfs = {}
    print("\n[1/4] Ham veriler okunuyor...")
    for ticker in TICKERS:
        try:
            dfs[ticker] = load_raw(ticker)
        except FileNotFoundError as e:
            print(f"  HATA: {e}", file=sys.stderr)
            sys.exit(1)

    # ── 2. Ortak tarih kümesi ─────────────────────────────────────────────
    print("\n[2/4] Ortak tarih kümesi hesaplanıyor...")
    date_sets = [set(df.index) for df in dfs.values()]
    common_set = date_sets[0]
    for s in date_sets[1:]:
        common_set = common_set.intersection(s)
    common_dates = pd.DatetimeIndex(sorted(common_set))
    print(f"  Ortak gün sayısı : {len(common_dates)}")
    print(f"  Aralık           : {common_dates[0].date()} – {common_dates[-1].date()}")

    if len(common_dates) == 0:
        print("HATA: Ortak tarih bulunamadı!", file=sys.stderr)
        sys.exit(1)

    # ── 3. Her hisse için feature CSV yaz ─────────────────────────────────
    print("\n[3/4] Per-stock CSV dosyaları yazılıyor...")
    os.makedirs(OUR_DIR, exist_ok=True)

    for ticker, df in dfs.items():
        print(f"  İşleniyor: {ticker}")
        feat = build_features(df, common_dates, train_cutoff="2023-01-02")

        # Sütun sayısı kontrolü
        assert feat.shape[1] == 13, f"Beklenmedik kolon sayısı: {feat.shape[1]}"

        out_path = os.path.join(OUR_DIR, f"{ticker}.csv")
        feat.to_csv(out_path, header=False, index=False, float_format="%.6f")
        print(f"    → {out_path}  ({feat.shape[0]} satır × {feat.shape[1]} kolon)")

        # Label dağılımı özeti (sentinel olmayan satırlar)
        mask_valid = feat["label"] != SENTINEL
        if mask_valid.any():
            dist = feat.loc[mask_valid, "label"].value_counts().sort_index()
            print(f"    Label dağılımı: {dict(dist)}")

    # ── 4. trading_dates.csv yaz ──────────────────────────────────────────
    print("\n[4/4] trading_dates.csv yazılıyor...")
    td_path = os.path.join(OUT_DIR, "trading_dates.csv")
    td_df   = pd.DataFrame(common_dates.strftime("%Y-%m-%d"))
    td_df.to_csv(td_path, header=False, index=False)
    print(f"  → {td_path}  ({len(common_dates)} tarih)")

    print("\nDönüştürme tamamlandı.")
    print("=" * 60)


if __name__ == "__main__":
    main()
