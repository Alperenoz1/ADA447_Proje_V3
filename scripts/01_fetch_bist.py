"""
BIST hisse verisi indirme + USD donusumu scripti.

yfinance ile:
  - THYAO.IS (Turk Hava Yollari)
  - GARAN.IS (Garanti Bankasi)
  - AKBNK.IS (Akbank)
  - TRY=X (USD/TRY gunluk kuru)

Tum OHLCV degerleri (open, high, low, close) TL'den USD'ye donusturulur.
Cikti: data/bist_raw/ altina {THYAO, GARAN, AKBNK}.csv dosyalari.

USD donusumu enflasyon etkisini azaltip model gercek deger hareketine odaklanmasini saglar.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


# ----------------------------------------------------------------------
# Konfigurasyon
# ----------------------------------------------------------------------
TICKERS = ["THYAO.IS", "GARAN.IS", "AKBNK.IS"]
FX_TICKER = "TRY=X"
START = "2015-01-01"
END = None  # None -> bugun
DATA_DIR = Path(__file__).parent.parent / "data" / "bist_raw"


# ----------------------------------------------------------------------
# Yardimci fonksiyonlar
# ----------------------------------------------------------------------
def fetch_yf(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """yfinance ile gunluk veri indir."""
    print(f"[fetch] {ticker} indiriliyor (start={start}, end={end or 'today'})...")
    df = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
    )
    if df.empty:
        raise RuntimeError(f"{ticker} icin yfinance bos DataFrame dondu.")
    # Multi-index column varsa duzlestir
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    print(f"[fetch] {ticker}: {len(df)} satir, "
          f"{df.index.min().date()} -> {df.index.max().date()}")
    return df


def convert_ohlcv_to_usd(stock_df: pd.DataFrame, fx_df: pd.DataFrame) -> pd.DataFrame:
    """
    OHLCV degerlerini TL'den USD'ye donustur.
    fx_df: TRY=X (USD/TRY) kuru. close = bir USD'nin kac TL'ye karsilik geldigi.
    Yani: X_usd = X_tl / fx_close
    """
    fx = fx_df[["Close"]].rename(columns={"Close": "fx_close"})

    # Stock ve FX'i tarihe gore birles; FX hafta sonu / tatil gunleri farkli
    # eksiklikleri olabilir -> forward-fill (onceki gunun kuru kullanilir)
    merged = stock_df.join(fx, how="left")
    merged["fx_close"] = merged["fx_close"].ffill().bfill()

    # OHLCV donusumu
    for col in ["Open", "High", "Low", "Close"]:
        usd_col = col.lower() + "_usd"
        merged[usd_col] = merged[col] / merged["fx_close"]

    # Volume degismez (hisse adedi)
    merged["volume"] = merged["Volume"]

    # NaN kontrolu
    usd_cols = ["open_usd", "high_usd", "low_usd", "close_usd"]
    na_mask = merged[usd_cols].isna().any(axis=1)
    na_count = na_mask.sum()
    if na_count > 0:
        print(f"[warn] {na_count} satirda USD degerleri NaN -- atiliyor")
        merged = merged[~na_mask]

    return merged


def save_processed_data(merged_df: pd.DataFrame, ticker: str, output_dir: Path) -> None:
    """
    USD donusturulmus OHLCV verisini CSV olarak kaydet.
    Cikti format: date, open, high, low, close, volume (USD bazinda)
    """
    out_df = merged_df[["open_usd", "high_usd", "low_usd", "close_usd", "volume"]].reset_index()
    out_df.columns = ["date", "open", "high", "low", "close", "volume"]
    out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")

    ticker_clean = ticker.split(".")[0]  # THYAO.IS -> THYAO
    out_path = output_dir / f"{ticker_clean}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"[save] {out_path} ({len(out_df)} satir)")

    return out_df


def print_summary(ticker: str, merged_df: pd.DataFrame) -> None:
    """Her hisse icin ozet istatistikler yazdir."""
    print(f"\n--- {ticker} OZET ---")
    print(f"Toplam satir: {len(merged_df)}")
    print(f"Tarih araligi: {merged_df.index.min().date()} -> "
          f"{merged_df.index.max().date()}")
    print(f"Close (USD) -- min/max/son: "
          f"{merged_df['close_usd'].min():.4f} / "
          f"{merged_df['close_usd'].max():.4f} / "
          f"{merged_df['close_usd'].iloc[-1]:.4f}")


# ----------------------------------------------------------------------
# Ana akis
# ----------------------------------------------------------------------
def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1) USD/TRY kurunu indir (bir kez)
    print("[*] USD/TRY kuru indiriliyor...")
    fx = fetch_yf(FX_TICKER, START, END)

    # 2) Her hisse icin: indir, donustur, kaydet
    for ticker in TICKERS:
        print(f"\n[*] {ticker} isleniyor...")
        stock = fetch_yf(ticker, START, END)
        merged = convert_ohlcv_to_usd(stock, fx)
        processed_df = save_processed_data(merged, ticker, DATA_DIR)
        print_summary(ticker, merged)

    print("\n[done] Tum hisseler basariyla indirildi ve islendi.")


if __name__ == "__main__":
    main()
