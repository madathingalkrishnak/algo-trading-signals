import yfinance as yf
import pandas as pd
import os
from datetime import datetime

os.makedirs('data/raw', exist_ok=True)

# ── Universe ──────────────────────────────────────────────────────────────────
# Mix of large caps + sector ETFs — gives us cross-asset signals
STOCKS = [
    # Tech
    'AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META',
    # Finance
    'JPM', 'GS', 'BAC',
    # Consumer
    'AMZN', 'WMT',
    # ETFs (market regime indicators)
    'SPY',   # S&P 500
    'QQQ',   # Nasdaq
    '^VIX',   # Volatility index (fear gauge)
    'GLD',   # Gold (risk-off asset)
    'TLT',   # 20yr Treasury (risk-off asset)
    # Sector ETFs
    'XLK',   # Technology
    'XLF',   # Financials
    'XLE',   # Energy
]

START = '2018-01-01'
END   = datetime.today().strftime('%Y-%m-%d')

print(f"Downloading {len(STOCKS)} tickers from {START} to {END}...")
print("="*55)

all_data = {}
failed   = []

for ticker in STOCKS:
    try:
        df = yf.download(ticker, start=START, end=END,
                         auto_adjust=True, progress=False)
        if len(df) < 100:
            print(f"  ⚠️  {ticker}: insufficient data ({len(df)} rows)")
            failed.append(ticker)
            continue

        # yfinance 1.x returns MultiIndex columns — flatten them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() for c in df.columns]
        else:
            df.columns = [c.lower() for c in df.columns]
        df.index.name = 'date'
        df.to_parquet(f'data/raw/{ticker}.parquet')
        print(f"  ✅ {ticker}: {len(df)} days ({df.index[0].date()} → {df.index[-1].date()})")
        all_data[ticker] = df

    except Exception as e:
        print(f"  ❌ {ticker}: {e}")
        failed.append(ticker)

# ── Save combined close prices ────────────────────────────────────────────────
closes = pd.DataFrame({t: df['close'] for t, df in all_data.items()})
closes.to_parquet('data/raw/all_closes.parquet')

volumes = pd.DataFrame({t: df['volume'] for t, df in all_data.items()})
volumes.to_parquet('data/raw/all_volumes.parquet')

print(f"\n{'='*55}")
print(f"✅ Downloaded: {len(all_data)} tickers")
print(f"❌ Failed:     {failed if failed else 'None'}")
print(f"📅 Date range: {closes.index[0].date()} → {closes.index[-1].date()}")
print(f"📊 Trading days: {len(closes)}")
print(f"\nSaved to data/raw/")
print(f"  - Individual parquet files per ticker")
print(f"  - all_closes.parquet (combined price matrix)")
print(f"  - all_volumes.parquet (combined volume matrix)")