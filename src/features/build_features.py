import pandas as pd
import numpy as np
import pandas_ta as ta
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('data/processed', exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
PRIMARY_STOCKS = ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META',
                  'JPM', 'GS', 'BAC', 'AMZN', 'WMT']
MARKET_TICKERS = ['SPY', 'QQQ', '^VIX', 'GLD', 'TLT', 'XLK', 'XLF', 'XLE']

FORWARD_RETURNS_DAYS = [1, 5, 10]  # predict returns 1, 5, 10 days ahead

def load_ticker(ticker):
    fname = ticker.replace('^', '')
    return pd.read_parquet(f'data/raw/{ticker}.parquet')

def compute_features(ticker):
    print(f"  Processing {ticker}...")
    df = load_ticker(ticker)
    original_index = df.index
    df = df.reset_index(drop=True)  # pandas_ta needs integer index

    # ── Price-based features ──────────────────────────────────────────────────
    close  = df['close']
    high   = df['high']
    low    = df['low']
    volume = df['volume']
    open_  = df['open']

    features = pd.DataFrame(index=df.index)

    # Returns
    for d in [1, 2, 3, 5, 10, 21]:
        features[f'return_{d}d'] = close.pct_change(d)

    # Log returns (more statistically stable)
    features['log_return_1d'] = np.log(close / close.shift(1))
    features['log_return_5d'] = np.log(close / close.shift(5))

    # Price relative to moving averages
    for w in [5, 10, 20, 50, 200]:
        ma = close.rolling(w).mean()
        features[f'price_to_ma{w}'] = close / ma - 1

    # ── Technical indicators via pandas_ta ────────────────────────────────────
    # RSI — momentum (overbought > 70, oversold < 30)
    features['rsi_14'] = ta.rsi(close, length=14)
    features['rsi_7']  = ta.rsi(close, length=7)

    # MACD — trend following
    macd = ta.macd(close, fast=12, slow=26, signal=9)
    if macd is not None:
        features['macd']        = macd.iloc[:, 0]
        features['macd_signal'] = macd.iloc[:, 1]
        features['macd_hist']   = macd.iloc[:, 2]

    # Bollinger Bands — mean reversion
    bbands = ta.bbands(close, length=20, std=2)
    if bbands is not None:
        features['bb_upper'] = bbands.iloc[:, 0]
        features['bb_mid']   = bbands.iloc[:, 1]
        features['bb_lower'] = bbands.iloc[:, 2]
        features['bb_pct']   = (close - bbands.iloc[:, 2]) / (bbands.iloc[:, 0] - bbands.iloc[:, 2])
        features['bb_width'] = (bbands.iloc[:, 0] - bbands.iloc[:, 2]) / bbands.iloc[:, 1]

    # ATR — volatility (Average True Range)
    features['atr_14'] = ta.atr(high, low, close, length=14)
    features['atr_pct'] = features['atr_14'] / close  # normalize by price

    # Stochastic — momentum
    stoch = ta.stoch(high, low, close)
    if stoch is not None:
        features['stoch_k'] = stoch.iloc[:, 0]
        features['stoch_d'] = stoch.iloc[:, 1]

    # ── Volume features ───────────────────────────────────────────────────────
    features['volume_ma5']   = volume.rolling(5).mean()
    features['volume_ma20']  = volume.rolling(20).mean()
    features['volume_ratio'] = volume / volume.rolling(20).mean()  # volume spike
    features['volume_trend'] = volume.rolling(5).mean() / volume.rolling(20).mean()

    # On-Balance Volume — cumulative volume direction
    obv = ta.obv(close, volume)
    if obv is not None:
        features['obv']       = obv
        features['obv_ma20']  = obv.rolling(20).mean()
        features['obv_trend'] = obv / obv.rolling(20).mean() - 1

    # ── Volatility features ───────────────────────────────────────────────────
    features['volatility_5d']  = features['log_return_1d'].rolling(5).std() * np.sqrt(252)
    features['volatility_21d'] = features['log_return_1d'].rolling(21).std() * np.sqrt(252)
    features['volatility_63d'] = features['log_return_1d'].rolling(63).std() * np.sqrt(252)

    # Volatility ratio (short vs long — regime indicator)
    features['vol_ratio'] = features['volatility_5d'] / features['volatility_21d']

    # ── Microstructure features ───────────────────────────────────────────────
    # High-Low range (intraday volatility proxy)
    features['hl_range']     = (high - low) / close
    features['hl_range_ma5'] = features['hl_range'].rolling(5).mean()

    # Gap (overnight return)
    features['overnight_gap'] = (open_ - close.shift(1)) / close.shift(1)

    # Close position within day's range
    features['close_position'] = (close - low) / (high - low + 1e-8)

    # ── Calendar features ─────────────────────────────────────────────────────
    features['day_of_week']  = original_index.dayofweek
    features['month']        = original_index.month
    features['quarter']      = original_index.quarter
    features['is_monday']    = (original_index.dayofweek == 0).astype(int)
    features['is_friday']    = (original_index.dayofweek == 4).astype(int)
    features['month_end'] = 0

    # ── Target variables (forward returns) ───────────────────────────────────
    # CRITICAL: shift(-n) to get FUTURE returns — no lookahead bias
    for d in FORWARD_RETURNS_DAYS:
        features[f'target_return_{d}d']    = close.pct_change(d).shift(-d)
        features[f'target_direction_{d}d'] = (
            features[f'target_return_{d}d'] > 0).astype(float)

    features['ticker'] = ticker
    features['close']  = close
    features['volume'] = volume

    features.index = original_index
    return features

# ── Load market context features ──────────────────────────────────────────────
def get_market_features():
    """Cross-asset signals — market regime indicators"""
    print("  Loading market context features...")
    market = pd.DataFrame()

    spy = load_ticker('SPY')
    market['spy_return_1d']  = spy['close'].pct_change(1)
    market['spy_return_5d']  = spy['close'].pct_change(5)
    market['spy_ma50']       = spy['close'].rolling(50).mean()
    market['spy_above_ma50'] = (spy['close'] > market['spy_ma50']).astype(int)
    market['spy_vol_21d']    = np.log(spy['close']/spy['close'].shift(1)).rolling(21).std()*np.sqrt(252)

    vix = load_ticker('^VIX')
    market['vix']            = vix['close']
    market['vix_ma20']       = vix['close'].rolling(20).mean()
    market['vix_regime']     = (vix['close'] > 20).astype(int)  # high fear = 1
    market['vix_change_5d']  = vix['close'].pct_change(5)

    gld = load_ticker('GLD')
    market['gold_return_5d'] = gld['close'].pct_change(5)

    tlt = load_ticker('TLT')
    market['tlt_return_5d']  = tlt['close'].pct_change(5)
    market['risk_off']       = ((market['gold_return_5d'] > 0) &
                                (market['tlt_return_5d'] > 0)).astype(int)

    qqq = load_ticker('QQQ')
    market['qqq_spy_ratio']  = qqq['close'] / spy['close']  # growth vs value
    market['qqq_spy_trend']  = market['qqq_spy_ratio'].pct_change(10)

    return market

# ── Build features for all stocks ────────────────────────────────────────────
print("Building features...")
print("="*55)

market_features = get_market_features()
all_features    = []

for ticker in PRIMARY_STOCKS:
    try:
        feat = compute_features(ticker)
        # Merge market context
        feat = feat.join(market_features, how='left')
        all_features.append(feat)
    except Exception as e:
        print(f"  ❌ {ticker}: {e}")

combined = pd.concat(all_features)
combined = combined.sort_index()

# Drop rows with NaN targets (last N rows per ticker)
combined = combined.dropna(subset=['target_return_1d', 'target_direction_1d'])

# Save
combined.to_parquet('data/processed/features.parquet')

print(f"\n{'='*55}")
print(f"✅ Features saved to data/processed/features.parquet")
print(f"   Shape: {combined.shape}")
print(f"   Tickers: {combined['ticker'].nunique()}")
print(f"   Date range: {combined.index.min().date()} → {combined.index.max().date()}")
print(f"   Trading days per ticker: ~{len(combined)//combined['ticker'].nunique()}")
print(f"\n   Feature columns: {len(combined.columns)}")
print(f"   Target: 1d direction (up/down): {combined['target_direction_1d'].mean():.1%} up days")