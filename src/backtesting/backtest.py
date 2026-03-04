import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import os
warnings.filterwarnings('ignore')

os.makedirs('reports', exist_ok=True)
os.makedirs('notebooks', exist_ok=True)

# ── Load data & model ─────────────────────────────────────────────────────────
print("Loading data and model...")
import xgboost as xgb

df = pd.read_parquet('data/processed/features.parquet')
df = df.sort_index()

EXCLUDE_COLS = [
    'ticker', 'close', 'volume',
    'target_return_1d', 'target_direction_1d',
    'target_return_5d', 'target_direction_5d',
    'target_return_10d', 'target_direction_10d',
    'bb_upper', 'bb_mid', 'bb_lower',
]
FEATURES = [c for c in df.columns if c not in EXCLUDE_COLS]

# Cross-sectional normalization (same as training)
df_norm = df.copy()
for feat in FEATURES:
    grouped = df_norm.groupby(df_norm.index)[feat]
    df_norm[feat] = grouped.transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))

model = xgb.XGBClassifier()
model.load_model('models/xgb_xs_signal.json')

# ── Generate signals on test period ───────────────────────────────────────────
cutoff = df_norm.index.max() - pd.DateOffset(years=2)
test   = df_norm[df_norm.index > cutoff].copy()

X_test = test[FEATURES].fillna(0)
test['signal_prob'] = model.predict_proba(X_test)[:, 1]
test['return_1d']  = test['target_return_1d']
test['return_5d']  = test['target_return_5d']
test['ticker_raw'] = test['ticker']

# ── Strategy definitions ───────────────────────────────────────────────────────
TRANSACTION_COST = 0.001   # 10bps per trade (realistic for liquid stocks)
TOP_N            = 3       # long top 3 stocks, short bottom 3

print(f"Backtesting period: {test.index.min().date()} → {test.index.max().date()}")
print(f"Transaction cost:   {TRANSACTION_COST*100:.1f}bps per trade")
print(f"Universe:           {test['ticker_raw'].nunique()} stocks")
print(f"Strategy:           Long top-{TOP_N} / Short bottom-{TOP_N} daily rebalance")

# ── Daily rebalancing backtest ────────────────────────────────────────────────
print("\nRunning backtest...")
daily_results = []
prev_longs  = set()
prev_shorts = set()

for date, day_data in test.groupby(test.index):
    if len(day_data) < 6:
        continue

    # Rank stocks by signal
    ranked = day_data.sort_values('signal_prob', ascending=False)
    longs  = set(ranked.head(TOP_N)['ticker_raw'])
    shorts = set(ranked.tail(TOP_N)['ticker_raw'])

    # Turnover (how many positions changed)
    long_turnover  = len(longs - prev_longs) / TOP_N
    short_turnover = len(shorts - prev_shorts) / TOP_N
    total_turnover = (long_turnover + short_turnover) / 2

    # Returns
    long_ret  = day_data[day_data['ticker_raw'].isin(longs)]['return_1d'].mean()
    short_ret = day_data[day_data['ticker_raw'].isin(shorts)]['return_1d'].mean()
    mkt_ret   = day_data['return_1d'].mean()

    # Strategy return = long - short (market neutral)
    gross_ret = long_ret - short_ret
    costs     = total_turnover * TRANSACTION_COST * 2  # both sides
    net_ret   = gross_ret - costs

    # Long-only strategy (simpler, for comparison)
    long_only_ret  = long_ret - costs * 0.5
    buy_hold_ret   = mkt_ret

    daily_results.append({
        'date':          date,
        'long_ret':      long_ret,
        'short_ret':     short_ret,
        'gross_ret':     gross_ret,
        'net_ret':       net_ret,
        'long_only_ret': long_only_ret,
        'buy_hold_ret':  buy_hold_ret,
        'turnover':      total_turnover,
        'longs':         ','.join(sorted(longs)),
        'shorts':        ','.join(sorted(shorts)),
    })

    prev_longs  = longs
    prev_shorts = shorts

results = pd.DataFrame(daily_results).set_index('date')

# ── Performance metrics ───────────────────────────────────────────────────────
def compute_metrics(returns, label):
    cum_ret     = (1 + returns).cumprod()
    total_ret   = cum_ret.iloc[-1] - 1
    ann_ret     = (1 + total_ret) ** (252 / len(returns)) - 1
    ann_vol     = returns.std() * np.sqrt(252)
    sharpe      = ann_ret / ann_vol if ann_vol > 0 else 0
    rolling_max = cum_ret.cummax()
    drawdown    = (cum_ret - rolling_max) / rolling_max
    max_dd      = drawdown.min()
    win_rate    = (returns > 0).mean()
    calmar      = ann_ret / abs(max_dd) if max_dd != 0 else 0

    print(f"\n  {label}:")
    print(f"    Total Return:      {total_ret:>10.1%}")
    print(f"    Annualized Return: {ann_ret:>10.1%}")
    print(f"    Annualized Vol:    {ann_vol:>10.1%}")
    print(f"    Sharpe Ratio:      {sharpe:>10.2f}")
    print(f"    Max Drawdown:      {max_dd:>10.1%}")
    print(f"    Calmar Ratio:      {calmar:>10.2f}")
    print(f"    Win Rate:          {win_rate:>10.1%}")

    return {
        'total_ret': total_ret, 'ann_ret': ann_ret,
        'ann_vol': ann_vol, 'sharpe': sharpe,
        'max_dd': max_dd, 'win_rate': win_rate, 'calmar': calmar
    }

print("\n" + "="*55)
print("BACKTEST RESULTS")
print("="*55)

m_ls  = compute_metrics(results['net_ret'],       "Long-Short (Market Neutral)")
m_lo  = compute_metrics(results['long_only_ret'],  "Long Only (Top 3 Stocks)")
m_bh  = compute_metrics(results['buy_hold_ret'],   "Buy & Hold (Equal Weight Universe)")

print(f"\n  Avg daily turnover: {results['turnover'].mean():.1%}")
print(f"  Avg transaction costs: {results['turnover'].mean()*TRANSACTION_COST*200:.2f}bps/day")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("COMPARISON TABLE")
print("="*55)
print(f"\n  {'Metric':<25} {'L/S':>10} {'Long Only':>10} {'Buy&Hold':>10}")
print(f"  {'-'*58}")
metrics = ['total_ret','ann_ret','sharpe','max_dd','win_rate']
labels  = ['Total Return','Ann. Return','Sharpe','Max Drawdown','Win Rate']
for m, l in zip(metrics, labels):
    ls  = f"{m_ls[m]:.1%}"  if m != 'sharpe' else f"{m_ls[m]:.2f}"
    lo  = f"{m_lo[m]:.1%}"  if m != 'sharpe' else f"{m_lo[m]:.2f}"
    bh  = f"{m_bh[m]:.1%}"  if m != 'sharpe' else f"{m_bh[m]:.2f}"
    print(f"  {l:<25} {ls:>10} {lo:>10} {bh:>10}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(3, 2, figure=fig)
fig.suptitle('Algo Trading Signal — Backtest Results', fontsize=16, fontweight='bold')

# 1. Cumulative returns
ax1 = fig.add_subplot(gs[0, :])
(1 + results['net_ret']).cumprod().plot(ax=ax1, label='L/S Market Neutral',
                                         color='#2ecc71', linewidth=2)
(1 + results['long_only_ret']).cumprod().plot(ax=ax1, label='Long Only (Top 3)',
                                               color='#3498db', linewidth=2)
(1 + results['buy_hold_ret']).cumprod().plot(ax=ax1, label='Buy & Hold',
                                              color='#e74c3c', linewidth=2, linestyle='--')
ax1.set_title('Cumulative Returns', fontweight='bold')
ax1.set_ylabel('Portfolio Value ($1 invested)')
ax1.legend()
ax1.grid(alpha=0.3)
ax1.axhline(1, color='black', linestyle='-', linewidth=0.5)

# 2. Drawdown
ax2 = fig.add_subplot(gs[1, 0])
for col, label, color in [
    ('net_ret', 'L/S', '#2ecc71'),
    ('buy_hold_ret', 'Buy&Hold', '#e74c3c')
]:
    cum = (1 + results[col]).cumprod()
    dd  = (cum - cum.cummax()) / cum.cummax()
    dd.plot(ax=ax2, label=label, color=color)
ax2.set_title('Drawdown', fontweight='bold')
ax2.set_ylabel('Drawdown %')
ax2.legend()
ax2.grid(alpha=0.3)
ax2.fill_between(results.index,
                 ((1+results['net_ret']).cumprod() -
                  (1+results['net_ret']).cumprod().cummax()) /
                 (1+results['net_ret']).cumprod().cummax(),
                 0, alpha=0.2, color='#2ecc71')

# 3. Rolling Sharpe
ax3 = fig.add_subplot(gs[1, 1])
roll_sharpe = results['net_ret'].rolling(60).mean() / results['net_ret'].rolling(60).std() * np.sqrt(252)
roll_sharpe.plot(ax=ax3, color='#9b59b6', linewidth=2)
ax3.axhline(0, color='black', linewidth=0.5)
ax3.axhline(1, color='green', linewidth=1, linestyle='--', label='Sharpe=1')
ax3.set_title('Rolling 60-Day Sharpe Ratio', fontweight='bold')
ax3.set_ylabel('Sharpe Ratio')
ax3.legend()
ax3.grid(alpha=0.3)

# 4. Monthly returns heatmap
ax4 = fig.add_subplot(gs[2, 0])
monthly = results['net_ret'].resample('ME').apply(lambda x: (1+x).prod()-1)
monthly_df = pd.DataFrame({
    'year': monthly.index.year,
    'month': monthly.index.month,
    'return': monthly.values
})
pivot = monthly_df.pivot(index='year', columns='month', values='return')
pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                 'Jul','Aug','Sep','Oct','Nov','Dec'][:len(pivot.columns)]
im = ax4.imshow(pivot.values, cmap='RdYlGn', aspect='auto',
                vmin=-0.05, vmax=0.05)
ax4.set_xticks(range(len(pivot.columns)))
ax4.set_xticklabels(pivot.columns, fontsize=8)
ax4.set_yticks(range(len(pivot.index)))
ax4.set_yticklabels(pivot.index)
ax4.set_title('Monthly Returns Heatmap (L/S)', fontweight='bold')
plt.colorbar(im, ax=ax4, format='%.1%')

# 5. Turnover
ax5 = fig.add_subplot(gs[2, 1])
results['turnover'].rolling(20).mean().plot(ax=ax5, color='#f39c12', linewidth=2)
ax5.set_title('Rolling 20-Day Avg Turnover', fontweight='bold')
ax5.set_ylabel('Turnover Rate')
ax5.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('notebooks/backtest_results.png', dpi=150, bbox_inches='tight')
print("\n✅ Saved: notebooks/backtest_results.png")

# Save results
results.to_parquet('reports/backtest_results.parquet')
print("✅ Saved: reports/backtest_results.parquet")