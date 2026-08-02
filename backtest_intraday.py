# backtest_intraday.py
import pandas as pd
import numpy as np

# PARAMETERS (tune these)
CSV = "data/xauusd_m5_chunks.csv"
RESAMPLE = "15min"            # explicit '15min'
RSI_PERIOD = 14
RSI_LOW = 30
RSI_HIGH = 70
ATR_PERIOD = 14
RISK_PER_TRADE = 0.01        # fraction of equity (used in sizing in this simplified backtest)
START_EQ = 100000.0
MAX_TRADES_PER_DAY = 3
TRADE_WINDOWS = [            # interpreted as UTC times (if you want local times, convert before use)
    ("08:00", "10:30"),
    ("13:00", "15:00"),
    ("18:30", "21:00"),
]

# UTILS
def rsi(series, period=14):
    delta = series.diff().dropna()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(alpha=1/period, adjust=False).mean()
    ma_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-12)
    return 100 - (100 / (1 + rs))

def atr(df, period=14):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def in_time_windows(ts, windows):
    # ts is a pandas.Timestamp (naive or tz-aware). We compare time-of-day only.
    t = ts.time()
    for a,b in windows:
        start = pd.to_datetime(a).time()
        end = pd.to_datetime(b).time()
        if start <= t <= end:
            return True
    return False

# LOAD & prepare
df = pd.read_csv(CSV, parse_dates=['time'], index_col='time').sort_index()
# resample to 15-minute bars (explicit '15min' avoids pandas freq parsing issues)
bars = df.resample(RESAMPLE).agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
bars['rsi'] = rsi(bars['close'], RSI_PERIOD)
bars['atr'] = atr(bars, ATR_PERIOD)

# Backtest variables
equity = START_EQ
position = None
trades = []
daily_trade_count = {}

for idx, row in bars.iterrows():
    # skip if RSI not available or ATR NA
    if pd.isna(row['rsi']) or pd.isna(row['atr']):
        continue

    # reset per-day counter if needed
    day = idx.date()
    cnt = daily_trade_count.get(day, 0)

    # Entry rules (on bar close)
    if position is None and row['rsi'] < RSI_LOW and cnt < MAX_TRADES_PER_DAY and in_time_windows(idx, TRADE_WINDOWS):
        # Long entry
        sl = row['close'] - 1.5 * row['atr']
        tp = row['close'] + 3.0 * row['atr']
        # simplified position sizing (units not lots) for backtest
        risk_amount = equity * RISK_PER_TRADE
        risk_per_unit = row['close'] - sl
        # Skip entries where risk_per_unit is non-positive or calculated size is zero
        if risk_per_unit <= 0:
            continue
        size = risk_amount / risk_per_unit
        if size <= 0:
            continue
        position = dict(side='long', entry_price=row['close'], sl=sl, tp=tp, size=size, entry_time=idx)
        daily_trade_count[day] = cnt + 1
        continue

    if position is None and row['rsi'] > RSI_HIGH and cnt < MAX_TRADES_PER_DAY and in_time_windows(idx, TRADE_WINDOWS):
        # Short entry
        sl = row['close'] + 1.5 * row['atr']
        tp = row['close'] - 3.0 * row['atr']
        risk_amount = equity * RISK_PER_TRADE
        risk_per_unit = sl - row['close']
        if risk_per_unit <= 0:
            continue
        size = risk_amount / risk_per_unit
        if size <= 0:
            continue
        position = dict(side='short', entry_price=row['close'], sl=sl, tp=tp, size=size, entry_time=idx)
        daily_trade_count[day] = cnt + 1
        continue

    # Manage open position on each new bar: check SL/TP hit
    if position is not None:
        if position['side'] == 'long':
            if row['low'] <= position['sl']:
                pnl = (position['sl'] - position['entry_price']) * position['size']
                equity += pnl
                trades.append({**position, 'exit_time': idx, 'exit_price': position['sl'], 'pnl': pnl})
                position = None
            elif row['high'] >= position['tp']:
                pnl = (position['tp'] - position['entry_price']) * position['size']
                equity += pnl
                trades.append({**position, 'exit_time': idx, 'exit_price': position['tp'], 'pnl': pnl})
                position = None
        else:  # short
            if row['high'] >= position['sl']:
                pnl = (position['entry_price'] - position['sl']) * position['size']
                equity += pnl
                trades.append({**position, 'exit_time': idx, 'exit_price': position['sl'], 'pnl': pnl})
                position = None
            elif row['low'] <= position['tp']:
                pnl = (position['entry_price'] - position['tp']) * position['size']
                equity += pnl
                trades.append({**position, 'exit_time': idx, 'exit_price': position['tp'], 'pnl': pnl})
                position = None

# Summary stats
df_trades = pd.DataFrame(trades)
if df_trades.empty:
    print("Finished backtest")
    print("Trades: 0")
    print("Win rate: None")
    print("Final equity:", equity)
else:
    wins = df_trades[df_trades['pnl'] > 0]
    print("Finished backtest")
    print("Trades:", len(df_trades))
    print("Win rate:", len(wins) / len(df_trades) if len(df_trades) else None)
    print("Final equity:", equity)
    print(df_trades.head())