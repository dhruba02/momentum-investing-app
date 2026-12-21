"""
regime_check_daily.py   (Stage 4 -- Regime, step A4)
====================================================
Path 1 deploy gate: invest only when M1 > 0 AND M2 > 50%.

  M1 : average open P&L (%) now of the Strategy C Top 10 portfolios formed
       5..15 trading days ago (entered at the next-day close).
       "Are recent picks working right now?"
  M2 : % of non-ETF stocks closing above their own 50-day SMA.
       "Is the rally broad or narrow?"

Formulas and parameters identical to backtests/regime_diagnostic.py.

READS  (Azure):  enriched/strategy_c   -> Top 10 per day (rank_c <= 10)
                 enriched/corp_action_adjusted_price_data/prices
                 raw/nse_etf_list      (+ momentum_pipeline.MANUAL_ETF_EXCLUSIONS)
WRITES (Azure):  enriched/regime_daily (PIPELINE mode only; merge on date)
                 columns: date, m1_inflight_pct, m2_breadth_pct, m1_portfolios,
                          signal, top10, source, run_ts_utc

Does not recompute Strategy C and does not import any backtest module.
Strategy A and B are never imported, referenced, or touched.

MODES
  Daily   (default)   : latest trading day only. Stops with an error if
                        momentum_pipeline has not stored that day's Strategy C.
  History (--history) : ONE-TIME. Every trading day from HISTORY_START, then
                        compares M1 / M2 / signal / Top 10 with the latest
                        backtests/results/regime_diagnostic_*.xlsx.
                        Writes (PIPELINE) only if every date matches.
RUN_MODE (env var): DEV (default) = compute + print only; PIPELINE = also write.

Run from momentum_v2/:
  python regime_check_daily.py              (daily)
  python regime_check_daily.py --history    (one-time history + check)
"""

import argparse
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import momentum_pipeline as mp                      # noqa: E402  (Azure helpers + constants only)

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)-8s  %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parameters (identical to regime_diagnostic.py)
# ---------------------------------------------------------------------------
TOP_K             = 10
INFLIGHT_MIN_AGE  = 5       # trading days
INFLIGHT_MAX_AGE  = 15
SMA_DAYS          = 50
M1_MIN_PORTFOLIOS = 5       # M1 needs at least 5 of the 11 portfolios
M1_THRESHOLD      = 0.0     # deploy only if M1 >  0
M2_THRESHOLD      = 50.0    # deploy only if M2 > 50
HISTORY_START     = date(2024, 10, 28)
COMPARE_TOL       = 1e-6

REGIME_TABLE_PATH = 'enriched/regime_daily'


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    dt = DeltaTable(mp.adls_uri(mp.ADJUSTED_PRICES_PATH), storage_options=mp.storage_opts())
    df = dt.to_pandas(columns=['date', 'symbol', 'adj_close'])
    df['date']      = pd.to_datetime(df['date'])
    df['adj_close'] = pd.to_numeric(df['adj_close'], errors='coerce')
    df['symbol']    = df['symbol'].astype(str).str.strip().str.upper()
    return df[df['adj_close'].notna()]


def load_etf_symbols() -> set:
    dt = DeltaTable(mp.adls_uri(mp.ETF_LIST_PATH), storage_options=mp.storage_opts())
    s  = dt.to_pandas(columns=['symbol'])['symbol'].astype(str).str.strip().str.upper()
    return set(s) | mp.MANUAL_ETF_EXCLUSIONS


def load_top10_by_date() -> dict:
    dt = DeltaTable(mp.adls_uri(mp.SIGNALS_C_PATH), storage_options=mp.storage_opts())
    df = dt.to_pandas(columns=['signal_date', 'symbol', 'rank_c'])
    df['signal_date'] = pd.to_datetime(df['signal_date'])
    df = df[df['rank_c'] <= TOP_K].sort_values(['signal_date', 'rank_c'])
    return {d: g['symbol'].astype(str).str.upper().tolist() for d, g in df.groupby('signal_date')}


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------
def compute(prices: pd.DataFrame, etf_symbols: set, top10: dict, dates: list, source: str) -> pd.DataFrame:
    pivot = prices.pivot_table(index='date', columns='symbol', values='adj_close').sort_index()
    pivot = pivot[[c for c in pivot.columns if c not in etf_symbols]]
    tdays = pivot.index
    pos   = {t: k for k, t in enumerate(tdays)}

    # M2 breadth (vectorised, all days)
    sma     = pivot.rolling(SMA_DAYS, min_periods=SMA_DAYS).mean()
    valid   = pivot.notna() & sma.notna()
    above   = (pivot > sma) & valid
    breadth = above.sum(axis=1) / valid.sum(axis=1).replace(0, np.nan) * 100

    run_ts = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    rows = []
    for t in dates:
        k = pos[t]
        close_t = pivot.iloc[k]
        port_rets = []
        for age in range(INFLIGHT_MIN_AGE, INFLIGHT_MAX_AGE + 1):
            if k - age < 0:
                continue
            syms = top10.get(tdays[k - age], [])
            if not syms:
                continue
            entry = pivot.iloc[k - age + 1].reindex(syms)          # next-day close entry
            r = (close_t.reindex(syms) / entry - 1).replace([np.inf, -np.inf], np.nan).dropna()
            if len(r):
                port_rets.append(r.mean() * 100)
        m1 = float(np.mean(port_rets)) if len(port_rets) >= M1_MIN_PORTFOLIOS else np.nan
        m2 = float(breadth.loc[t])

        if np.isnan(m1) or np.isnan(m2):
            signal = 'NA'
        else:
            signal = 'YES' if (m1 > M1_THRESHOLD and m2 > M2_THRESHOLD) else 'NO'

        rows.append({
            'date'           : t.date(),
            'm1_inflight_pct': m1,
            'm2_breadth_pct' : m2,
            'm1_portfolios'  : len(port_rets),
            'signal'         : signal,
            'top10'          : ', '.join(top10.get(t, [])),
            'source'         : source,
            'run_ts_utc'     : run_ts,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def upsert(df: pd.DataFrame) -> None:
    """Merge on date: re-running for the same day overwrites, never duplicates."""
    uri, opts = mp.adls_uri(REGIME_TABLE_PATH), mp.storage_opts()
    try:
        dt = DeltaTable(uri, storage_options=opts)
        (dt.merge(source=df, predicate='target.date = source.date',
                  source_alias='source', target_alias='target')
           .when_matched_update_all()
           .when_not_matched_insert_all()
           .execute())
        log.info(f'Delta merge OK -> {REGIME_TABLE_PATH} ({len(df)} rows)')
    except TableNotFoundError:
        write_deltalake(uri, df, mode='error', storage_options=opts)
        log.info(f'Delta write OK (table created) -> {REGIME_TABLE_PATH} ({len(df)} rows)')


def print_today(row: dict) -> None:
    m1_ok = '✅' if row['m1_inflight_pct'] > M1_THRESHOLD else '❌'
    m2_ok = '✅' if row['m2_breadth_pct'] > M2_THRESHOLD else '❌'
    print()
    print('=' * 64)
    print(f'  REGIME CHECK for {row["date"]}')
    print(f'  M1 in-flight P&L : {row["m1_inflight_pct"]:+.2f}%  (need > {M1_THRESHOLD:.0f})   {m1_ok}'
          f'   [{row["m1_portfolios"]} portfolios]')
    print(f'  M2 breadth       : {row["m2_breadth_pct"]:.2f}%   (need > {M2_THRESHOLD:.0f})  {m2_ok}')
    print(f'  SIGNAL           : {row["signal"]}')
    print(f'  Strategy C Top 10: {row["top10"]}')
    print('=' * 64)
    print()


def compare_with_diagnostic(df: pd.DataFrame) -> bool:
    files = sorted((ROOT / 'backtests' / 'results').glob('regime_diagnostic_*.xlsx'))
    if not files:
        print('No regime_diagnostic_*.xlsx found -- cannot compare.')
        return False
    d = pd.read_excel(files[-1], sheet_name='Daily_Metrics')
    d['date'] = pd.to_datetime(d['date']).dt.date
    m = df.merge(d[['date', 'M1_inflight_pct', 'M2_breadth_pct', 'top10_today']], on='date', how='outer', indicator=True)

    only = m[m['_merge'] != 'both']
    both = m[m['_merge'] == 'both']
    m1_bad = ~np.isclose(both['m1_inflight_pct'], both['M1_inflight_pct'], rtol=0, atol=COMPARE_TOL, equal_nan=True)
    m2_bad = ~np.isclose(both['m2_breadth_pct'], both['M2_breadth_pct'], rtol=0, atol=COMPARE_TOL, equal_nan=True)
    t_bad  = both['top10'] != both['top10_today'].fillna('').astype(str)

    print(f'\nComparison with {files[-1].name}:')
    print(f'  dates compared      : {len(both)}   (only in one side: {len(only)})')
    print(f'  M1 mismatches       : {int(m1_bad.sum())}')
    print(f'  M2 mismatches       : {int(m2_bad.sum())}')
    print(f'  Top 10 mismatches   : {int(t_bad.sum())}')
    bad = both[m1_bad | m2_bad | t_bad]
    if len(bad):
        print('  first mismatching dates:')
        print(bad.head(5)[['date', 'm1_inflight_pct', 'M1_inflight_pct', 'm2_breadth_pct', 'M2_breadth_pct']].to_string(index=False))
    ok = len(only) == 0 and len(bad) == 0
    print(f'  VERDICT: {"ALL MATCH" if ok else "MISMATCH -- nothing will be written"}')
    return ok


# ---------------------------------------------------------------------------
def run() -> int:
    ap = argparse.ArgumentParser(description='Daily regime check (M1 & M2).')
    ap.add_argument('--history', action='store_true', help='one-time: compute all days since HISTORY_START and compare with diagnostic')
    args = ap.parse_args()

    log.info('=' * 60)
    log.info(f'Regime check | mode: {"HISTORY" if args.history else "DAILY"} | RUN_MODE: {mp.RUN_MODE}')
    log.info('=' * 60)

    mp.ACCOUNT_NAME, mp.ACCOUNT_KEY = mp.get_azure_credentials()
    prices      = load_prices()
    etf_symbols = load_etf_symbols()
    top10       = load_top10_by_date()
    tdays       = sorted(prices['date'].unique())
    latest      = pd.Timestamp(tdays[-1])
    log.info(f'Prices up to {latest.date()} | Strategy C dates stored: {len(top10)} | ETF exclusions: {len(etf_symbols)}')

    if args.history:
        dates = [pd.Timestamp(t) for t in tdays if pd.Timestamp(t) >= pd.Timestamp(HISTORY_START)]
        df = compute(prices, etf_symbols, top10, dates, source='history')
        print(f'\nHistory: {len(df)} days {df["date"].min()} .. {df["date"].max()} | signals: {df["signal"].value_counts().to_dict()}')
        if not compare_with_diagnostic(df):
            return 1
    else:
        if latest not in top10:
            log.error(f'Strategy C for {latest.date()} not found in {mp.SIGNALS_C_PATH}. '
                      'Run momentum_pipeline.py (PIPELINE mode) first.')
            return 1
        df = compute(prices, etf_symbols, top10, [latest], source='daily')
        print_today(df.iloc[0].to_dict())

    if mp.RUN_MODE == 'PIPELINE':
        upsert(df)
    else:
        log.info(f'DEV: would upsert {len(df)} row(s) to {REGIME_TABLE_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(run())
