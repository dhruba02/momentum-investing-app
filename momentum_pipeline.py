"""
momentum_pipeline.py
=====================
Standalone momentum signal pipeline.

Reads corporate-action-adjusted NSE EOD data from Azure ADLS, excludes
ETFs/index funds from the universe, computes two independent momentum
strategies, and writes the top-N signals back to Azure.

CONVERTED FROM NOTEBOOK (2026-09-16): this was previously
momentum_pipeline.ipynb. Converted to a standalone script to match every
other script in this project (eod_fetch.py, corporate_actions_fetch.py,
corp_action_adjusted_price_data.py) and how it's actually run — from a
terminal, not Jupyter. Logic is unchanged from the notebook version; this
is a structural conversion only (module-level config/helpers, run()
orchestrator, __main__ entry point), not a rewrite.

STRATEGIES
----------
  Strategy A : 12-1 Month Price Momentum (Jegadeesh-Titman)
  Strategy B : Risk-Adjusted Momentum (Return / Annualised Volatility)
  Strategy C : Multi-Window Momentum (Z-scored 1M/3M/6M) + Consistency Re-rank

RUN MODES
---------
  Both modes anchor CALC_DATE to the latest date actually present in
  enriched/corp_action_adjusted_price_data/prices (queried once, cheaply,
  right after Azure connects, via get_latest_available_date()) -- never a
  hardcoded date, so results always reflect the newest data actually
  loaded, in either mode.
  DEV      : Results printed only. No Azure write (including the ETF list
             fetch or the strategy tables).
  PIPELINE : Results written to Azure enriched/ Delta tables.
  Set env var RUN_MODE=PIPELINE before running for PIPELINE mode.

UNIVERSE
--------
  raw/eod's EQ series includes both individual equities and ETFs/index
  funds (NSE's series code doesn't distinguish instrument type). ETFs are
  excluded via NSE's own authoritative, currently-listed ETF registry
  (NSE.listEtf()) BEFORE any ranking, so MIN_TRADING_DAYS filtering,
  momentum ranking, and the TOP_N cutoff all operate on an equity-only
  pool — see fetch_etf_list() / exclude_etfs().

AZURE STORAGE LAYOUT
---------------------
  Container          : momentum-data
  Inputs  (existing)  : enriched/corp_action_adjusted_price_data/prices
  Outputs (new/exist) : raw/nse_etf_list                  (full overwrite)
                        enriched/strategy_a                (upsert)
                        enriched/strategy_b                (upsert)
                        enriched/strategy_c                (upsert)

ARCHITECTURE
------------
  Section 1  - Imports & configuration
  Section 2  - Azure connection helpers
  Section 3  - Momentum helper (get_price_near)
  Section 4  - Main orchestrator
"""

# =============================================================================
# SECTION 1 — IMPORTS & CONFIGURATION
# =============================================================================

import os
import logging
import tempfile
import shutil
from pathlib import Path
from datetime import date

import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta
from nse import NSE
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)
logging.getLogger('azure.core.pipeline.policies.http_logging_policy').setLevel(logging.WARNING)
logging.getLogger('azure.identity').setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Run mode — set env var RUN_MODE=PIPELINE before running.
# ---------------------------------------------------------------------------
RUN_MODE = os.environ.get('RUN_MODE', 'DEV').upper()

# ---------------------------------------------------------------------------
# Date anchor
# CALC_DATE is NOT set here -- it's determined at runtime, inside run(),
# from the latest date actually present in Azure (see
# get_latest_available_date() in Section 2). Applies to BOTH DEV and
# PIPELINE mode, so the pipeline never silently runs against stale data
# and nobody has to remember to update a hardcoded date.
# ---------------------------------------------------------------------------
CALC_DATE = None  # set inside run()

# ---------------------------------------------------------------------------
# Azure config
# ---------------------------------------------------------------------------
KEY_VAULT_URL        = os.environ['KEY_VAULT_URL']
STORAGE_ACCOUNT      = os.environ['STORAGE_ACCOUNT']
CONTAINER            = 'momentum-data'
ADJUSTED_PRICES_PATH = 'enriched/corp_action_adjusted_price_data/prices'
ETF_LIST_PATH        = 'raw/nse_etf_list'

# Supplementary exclusion — NOT from NSE.listEtf() or equityMetaInfo()
# (both returned empty/404 for this symbol; NSE's public API doesn't
# classify it). Verified instead by price-correlation analysis
# (2026-09-16): AXISILVER's daily returns correlate at 0.97 with
# SILVERBEES (a confirmed NSE silver ETF) -- strong quantitative evidence
# it's a silver-tracking instrument despite the API gap. Revisit if NSE
# ever lists it properly. SILVERTUC was checked and rejected (~0
# correlation -- it's a real, unrelated company, not a silver tracker).
MANUAL_ETF_EXCLUSIONS = {'AXISILVER'}
SIGNALS_A_PATH       = 'enriched/strategy_a'
SIGNALS_B_PATH       = 'enriched/strategy_b'
SIGNALS_C_PATH       = 'enriched/strategy_c'

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------
MOMENTUM_MONTHS  = 12    # total lookback period
SKIP_MONTHS      = 1     # skip most recent month (avoids short-term reversal)
MIN_TRADING_DAYS = 200   # minimum days a stock must have data in lookback window
TOP_N            = 30    # stocks selected per strategy
VOL_WINDOW_DAYS  = 63    # rolling window for volatility (~3 months)

# ---------------------------------------------------------------------------
# Strategy C parameters (additive -- does not affect Strategy A or B)
# ---------------------------------------------------------------------------
MOMENTUM_C_WEIGHTS     = {'1m': 0.25, '3m': 0.40, '6m': 0.35}  # applied to Z-scores, not raw returns
VOLUME_RECENT_MONTHS   = 1     # "recent" window for the volume gate
VOLUME_BASELINE_MONTHS = 6     # non-overlapping baseline window, ending where "recent" starts
VOLUME_RATIO_MIN       = 1.0   # recent avg volume must be >= this x baseline avg volume to qualify
Z_WINSOR_LIMIT         = 3.0   # winsorise each window's Z-score at +/- this before blending

# Set inside run() once Azure credentials are fetched.
ACCOUNT_NAME = None
ACCOUNT_KEY  = None


# =============================================================================
# SECTION 2 — AZURE CONNECTION HELPERS
# =============================================================================

def get_azure_credentials() -> tuple:
    """
    Get a short-lived storage access token (Azure AD) -- no storage account key.
    DefaultAzureCredential: laptop -> a service principal (AZURE_* env vars);
    Azure job -> the job's user-assigned managed identity.
    Returns (account_name, token). The token travels in variables still named
    'account_key' further down (name kept so no other lines need to change).
    """
    log.info('Getting storage access token (Azure AD)...')
    token = DefaultAzureCredential().get_token('https://storage.azure.com/.default').token
    log.info(f'Connected to storage account: {STORAGE_ACCOUNT}')
    return STORAGE_ACCOUNT, token


def adls_uri(table_path: str) -> str:
    return f'abfss://{CONTAINER}@{ACCOUNT_NAME}.dfs.core.windows.net/{table_path}'


def storage_opts() -> dict:
    return {'account_name': ACCOUNT_NAME, 'bearer_token': ACCOUNT_KEY}   # ACCOUNT_KEY now holds the token


def get_latest_available_date() -> date:
    """
    Returns the latest date present in
    enriched/corp_action_adjusted_price_data/prices. Column-only read
    (just 'date'), not a full table load -- same lightweight
    freshness-check pattern already used in eod_fetch.py. Used to anchor
    CALC_DATE dynamically in both DEV and PIPELINE mode, replacing the old
    hardcoded LAST_DATA_DATE constant.
    """
    dt        = DeltaTable(adls_uri(ADJUSTED_PRICES_PATH), storage_options=storage_opts())
    df_dates  = dt.to_pandas(columns=['date'])
    latest_ts = pd.to_datetime(df_dates['date']).max()
    return latest_ts.date()


def write_delta(df: pd.DataFrame, table_path: str, partition_cols: list = None) -> None:
    """
    Upsert DataFrame into an ADLS Delta table, merging on
    (signal_date, symbol, strategy) — same upsert pattern used in
    eod_fetch.py / corporate_actions_fetch.py — so a re-run for a day
    that's already stored updates those rows instead of duplicating them.

    PIPELINE mode: writes to Azure. DEV mode: logs what would be written.
    """
    if RUN_MODE != 'PIPELINE':
        log.info(f'DEV: would upsert {len(df)} rows to {table_path}')
        return

    uri  = adls_uri(table_path)
    opts = storage_opts()
    try:
        dt = DeltaTable(uri, storage_options=opts)
        (
            dt.merge(
                source=df,
                predicate=(
                    'target.signal_date = source.signal_date AND '
                    'target.symbol = source.symbol AND '
                    'target.strategy = source.strategy'
                ),
                source_alias='source',
                target_alias='target',
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        log.info(f'Delta merge OK -> {table_path} ({len(df)} rows)')
    except TableNotFoundError:
        write_deltalake(
            uri,
            df,
            partition_by    = partition_cols or [],
            mode            = 'error',
            storage_options = opts,
        )
        log.info(f'Delta write OK (table created) -> {table_path} ({len(df)} rows)')


# =============================================================================
# SECTION 3 — MOMENTUM HELPER
# =============================================================================

def get_price_near(pivot: pd.DataFrame, target: pd.Timestamp, tolerance_days: int = 10) -> pd.Series:
    """
    Get closing price for each symbol on nearest trading day at or before target.
    Returns NaN for symbols with no data within tolerance_days before target.
    """
    window = pivot[
        (pivot.index >= target - pd.Timedelta(days=tolerance_days)) &
        (pivot.index <= target)
    ]
    return window.iloc[-1] if not window.empty else pd.Series(dtype=float)


# =============================================================================
# SECTION 4 — MAIN ORCHESTRATOR
# =============================================================================

def run() -> None:
    global ACCOUNT_NAME, ACCOUNT_KEY, CALC_DATE

    log.info('=' * 60)
    log.info('Momentum Pipeline')
    log.info(f'RUN_MODE  : {RUN_MODE}')
    log.info(f'TOP_N     : {TOP_N} stocks per strategy')
    log.info('=' * 60)

    ACCOUNT_NAME, ACCOUNT_KEY = get_azure_credentials()
    log.info(f'Connected to: {ACCOUNT_NAME}')

    # -- Anchor CALC_DATE to the latest date actually present in Azure -------
    # Applies to BOTH DEV and PIPELINE mode -- see get_latest_available_date()
    # in Section 2. Replaces the old hardcoded LAST_DATA_DATE constant.
    CALC_DATE = get_latest_available_date()
    log.info(f'CALC_DATE : {CALC_DATE}  (latest date available in {ADJUSTED_PRICES_PATH})')

    # -- Fetch & store NSE ETF list (universe exclusion source) ---------------
    # raw/eod's EQ series includes both individual equities AND ETFs/index
    # funds — NSE's series code doesn't distinguish instrument type, only
    # settlement type. NSE.listEtf() is NSE's own authoritative, currently-
    # listed ETF registry — used instead of guessing from ticker text (which
    # has real collision risk: e.g. 'GOLD' as a keyword would wrongly catch
    # GOLDIAM, a real jewellery company, not a gold ETF).
    #
    # Fetched fresh and fully overwritten every run — a current snapshot,
    # not a history. NOTE: reflects TODAY's listed ETFs; a since-delisted
    # ETF wouldn't appear here (a narrow, accepted edge case).
    tmp_dir = Path(tempfile.mkdtemp(prefix='nse_etf_'))
    try:
        nse_client   = NSE(tmp_dir, use_http2=True)
        etf_response = nse_client.list_etf()
        nse_client.exit()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    df_etf_list = pd.DataFrame(etf_response['data'])[['symbol']].copy()
    df_etf_list['symbol'] = df_etf_list['symbol'].astype(str).str.strip().str.upper()
    df_etf_list = df_etf_list.drop_duplicates().reset_index(drop=True)

    log.info(f'NSE ETF list: {len(df_etf_list)} symbols fetched')

    if RUN_MODE == 'PIPELINE':
        write_deltalake(
            adls_uri(ETF_LIST_PATH),
            df_etf_list,
            mode='overwrite',
            schema_mode='overwrite',
            storage_options=storage_opts(),
        )
        log.info(f'Delta overwrite OK -> {ETF_LIST_PATH} ({len(df_etf_list)} rows)')
    else:
        log.info(f'DEV: would overwrite {len(df_etf_list)} rows to {ETF_LIST_PATH}')

    # -- Load corporate-action-adjusted EOD data from Azure --------------------
    # Reads enriched/corp_action_adjusted_price_data/prices (produced by
    # corp_action_adjusted_price_data.py) instead of raw raw/eod/, and uses
    # adj_close (backward-adjusted for Bonus/Split actions) instead of the
    # raw close price — otherwise a Bonus/Split during the lookback window
    # would look like a huge fake price drop and corrupt the momentum
    # signal. df_eod is kept as the variable name for minimal downstream
    # changes, but it holds adjusted-price data, not raw EOD.
    #
    # Filters to the lookback window needed for momentum calculations:
    #   from (CALC_DATE - 14 months) to CALC_DATE
    #   14 months = 12 month lookback + 1 skip month + 1 month buffer
    lookback_start = CALC_DATE - relativedelta(months=MOMENTUM_MONTHS + SKIP_MONTHS + 1)

    log.info(f'Loading adjusted EOD data: {lookback_start} to {CALC_DATE}')

    try:
        dt     = DeltaTable(adls_uri(ADJUSTED_PRICES_PATH), storage_options=storage_opts())
        df_eod = dt.to_pandas()
    except TableNotFoundError:
        raise RuntimeError(
            f'{ADJUSTED_PRICES_PATH} table not found. '
            'Run corp_action_adjusted_price_data.py in PIPELINE mode first.'
        )

    df_eod['date']      = pd.to_datetime(df_eod['date'])
    df_eod['adj_close'] = pd.to_numeric(df_eod['adj_close'], errors='coerce')
    df_eod['volume']    = pd.to_numeric(df_eod['volume'],    errors='coerce')
    df_eod['symbol']    = df_eod['symbol'].astype(str).str.strip().str.upper()

    df_eod = df_eod[
        (df_eod['date'] >= pd.Timestamp(lookback_start)) &
        (df_eod['date'] <= pd.Timestamp(CALC_DATE)) &
        (df_eod['adj_close'].notna())
    ].copy()

    log.info(f'Loaded: {len(df_eod):,} rows, {df_eod["symbol"].nunique():,} symbols')
    log.info(f'Date range: {df_eod["date"].min().date()} to {df_eod["date"].max().date()}')

    # -- Exclude ETFs from the equity universe ---------------------------------
    # Uses df_etf_list fetched above directly (in-memory), not a re-read
    # from Azure — a DEV-mode run never writes raw/nse_etf_list, so reading
    # it back would fail on a first-ever run. Applied here, BEFORE any
    # ranking, so MIN_TRADING_DAYS, momentum ranking, and TOP_N all operate
    # on an equity-only pool. Filtering later (e.g. right before writing
    # results) would strip ETFs out of an already-finalised top N without
    # backfilling real qualifying stocks in their place.
    etf_symbols_nse    = set(df_etf_list['symbol'])
    etf_symbols        = etf_symbols_nse | MANUAL_ETF_EXCLUSIONS
    manual_hits        = MANUAL_ETF_EXCLUSIONS & set(df_eod['symbol'].unique())

    n_before = df_eod['symbol'].nunique()
    df_eod   = df_eod[~df_eod['symbol'].isin(etf_symbols)].copy()
    n_after  = df_eod['symbol'].nunique()

    log.info(
        f'ETF exclusion: {n_before - n_after} symbols removed ({n_before} -> {n_after} remain) '
        f'[{len(etf_symbols_nse)} from NSE list, {len(manual_hits)} manual: {sorted(manual_hits)}]'
    )

    # -- Strategy A: 12-1 Month Price Momentum ---------------------------------
    # Classic Jegadeesh-Titman momentum:
    #   momentum_return = (price 1 month ago) / (price 12 months ago) - 1
    # Skip the most recent month to avoid short-term mean reversion.
    # Filter: symbol must have at least MIN_TRADING_DAYS data in the window.
    df_pivot = df_eod.pivot_table(index='date', columns='symbol', values='adj_close')
    df_pivot = df_pivot.sort_index()

    date_12m = pd.Timestamp(CALC_DATE - relativedelta(months=MOMENTUM_MONTHS))
    date_1m  = pd.Timestamp(CALC_DATE - relativedelta(months=SKIP_MONTHS))

    log.info(f'Strategy A | 12m ref: {date_12m.date()} | 1m ref: {date_1m.date()}')

    price_12m          = get_price_near(df_pivot, date_12m)
    price_1m           = get_price_near(df_pivot, date_1m)
    trading_day_counts = df_pivot.count()

    momentum_return = (price_1m / price_12m) - 1

    df_signals_a = pd.DataFrame({
        'symbol'          : momentum_return.index,
        'momentum_return' : momentum_return.values,
        'price_12m_ago'   : price_12m.reindex(momentum_return.index).values,
        'price_1m_ago'    : price_1m.reindex(momentum_return.index).values,
        'trading_days'    : trading_day_counts.reindex(momentum_return.index).values,
    })

    df_signals_a = df_signals_a[
        (df_signals_a['trading_days'] >= MIN_TRADING_DAYS) &
        (df_signals_a['momentum_return'].notna())
    ].copy()

    # method='first' avoids the tie-truncation bug where pandas' default
    # method='average' gives tied stocks a fractional rank (e.g. 5.5),
    # which .astype(int) truncated to duplicate integer ranks. 'first'
    # always yields distinct integer ranks; the tie-break itself (by row
    # order) is arbitrary but deterministic.
    df_signals_a['rank_a'] = df_signals_a['momentum_return'].rank(method='first', ascending=False).astype(int)
    df_signals_a = df_signals_a.sort_values('rank_a')

    log.info(f'Strategy A: {len(df_signals_a)} stocks passed filter')

    # -- Strategy A: select top N and write to Azure ---------------------------
    df_top_a = df_signals_a[df_signals_a['rank_a'] <= TOP_N].copy()

    df_top_a['signal_date']   = CALC_DATE
    df_top_a['strategy']      = 'A'
    df_top_a['strategy_desc'] = '12-1 Month Price Momentum'

    write_delta(df_top_a, SIGNALS_A_PATH, partition_cols=['signal_date'])

    print(f'Strategy A — Top {TOP_N} momentum stocks as of {CALC_DATE}')
    print(df_top_a[['rank_a', 'symbol', 'momentum_return', 'price_12m_ago', 'price_1m_ago']].to_string(index=False))

    # -- Strategy B: Risk-Adjusted Momentum ------------------------------------
    # Risk-adjusted momentum score = momentum_return / annualised_volatility.
    # Favours stocks with smooth, consistent uptrends over volatile ones
    # that achieved the same return through wild swings. Volatility =
    # annualised std dev of daily % returns over VOL_WINDOW_DAYS measured
    # up to 1 month ago (consistent with the momentum window). Strategy A
    # and B are completely independent — different ranking metric,
    # different portfolio. Overlap is reported but not forced.
    df_returns = df_pivot.pct_change().iloc[1:]

    vol_end   = df_pivot.index[df_pivot.index <= date_1m].max()
    vol_start = vol_end - pd.Timedelta(days=int(VOL_WINDOW_DAYS * 1.5))  # buffer for gaps

    df_vol_window = df_returns[
        (df_returns.index >= vol_start) &
        (df_returns.index <= vol_end)
    ].tail(VOL_WINDOW_DAYS)

    volatility_ann = df_vol_window.std() * np.sqrt(252)

    df_signals_b = df_signals_a[['symbol', 'momentum_return', 'trading_days']].copy()
    df_signals_b['volatility_ann'] = volatility_ann.reindex(df_signals_b['symbol']).values

    df_signals_b = df_signals_b[
        df_signals_b['volatility_ann'].notna() &
        (df_signals_b['volatility_ann'] > 0)
    ].copy()

    df_signals_b['risk_adj_score'] = (
        df_signals_b['momentum_return'] / df_signals_b['volatility_ann']
    )

    # method='first' — see Strategy A's rank_a above for rationale.
    df_signals_b['rank_b'] = df_signals_b['risk_adj_score'].rank(method='first', ascending=False).astype(int)
    df_signals_b = df_signals_b.sort_values('rank_b')

    log.info(f'Strategy B: {len(df_signals_b)} stocks passed filter')

    # -- Strategy B: select top N and write to Azure ---------------------------
    df_top_b = df_signals_b[df_signals_b['rank_b'] <= TOP_N].copy()

    # Optional local CSV export — kept for manual spot-checking only, Azure
    # Delta tables (write_delta above) are the source of truth. Uncomment to use.
    # results_dir = 'results'
    # df_top_a.to_csv(f'{results_dir}/strategy_A_{CALC_DATE}.csv', index=False)
    # df_top_b.to_csv(f'{results_dir}/strategy_B_{CALC_DATE}.csv', index=False)
    # print(f'Saved {CALC_DATE} signals to {results_dir}')

    df_top_b['signal_date']   = CALC_DATE
    df_top_b['strategy']      = 'B'
    df_top_b['strategy_desc'] = 'Risk-Adjusted Momentum (Return / Annualised Volatility)'

    write_delta(df_top_b, SIGNALS_B_PATH, partition_cols=['signal_date'])

    print(f'Strategy B — Top {TOP_N} risk-adjusted momentum stocks as of {CALC_DATE}')
    print(df_top_b[['rank_b', 'symbol', 'momentum_return', 'volatility_ann', 'risk_adj_score']].to_string(index=False))

    overlap = set(df_top_a['symbol']) & set(df_top_b['symbol'])
    print(f'\nOverlap A & B (top {TOP_N} each): {len(overlap)} stocks')
    if overlap:
        print(sorted(overlap))

    # -- Strategy C: Multi-Window Momentum + Consistency (Layer 1 shortlist) ---
    # Volume-gated, Z-scored multi-window composite momentum score, re-ranked
    # by path-efficiency ("momentum consistency") within the top TOP_N. Built
    # as a separate, additive strategy -- does not read from or modify any
    # Strategy A/B DataFrame; only reads the shared df_eod / df_pivot inputs
    # and get_price_near() helper, all of which are unchanged.
    #
    # Windows: 1M / 3M / 6M, no skip-month (uses CALC_DATE directly as the
    # reference point) -- short-term reversal risk is caught downstream by
    # the consistency re-rank rather than by skipping recent data, since this
    # strategy is designed to catch multi-month moves early, not late.
    #
    # Composite score: each window's raw return is Z-scored cross-
    # sectionally (across the volume-gated, MIN_TRADING_DAYS-filtered
    # universe) before weighting -- NOT a weighted sum of raw returns, since
    # 6M returns naturally have larger cross-sectional spread than 1M
    # returns; weighting raw values would let 6M dominate regardless of the
    # nominal weight. Z-scores are winsorised at +/-Z_WINSOR_LIMIT before
    # blending, so one extreme outlier (e.g. a multi-bagger) can't swamp
    # the composite.
    log.info('-' * 60)
    log.info('Strategy C | Multi-window momentum + consistency')

    # -- Volume gate: recent 1M avg volume vs. non-overlapping 6M baseline --
    df_vol_pivot = df_eod.pivot_table(index='date', columns='symbol', values='volume')
    df_vol_pivot = df_vol_pivot.sort_index()

    date_recent_start_c   = pd.Timestamp(CALC_DATE - relativedelta(months=VOLUME_RECENT_MONTHS))
    date_baseline_start_c = pd.Timestamp(CALC_DATE - relativedelta(months=VOLUME_RECENT_MONTHS + VOLUME_BASELINE_MONTHS))

    recent_vol = df_vol_pivot[
        (df_vol_pivot.index > date_recent_start_c) & (df_vol_pivot.index <= pd.Timestamp(CALC_DATE))
    ].mean()
    baseline_vol = df_vol_pivot[
        (df_vol_pivot.index > date_baseline_start_c) & (df_vol_pivot.index <= date_recent_start_c)
    ].mean()

    volume_ratio = recent_vol / baseline_vol.replace(0, np.nan)

    log.info(
        f'Strategy C volume gate: recent={date_recent_start_c.date()}->{CALC_DATE}, '
        f'baseline={date_baseline_start_c.date()}->{date_recent_start_c.date()}, '
        f'threshold={VOLUME_RATIO_MIN}'
    )

    # -- Multi-window returns (no skip-month; uses CALC_DATE directly) -------
    date_now_c = pd.Timestamp(CALC_DATE)
    date_1m_c  = pd.Timestamp(CALC_DATE - relativedelta(months=1))
    date_3m_c  = pd.Timestamp(CALC_DATE - relativedelta(months=3))
    date_6m_c  = pd.Timestamp(CALC_DATE - relativedelta(months=6))

    price_now_c = get_price_near(df_pivot, date_now_c)
    price_1m_c  = get_price_near(df_pivot, date_1m_c)
    price_3m_c  = get_price_near(df_pivot, date_3m_c)
    price_6m_c  = get_price_near(df_pivot, date_6m_c)

    trading_day_counts_c = df_pivot.count()

    ret_1m_c = (price_now_c / price_1m_c) - 1
    ret_3m_c = (price_now_c / price_3m_c) - 1
    ret_6m_c = (price_now_c / price_6m_c) - 1

    df_signals_c = pd.DataFrame({
        'symbol'       : trading_day_counts_c.index,
        'trading_days' : trading_day_counts_c.values,
    })
    df_signals_c['ret_1m']       = ret_1m_c.reindex(df_signals_c['symbol']).values
    df_signals_c['ret_3m']       = ret_3m_c.reindex(df_signals_c['symbol']).values
    df_signals_c['ret_6m']       = ret_6m_c.reindex(df_signals_c['symbol']).values
    df_signals_c['volume_ratio']          = volume_ratio.reindex(df_signals_c['symbol']).values
    df_signals_c['avg_volume_recent_1m']   = recent_vol.reindex(df_signals_c['symbol']).values
    df_signals_c['avg_volume_baseline_6m'] = baseline_vol.reindex(df_signals_c['symbol']).values

    # -- Apply filters: trading-day coverage, volume gate, complete windows --
    n_before_c = len(df_signals_c)
    df_signals_c = df_signals_c[
        (df_signals_c['trading_days'] >= MIN_TRADING_DAYS) &
        (df_signals_c['volume_ratio'] >= VOLUME_RATIO_MIN) &
        df_signals_c['ret_1m'].notna() &
        df_signals_c['ret_3m'].notna() &
        df_signals_c['ret_6m'].notna()
    ].copy()

    log.info(
        f'Strategy C: {n_before_c} candidates -> {len(df_signals_c)} passed '
        'trading-days + volume-gate + data-completeness filters'
    )

    # -- Z-score each window cross-sectionally, winsorise, then weight-blend -
    for col, z_col in [('ret_1m', 'z_1m'), ('ret_3m', 'z_3m'), ('ret_6m', 'z_6m')]:
        mu, sigma = df_signals_c[col].mean(), df_signals_c[col].std()
        z = (df_signals_c[col] - mu) / sigma if sigma > 0 else 0.0
        df_signals_c[z_col] = np.clip(z, -Z_WINSOR_LIMIT, Z_WINSOR_LIMIT)

    df_signals_c['momentum_score_c'] = (
        MOMENTUM_C_WEIGHTS['1m'] * df_signals_c['z_1m'] +
        MOMENTUM_C_WEIGHTS['3m'] * df_signals_c['z_3m'] +
        MOMENTUM_C_WEIGHTS['6m'] * df_signals_c['z_6m']
    )

    # method='first' -- see Strategy A's rank_a above for rationale (avoids
    # fractional-tie truncation bug).
    df_signals_c['rank_momentum_c'] = df_signals_c['momentum_score_c'].rank(method='first', ascending=False).astype(int)
    df_signals_c = df_signals_c.sort_values('rank_momentum_c')

    # -- Cut to top TOP_N by momentum score (fixed shortlist size) -----------
    df_top_c = df_signals_c[df_signals_c['rank_momentum_c'] <= TOP_N].copy()

    log.info(f'Strategy C: cut to top {TOP_N} by momentum_score_c')

    # -- Momentum consistency (path efficiency), trailing 3M, weekly returns -
    # efficiency = net 3M return / sum(|weekly returns|) over the same
    # window. A smooth, steady climb scores near 1; a spiky path that nets
    # the same return scores much lower. Computed only for the top TOP_N
    # (all that's needed for the re-rank), using the SAME 3M return
    # (ret_3m) already computed above as the numerator, so it's anchored to
    # the same reference points as the momentum score.
    df_weekly_pivot = df_pivot[
        (df_pivot.index > date_3m_c) & (df_pivot.index <= date_now_c)
    ].resample('W').last()

    df_weekly_returns = df_weekly_pivot[df_top_c['symbol']].pct_change().iloc[1:]
    gross_path_3m = df_weekly_returns.abs().sum()

    df_top_c['gross_path_3m'] = gross_path_3m.reindex(df_top_c['symbol']).values
    df_top_c['consistency']   = df_top_c['ret_3m'] / df_top_c['gross_path_3m'].replace(0, np.nan)

    df_top_c = df_top_c[df_top_c['consistency'].notna()].copy()

    # method='first' -- see Strategy A's rank_a above for rationale.
    df_top_c['rank_c'] = df_top_c['consistency'].rank(method='first', ascending=False).astype(int)
    df_top_c = df_top_c.sort_values('rank_c')

    log.info(f'Strategy C: {len(df_top_c)} stocks re-ranked by consistency (final shortlist)')

    # -- Write to Azure --------------------------------------------------------
    df_top_c['signal_date']   = CALC_DATE
    df_top_c['strategy']      = 'C'
    df_top_c['strategy_desc'] = 'Multi-Window Momentum (Z-scored 1M/3M/6M) + Consistency Re-rank'

    write_delta(df_top_c, SIGNALS_C_PATH, partition_cols=['signal_date'])

    print(f'\nStrategy C — Top shortlist (momentum-filtered top {TOP_N}, re-ranked by consistency) as of {CALC_DATE}')
    print(df_top_c[[
        'rank_c', 'symbol', 'consistency', 'rank_momentum_c', 'momentum_score_c',
        'ret_1m', 'ret_3m', 'ret_6m', 'volume_ratio', 'avg_volume_recent_1m', 'avg_volume_baseline_6m'
    ]].to_string(index=False))

    # -- Excel export (PIPELINE mode only) -------------------------------------
    # Writes Strategy A/B/C top-N output into one workbook, one sheet per
    # strategy, for manual review/curation (e.g. picking the final Top 10 from
    # Strategy C's shortlist). Local file only -- does not affect the Azure
    # writes above, and does not run in DEV mode (kept fast/side-effect-light
    # for iteration/testing). Requires the openpyxl package.
    if RUN_MODE == 'PIPELINE':
        results_dir = Path(__file__).resolve().parent / 'results'
        results_dir.mkdir(exist_ok=True)
        excel_path = results_dir / f'momentum_signals_{CALC_DATE}.xlsx'
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_top_a.to_excel(writer, sheet_name='Strategy_A', index=False)
            df_top_b.to_excel(writer, sheet_name='Strategy_B', index=False)
            df_top_c.to_excel(writer, sheet_name='Strategy_C', index=False)
        log.info(f'Excel export OK -> {excel_path}')

    log.info('=' * 60)
    log.info('Momentum pipeline complete')
    log.info('=' * 60)


if __name__ == '__main__':
    run()
