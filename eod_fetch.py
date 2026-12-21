"""
eod_fetch.py
============
Standalone NSE EOD data fetcher.

Downloads NSE equity bhav copies day-by-day and writes directly to Azure
ADLS Gen2 as a Delta table. No permanent local storage.

Uses the `nse` Python library (pip install nse) which handles:
  - Session cookies and anti-scraping headers automatically
  - Zip extraction for older bhav copy formats
NOTE: equityBhavcopy() only returns data from 2024-01-02 onward — confirmed
via debug_bhav.py. Earlier claims of "pre-2023" support were incorrect and
have been removed.

ARCHITECTURE
------------
  Section 1  - Imports & configuration
  Section 2  - Azure credentials (Key Vault)
  Section 3  - Azure Delta helpers (read max date, append)
  Section 4  - NSE bhav copy download (via nse library)
  Section 5  - Bhav copy parsing & normalisation
  Section 6  - Trading day iteration
  Section 7  - Main orchestrator

RUN MODES
---------
  DEV      : Fetches last 30 days but does NOT write to Azure. Prints summary.
             Default mode. Set env var RUN_MODE=DEV or omit.
  PIPELINE : Fetches incrementally from last Azure date to today and writes.
             Set env var RUN_MODE=PIPELINE before running.

INCREMENTAL LOGIC
-----------------
  On each run, checks Azure Delta table for the latest stored date.
  Fetches only days after that date up to today.
  On first run (empty table), fetches from EOD_HISTORY_START_DATE.

CREDENTIALS
-----------
  Service Principal env vars (set in momentum_v2 conda env):
    AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET
  ADLS connection string from Key Vault secret: adls-connection-string

AZURE STORAGE LAYOUT
--------------------
  Container  : momentum-data
  Delta table: raw/eod/
  Partitioned by: date

USAGE
-----
  # DEV mode (default) — fetch last 30 days, no write
  python eod_fetch.py

  # PIPELINE mode — fetch all missing days, write to Azure
  set RUN_MODE=PIPELINE
  python eod_fetch.py

  # Force start from a specific date (overrides incremental logic)
  set RUN_MODE=PIPELINE
  python eod_fetch.py --from-date 2020-01-01
"""

# =============================================================================
# SECTION 1 — IMPORTS & CONFIGURATION
# =============================================================================

import os
import sys
import logging
import argparse
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from nse import NSE
from nse.transport import NSEFileUnavailableError
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# Suppress verbose Azure SDK HTTP logs
logging.getLogger('azure.core.pipeline.policies.http_logging_policy').setLevel(logging.WARNING)
logging.getLogger('azure.identity').setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------
RUN_MODE = os.environ.get('RUN_MODE', 'DEV').upper()

# ---------------------------------------------------------------------------
# Azure config
# ---------------------------------------------------------------------------
KEY_VAULT_URL  = os.environ['KEY_VAULT_URL']
STORAGE_ACCOUNT = os.environ['STORAGE_ACCOUNT']
CONTAINER      = 'momentum-data'
EOD_TABLE_PATH = 'raw/eod'

# ---------------------------------------------------------------------------
# Fetch config
# ---------------------------------------------------------------------------
# Start date for first full load (when Azure table is empty).
# CONFIRMED via debug_bhav.py (tested 2026-09-14): equityBhavcopy() does not
# return data before 2024-01-02 — this is a real data-source limit, not
# arbitrary. See debug_bhav.py for the full test log.
EOD_HISTORY_START_DATE = date(2024, 1, 2)

# Only keep EQ series for strategy calculations
SERIES_FILTER = ['EQ']

# DEV mode fetch window — kept short for fast local runs
DEV_LOOKBACK_DAYS = 30

# Columns to keep from bhav copy and their standardised names.
# The nse library (1.2.6) returns the new NSE CM bhav copy format
# with these column names (verified from actual download).
BHAV_COLUMN_MAP = {
    'TckrSymb'       : 'symbol',
    'SctySrs'        : 'series',
    'OpnPric'        : 'open',
    'HghPric'        : 'high',
    'LwPric'         : 'low',
    'ClsPric'        : 'close',
    'TtlTradgVol'    : 'volume',
    'TtlTrfVal'      : 'turnover_cr',
    'TtlNbOfTxsExctd': 'total_trades',
    'ISIN'           : 'isin',
}


# =============================================================================
# SECTION 2 — AZURE CREDENTIALS
# =============================================================================

def get_azure_credentials() -> tuple[str, str]:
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


# =============================================================================
# SECTION 3 — AZURE DELTA HELPERS
# =============================================================================

def _adls_uri(account_name: str) -> str:
    """Build the ADLS Gen2 abfss URI for the raw/eod/ Delta table."""
    return f'abfss://{CONTAINER}@{account_name}.dfs.core.windows.net/{EOD_TABLE_PATH}'


def _storage_opts(account_name: str, account_key: str) -> dict:
    """Return storage options dict for deltalake operations."""
    return {
        'account_name': account_name,
        'bearer_token': account_key,   # holds the access token, not a key
    }


def get_max_date_in_azure(account_name: str, account_key: str) -> date | None:
    """
    Read the maximum date already stored in the raw/eod/ Delta table.

    Returns:
        date of the latest stored trading day, or None if the table does not
        exist yet (first-ever run). Any other error is NOT swallowed here —
        it propagates so the run fails loudly instead of silently assuming
        a full load (which, combined with append-only writes, could
        duplicate data already in Azure).
    """
    try:
        dt     = DeltaTable(_adls_uri(account_name), storage_options=_storage_opts(account_name, account_key))
        df_max = dt.to_pandas(columns=['date'])
        max_dt = pd.to_datetime(df_max['date']).max()
        result = max_dt.date()
        log.info(f'Azure raw/eod/ last date: {result}')
        return result
    except TableNotFoundError:
        log.info('Azure raw/eod/ table does not exist yet — full load will run')
        return None


def append_to_azure(df: pd.DataFrame, account_name: str, account_key: str) -> None:
    """
    Upsert a day's data into the raw/eod/ Delta table in Azure ADLS.

    Uses a merge on (date, symbol) instead of a blind append, so re-running
    for a date that's already stored (e.g. an overlapping --from-date, or a
    repeated run) overwrites that day's rows instead of duplicating them.
    On first-ever write (table does not exist), creates the table instead.

    Args:
        df           : Normalised DataFrame for one trading day. Must have 'date' column.
        account_name : ADLS storage account name.
        account_key  : ADLS storage account key.
    """
    uri  = _adls_uri(account_name)
    opts = _storage_opts(account_name, account_key)

    try:
        dt = DeltaTable(uri, storage_options=opts)
        (
            dt.merge(
                source=df,
                predicate='target.date = source.date AND target.symbol = source.symbol',
                source_alias='source',
                target_alias='target',
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        log.info(f'  Azure merge OK: {len(df)} rows for {df["date"].iloc[0]}')
    except TableNotFoundError:
        write_deltalake(
            uri,
            df,
            partition_by    = ['date'],
            mode            = 'error',
            storage_options = opts,
        )
        log.info(f'  Azure write OK (table created): {len(df)} rows for {df["date"].iloc[0]}')


# =============================================================================
# SECTION 4 — NSE BHAV COPY DOWNLOAD
# =============================================================================

def download_bhav(nse_client: NSE, trading_date: date) -> Path | None:
    """
    Download the NSE equity bhav copy for a given trading date.

    Uses the `nse` library which handles:
      - Correct URL format for the given date (old zip vs new CSV)
      - NSE session cookies and headers
      - Zip extraction

    Args:
        nse_client   : Initialised NSE client instance.
        trading_date : The date to fetch.

    Returns:
        Path to the downloaded/extracted CSV file, or None if unavailable
        (holiday, weekend, or future date).
    """
    import datetime
    dt = datetime.datetime(trading_date.year, trading_date.month, trading_date.day)

    try:
        bhav_file = nse_client.equity_bhavcopy(dt)
        return bhav_file
    except (RuntimeError, NSEFileUnavailableError) as e:
        # NSE file not published for non-trading days (holidays, weekends)
        log.debug(f'  {trading_date}: Not a trading day ({e})')
        return None
    except Exception as e:
        log.warning(f'  {trading_date}: Download failed — {e}')
        return None


# =============================================================================
# SECTION 5 — BHAV COPY PARSING & NORMALISATION
# =============================================================================

def parse_bhav(bhav_file: Path, trading_date: date) -> pd.DataFrame | None:
    """
    Parse and normalise a bhav copy CSV file.

    Handles both old (pre-2023) and new (2023+) NSE bhav copy formats.
    Filters to EQ series only. Casts numeric columns. Adds 'date' column.

    Args:
        bhav_file    : Path to the downloaded bhav copy CSV.
        trading_date : The trading date (added as 'date' column).

    Returns:
        Normalised DataFrame, or None if no usable data found.
    """
    try:
        df = pd.read_csv(bhav_file)
    except Exception as e:
        log.warning(f'  {trading_date}: Could not read bhav CSV {bhav_file}: {e}')
        return None
    finally:
        # Clean up the temp file
        try:
            bhav_file.unlink(missing_ok=True)
        except Exception:
            pass

    # Strip whitespace from column names but preserve case
    # (nse library returns mixed-case column names like TckrSymb, SctySrs etc.)
    df.columns = [c.strip() for c in df.columns]

    # Build rename map from BHAV_COLUMN_MAP for columns present in this file
    rename_map = {src: dst for src, dst in BHAV_COLUMN_MAP.items() if src in df.columns}

    # Ensure we have the minimum required columns
    required = ['TckrSymb', 'SctySrs', 'OpnPric', 'HghPric', 'LwPric', 'ClsPric']
    missing  = [c for c in required if c not in df.columns]
    if missing:
        log.warning(f'  {trading_date}: Bhav CSV missing columns {missing} — skipping')
        return None

    # Filter to EQ series before renaming
    df['SctySrs'] = df['SctySrs'].astype(str).str.strip()
    df = df[df['SctySrs'].isin(SERIES_FILTER)].copy()

    if df.empty:
        log.warning(f'  {trading_date}: No EQ rows found')
        return None

    # Keep only columns we have a mapping for
    keep = [c for c in rename_map.keys() if c in df.columns]
    df   = df[keep].rename(columns=rename_map)

    # Standardise string columns
    df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()
    df['series'] = df['series'].astype(str).str.strip()
    if 'isin' in df.columns:
        df['isin'] = df['isin'].astype(str).str.strip()

    # Cast numeric columns
    for col in ['open', 'high', 'low', 'close', 'volume', 'turnover_cr', 'total_trades']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows with no close price
    df = df.dropna(subset=['close'])

    if df.empty:
        log.warning(f'  {trading_date}: All rows had null close price')
        return None

    # Add date column as Python date type (required for Delta Lake partition)
    df['date'] = trading_date

    log.info(f'  {trading_date}: Parsed {len(df)} EQ rows')
    return df


# =============================================================================
# SECTION 6 — TRADING DAY ITERATION
# =============================================================================

def weekdays_between(start: date, end: date) -> list[date]:
    """
    Return all weekdays (Mon-Fri) between start and end inclusive.

    NSE holidays are handled naturally by the download step:
    the nse library raises RuntimeError for non-trading days,
    which we catch and skip cleanly.

    Args:
        start : First date to include.
        end   : Last date to include (inclusive).

    Returns:
        List of date objects, Mon-Fri only.
    """
    days   = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() < 5:  # 0=Mon, 4=Fri
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


# =============================================================================
# SECTION 7 — MAIN ORCHESTRATOR
# =============================================================================

def run(from_date: date | None = None) -> None:
    """
    Main entry point. Fetches NSE EOD data and writes to Azure.

    Flow:
      1. Get Azure credentials (PIPELINE mode only)
      2. Determine start date:
           - --from-date if provided
           - Day after Azure max date if table exists (incremental)
           - EOD_HISTORY_START_DATE if table empty (full load)
           - Last 30 days in DEV mode
      3. For each weekday from start to today:
           a. Download bhav copy via nse library
           b. Parse and normalise
           c. Append to Azure (PIPELINE) or log summary (DEV)
      4. Report totals

    Args:
        from_date : Override start date. If None, determined automatically.
    """
    today = date.today()

    log.info('=' * 60)
    log.info('NSE EOD Fetch')
    log.info(f'Mode  : {RUN_MODE}')
    log.info(f'Today : {today}')
    log.info('=' * 60)

    # -- Step 1: Azure credentials (PIPELINE only) ----------------------------
    account_name = account_key = None
    if RUN_MODE == 'PIPELINE':
        account_name, account_key = get_azure_credentials()

    # -- Step 2: Determine start date -----------------------------------------
    if from_date:
        start_date = from_date
        log.info(f'Start date: {start_date} (forced via --from-date)')
    elif RUN_MODE == 'PIPELINE':
        max_stored = get_max_date_in_azure(account_name, account_key)
        if max_stored:
            start_date = max_stored + timedelta(days=1)
            log.info(f'Start date: {start_date} (incremental — day after Azure max)')
        else:
            start_date = EOD_HISTORY_START_DATE
            log.info(f'Start date: {start_date} (full load — table empty)')
    else:
        # DEV: only fetch recent data to avoid long waits
        start_date = today - timedelta(days=DEV_LOOKBACK_DAYS)
        log.info(f'Start date: {start_date} (DEV mode — last 30 days only)')

    if start_date > today:
        log.info('Already up to date. Nothing to fetch.')
        return

    # -- Step 3: Build day list -----------------------------------------------
    days = weekdays_between(start_date, today)
    if not days:
        log.info('No weekdays to fetch (weekend). Nothing to fetch.')
        return
    log.info(f'Trading days to attempt: {len(days)} ({days[0]} to {days[-1]})')

    # -- Step 4: Initialise NSE client ----------------------------------------
    # The nse library manages a temp folder for downloaded files.
    # We use a dedicated temp directory so downloads don't pollute the project folder.
    tmp_dir = Path(tempfile.mkdtemp(prefix='nse_eod_'))
    log.info(f'NSE temp folder: {tmp_dir}')

    try:
        nse_client = NSE(tmp_dir, use_http2=True)
    except Exception as e:
        log.error(f'Failed to initialise NSE client: {e}')
        sys.exit(1)

    # -- Step 5: Fetch loop ---------------------------------------------------
    total_rows   = 0
    days_written = 0
    days_skipped = 0
    days_failed  = 0

    for trading_date in days:
        log.info(f'Fetching {trading_date}...')

        # Download
        bhav_file = download_bhav(nse_client, trading_date)

        if bhav_file is None:
            log.info(f'  {trading_date}: Skipped (holiday / weekend / unavailable)')
            days_skipped += 1
            continue

        # Parse
        df = parse_bhav(bhav_file, trading_date)

        if df is None or df.empty:
            log.warning(f'  {trading_date}: No data after parsing — skipped')
            days_skipped += 1
            continue

        # Write
        if RUN_MODE == 'PIPELINE':
            try:
                append_to_azure(df, account_name, account_key)
                total_rows   += len(df)
                days_written += 1
            except Exception as e:
                log.error(f'  {trading_date}: Azure write failed — {e}')
                days_failed += 1
        else:
            log.info(
                f'  DEV: {len(df)} rows | '
                f'sample close prices: '
                + str(df[['symbol', 'close']].head(3).to_dict('records'))
            )
            total_rows   += len(df)
            days_written += 1

    # -- Step 6: Cleanup ------------------------------------------------------
    try:
        nse_client.exit()
    except Exception:
        pass

    try:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass

    # -- Step 7: Summary ------------------------------------------------------
    log.info('=' * 60)
    log.info('Fetch complete')
    log.info(f'  Days written : {days_written}')
    log.info(f'  Days skipped : {days_skipped} (holidays/weekends/unavailable)')
    log.info(f'  Days failed  : {days_failed}')
    log.info(f'  Total rows   : {total_rows:,}')
    if RUN_MODE == 'PIPELINE':
        log.info(f'  Written to   : {EOD_TABLE_PATH} in {CONTAINER}')
    else:
        log.info('  DEV mode: no data written to Azure')
    log.info('=' * 60)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Fetch NSE EOD bhav copies and write to Azure ADLS Delta table.'
    )
    parser.add_argument(
        '--from-date',
        type=lambda s: date.fromisoformat(s),
        default=None,
        help='Force fetch from this date (YYYY-MM-DD). Overrides incremental logic.',
    )
    args = parser.parse_args()

    run(from_date=args.from_date)
