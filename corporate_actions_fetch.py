"""
corporate_actions_fetch.py
===========================
Standalone NSE corporate actions fetcher — filtered to Bonus and Split only.

Fetches corporate action records from NSE, keeps only EQ-series Bonus and
Face Value Split actions (per project decision — Rights, mergers/demergers,
dividends, buybacks, interest, etc. are explicitly out of scope), and
writes them to Azure ADLS Gen2 as a Delta table.

FILTERING ONLY. NO RATIO PARSING.
This script keeps/discards rows based on the 'subject' text (Bonus / Face
Value Split), but does not parse that text into numeric ratios — the raw
'subject' string is stored as-is. Extracting ratios into structured columns
is a separate, later step.

WHY MONTH-BY-MONTH (not a single wide call)
--------------------------------------------
Empirically tested (test_corporate_actions_range.py): a date range wider
than about a month silently drops earlier data with no error. Single-month
requests are the only range size confirmed reliable.

RUN MODES
---------
  DEV      : Fetches last 3 months but does NOT write to Azure. Prints to console.
  PIPELINE : Fetches incrementally from last Azure exDate to today, writes
             to Azure. No local file export.

AZURE STORAGE LAYOUT
---------------------
  Container  : momentum-data
  Delta table: raw/corporate_actions/
  Upsert key : (symbol, exDate, subject)
"""

# =============================================================================
# SECTION 1 — IMPORTS & CONFIGURATION
# =============================================================================

import os
import sys
import logging
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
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

RUN_MODE = os.environ.get('RUN_MODE', 'DEV').upper()

KEY_VAULT_URL = os.environ['KEY_VAULT_URL']
STORAGE_ACCOUNT = os.environ['STORAGE_ACCOUNT']
CONTAINER     = 'momentum-data'
CA_TABLE_PATH = 'raw/corporate_actions'

# Matches eod_fetch.py's EOD_HISTORY_START_DATE — no point fetching
# corporate actions for dates we have no price data to adjust anyway.
CA_HISTORY_START_DATE = date(2024, 1, 2)
DEV_LOOKBACK_DAYS = 90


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
    return f'abfss://{CONTAINER}@{account_name}.dfs.core.windows.net/{CA_TABLE_PATH}'


def _storage_opts(account_name: str, account_key: str) -> dict:
    return {'account_name': account_name, 'bearer_token': account_key}   # holds the access token, not a key


def get_max_exdate_in_azure(account_name: str, account_key: str) -> date | None:
    """None only if table doesn't exist yet. Any other error propagates."""
    try:
        dt     = DeltaTable(_adls_uri(account_name), storage_options=_storage_opts(account_name, account_key))
        df_max = dt.to_pandas(columns=['exDate'])
        result = pd.to_datetime(df_max['exDate']).max().date()
        log.info(f'Azure raw/corporate_actions/ last exDate: {result}')
        return result
    except TableNotFoundError:
        log.info('Azure raw/corporate_actions/ table does not exist yet — full load will run')
        return None


def upsert_to_azure(df: pd.DataFrame, account_name: str, account_key: str) -> None:
    """Merge on (symbol, exDate, subject) — idempotent, re-runs never duplicate."""
    uri  = _adls_uri(account_name)
    opts = _storage_opts(account_name, account_key)
    try:
        dt = DeltaTable(uri, storage_options=opts)
        (
            dt.merge(
                source=df,
                predicate=(
                    'target.symbol = source.symbol AND '
                    'target.exDate = source.exDate AND '
                    'target.subject = source.subject'
                ),
                source_alias='source',
                target_alias='target',
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        log.info(f'  Azure merge OK: {len(df)} rows')
    except TableNotFoundError:
        write_deltalake(uri, df, mode='error', storage_options=opts)
        log.info(f'  Azure write OK (table created): {len(df)} rows')


# =============================================================================
# SECTION 4 — NSE ACTIONS FETCH (one calendar month per call, filtered)
# =============================================================================

def fetch_month(nse_client: NSE, month_start: date, month_end: date) -> pd.DataFrame:
    """Fetch corporate actions for one month, filtered to EQ + Bonus/Split only."""
    try:
        raw = nse_client.actions(
            from_date=datetime(month_start.year, month_start.month, month_start.day),
            to_date=datetime(month_end.year, month_end.month, month_end.day),
        )
    except Exception as e:
        log.warning(f'  {month_start} to {month_end}: fetch failed — {e}')
        return pd.DataFrame()

    df = pd.DataFrame(raw)
    if df.empty:
        return df

    # exDate string -> real date, needed as the incremental/merge key.
    df['exDate'] = pd.to_datetime(df['exDate'], format='%d-%b-%Y', errors='coerce').dt.date
    df = df.dropna(subset=['exDate'])

    # Filter to EQ series + Bonus/Split actions only, per project decision.
    # Rights, mergers/demergers, dividends, buybacks, interest, etc. are
    # explicitly out of scope. This is a FILTER (keep/discard rows) — the
    # 'subject' text itself is stored as-is, with no ratio extraction.
    df = df[df['series'] == 'EQ']
    subject  = df['subject'].astype(str).str.strip()
    is_bonus = subject.str.lower().str.startswith('bonus')
    is_split = subject.str.lower().str.contains('face value split', na=False)
    df = df[is_bonus | is_split]

    # deltalake can't infer a schema for an all-null object column
    # (e.g. caBroadcastDate is None in every NSE record seen so far).
    # Casting to pandas 'string' dtype avoids ambiguous null-type inference.
    for col in df.columns:
        if col != 'exDate':
            df[col] = df[col].astype('string')

    return df


# =============================================================================
# SECTION 5 — MONTH RANGE ITERATION
# =============================================================================

def months_between(start: date, end: date) -> list[tuple[date, date]]:
    ranges = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        next_month = date(cursor.year + 1, 1, 1) if cursor.month == 12 else date(cursor.year, cursor.month + 1, 1)
        month_end   = min(next_month - timedelta(days=1), end)
        month_start = max(cursor, start)
        ranges.append((month_start, month_end))
        cursor = next_month
    return ranges


# =============================================================================
# SECTION 6 — MAIN ORCHESTRATOR
# =============================================================================

def run() -> None:
    today = date.today()
    log.info('=' * 60)
    log.info('NSE Corporate Actions Fetch — filtered to Bonus/Split only')
    log.info(f'Mode  : {RUN_MODE}')
    log.info('=' * 60)

    account_name = account_key = None
    if RUN_MODE == 'PIPELINE':
        account_name, account_key = get_azure_credentials()
        max_stored = get_max_exdate_in_azure(account_name, account_key)
        start_date = (max_stored + timedelta(days=1)) if max_stored else CA_HISTORY_START_DATE
    else:
        start_date = today - timedelta(days=DEV_LOOKBACK_DAYS)

    log.info(f'Start date: {start_date}')
    if start_date > today:
        log.info('Already up to date. Nothing to fetch.')
        return

    ranges = months_between(start_date, today)
    log.info(f'Months to fetch: {len(ranges)} ({ranges[0][0]} to {ranges[-1][1]})')

    tmp_dir = Path(tempfile.mkdtemp(prefix='nse_ca_'))
    try:
        nse_client = NSE(tmp_dir, use_http2=True)
    except Exception as e:
        log.error(f'Failed to initialise NSE client: {e}')
        sys.exit(1)

    total_rows = 0
    for month_start, month_end in ranges:
        log.info(f'Fetching {month_start} to {month_end}...')
        df = fetch_month(nse_client, month_start, month_end)
        if df.empty:
            continue
        log.info(f'  {len(df)} filtered actions')
        total_rows += len(df)
        if RUN_MODE == 'PIPELINE':
            upsert_to_azure(df, account_name, account_key)
        else:
            print(df.to_string(index=False))

    try:
        nse_client.exit()
    except Exception:
        pass
    try:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass

    log.info(f'Total filtered rows this run: {total_rows}')
    log.info('Fetch complete.')


if __name__ == '__main__':
    run()