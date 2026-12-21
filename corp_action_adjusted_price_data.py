"""
corp_action_adjusted_price_data.py
====================================
Standalone corporate-action price adjustment for the momentum pipeline.

Reads the two existing raw Delta tables (raw/eod, raw/corporate_actions),
parses Bonus/Split 'subject' text into numeric ratios, computes a backward
(cumulative) price-adjustment factor per symbol, and applies it to the full
EOD price history. Writes two outputs to Azure — the adjusted price table
that momentum_pipeline.ipynb will read going forward, and an exceptions
table summarising any subject text that could not be parsed.

WHY FULL RECOMPUTE / FULL OVERWRITE (not incremental)
------------------------------------------------------
Backward-adjustment is retroactive: a new Bonus/Split action changes the
adjustment factor for a symbol's ENTIRE price history, not just future
dates. There is no valid way to "append just the new dates" the way
eod_fetch.py does. So every run recomputes the adjusted price table for
every symbol over its full date range, and overwrites both output tables
completely. At current data volumes (tens of thousands of EOD rows, a few
hundred corporate action rows) this is trivial — not a scale concern.

PARSING SCOPE
-------------
Only two subject patterns are parsed (matches the scope decision already
enforced by corporate_actions_fetch.py's Bonus/Split filter):
  - "Bonus X:Y"                                            -> factor = Y/(X+Y)
  - "Face Value Split (Sub-Division) - From Rs A/- Per     -> factor = B/A
     Share To Rs B/- Per Share"
"Scheme Of Arrangement - Bonus Ncrps X:1" rows are preference-share (not
equity) actions and are explicitly excluded, not treated as unparsed.
Anything else that doesn't match is logged to the exceptions table, grouped
by normalised pattern (numbers replaced with '#') rather than per-row, so a
single new NSE phrasing shows up as one exception entry with an occurrence
count, not N duplicate log lines.

RUN MODES
---------
  DEV      : Reads both raw tables from Azure and runs the full parse/join,
             but does NOT write outputs to Azure. Prints summary only.
  PIPELINE : Same read/parse/join, and writes both outputs to Azure.
NOTE: unlike eod_fetch.py / corporate_actions_fetch.py, DEV mode here still
needs Azure credentials — both inputs (raw/eod, raw/corporate_actions) only
exist in Azure, there is no external API call to fall back to in DEV mode.
Only the WRITE step is skipped in DEV.

AZURE STORAGE LAYOUT
---------------------
  Container         : momentum-data
  Inputs  (existing): raw/eod, raw/corporate_actions
  Outputs (new)     : enriched/corp_action_adjusted_price_data/prices
                       enriched/corp_action_adjusted_price_data/exceptions
  Both outputs       : full overwrite on every run (mode='overwrite')

ARCHITECTURE
------------
  Section 1  - Imports & configuration
  Section 2  - Azure credentials (Key Vault) — same as existing scripts
  Section 3  - Azure Delta helpers (generic read / overwrite-write)
  Section 4  - Subject parsing (Bonus / Split / NCRPS exclusion / unparsed)
  Section 5  - Exceptions table (pattern-level grouping)
  Section 6  - Cumulative adjustment factor + join onto EOD prices
  Section 7  - Main orchestrator
"""

# =============================================================================
# SECTION 1 — IMPORTS & CONFIGURATION
# =============================================================================

import os
import re
import logging

import pandas as pd
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient
from deltalake import DeltaTable, write_deltalake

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

EOD_TABLE_PATH        = 'raw/eod'
CA_TABLE_PATH         = 'raw/corporate_actions'
PRICES_TABLE_PATH     = 'enriched/corp_action_adjusted_price_data/prices'
EXCEPTIONS_TABLE_PATH = 'enriched/corp_action_adjusted_price_data/exceptions'

# "Bonus X:Y" -> X new shares issued for every Y held.
BONUS_PATTERN = re.compile(r'^Bonus\s+(\d+)\s*:\s*(\d+)$', re.IGNORECASE)

# "Face Value Split (Sub-Division) - From Rs A/- Per Share To Re B/- Per Share"
# R(?:s|e) covers both "Rs" (rupees) and "Re" (one rupee) NSE spellings.
SPLIT_PATTERN = re.compile(
    r'^Face Value Split \(Sub-Division\) - From R(?:s|e)\.?\s*([\d.]+)/-\s*'
    r'Per Share To R(?:s|e)\.?\s*([\d.]+)/-\s*Per Share$',
    re.IGNORECASE,
)

# Used to group unparsed/excluded subject strings into patterns for the
# exceptions table: replaces every number with '#' so e.g. "Bonus Ncrps 3:1"
# and "Bonus Ncrps 46:1" collapse into one template.
PATTERN_NORMALIZE = re.compile(r'\d+(\.\d+)?')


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

def _adls_uri(table_path: str, account_name: str) -> str:
    return f'abfss://{CONTAINER}@{account_name}.dfs.core.windows.net/{table_path}'


def _storage_opts(account_name: str, account_key: str) -> dict:
    return {'account_name': account_name, 'bearer_token': account_key}   # holds the access token, not a key


def read_delta_table(table_path: str, account_name: str, account_key: str) -> pd.DataFrame:
    """Read an existing Delta table in full. Lets TableNotFoundError propagate —
    both raw/eod and raw/corporate_actions must already exist; a missing input
    table is a real failure, not something to silently work around."""
    uri = _adls_uri(table_path, account_name)
    dt  = DeltaTable(uri, storage_options=_storage_opts(account_name, account_key))
    return dt.to_pandas()


def overwrite_delta_table(
    df: pd.DataFrame,
    table_path: str,
    account_name: str,
    account_key: str,
    partition_by: list[str] | None = None,
) -> None:
    """Full overwrite of a Delta table (creates it on first run)."""
    uri = _adls_uri(table_path, account_name)
    write_deltalake(
        uri,
        df,
        mode='overwrite',
        schema_mode='overwrite',
        partition_by=partition_by,
        storage_options=_storage_opts(account_name, account_key),
    )
    log.info(f'  Azure overwrite OK: {len(df)} rows -> {table_path}')


# =============================================================================
# SECTION 4 — SUBJECT PARSING
# =============================================================================

def parse_action_row(subject: str) -> tuple[str, float | None]:
    """
    Classify one corporate-action subject string.

    Returns:
        (category, factor)
        category : 'bonus' | 'split' | 'excluded_ncrps' | 'unparsed'
        factor   : adjustment multiplier (<=1, applied to prices strictly
                   before exDate), or None for ncrps/unparsed rows.
    """
    text = str(subject).strip()

    # NCRPS = Non-Convertible Redeemable Preference Shares — a different
    # instrument from the equity we hold price data for. Checked before the
    # bonus/split regexes so it's never miscounted as "unparsed".
    if 'ncrps' in text.lower():
        return 'excluded_ncrps', None

    m = BONUS_PATTERN.match(text)
    if m:
        new_shares, held_shares = int(m.group(1)), int(m.group(2))
        factor = held_shares / (new_shares + held_shares)
        return 'bonus', factor

    m = SPLIT_PATTERN.match(text)
    if m:
        old_face_value, new_face_value = float(m.group(1)), float(m.group(2))
        factor = new_face_value / old_face_value
        return 'split', factor

    return 'unparsed', None


def parse_actions(ca_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits raw corporate action rows into:
      parsed  : [symbol, exDate, factor, category] — bonus/split rows only,
                ready to feed into the adjustment-factor calculation.
      flagged : [symbol, exDate, subject, category] — excluded_ncrps and
                unparsed rows, feeding the exceptions table.
    """
    parsed_rows  = []
    flagged_rows = []

    for _, row in ca_df.iterrows():
        category, factor = parse_action_row(row['subject'])
        if category in ('bonus', 'split'):
            parsed_rows.append({
                'symbol': row['symbol'],
                'exDate': row['exDate'],
                'factor': factor,
                'category': category,
            })
        else:
            flagged_rows.append({
                'symbol': row['symbol'],
                'exDate': row['exDate'],
                'subject': row['subject'],
                'category': category,
            })

    parsed  = pd.DataFrame(parsed_rows,  columns=['symbol', 'exDate', 'factor', 'category'])
    flagged = pd.DataFrame(flagged_rows, columns=['symbol', 'exDate', 'subject', 'category'])
    return parsed, flagged


# =============================================================================
# SECTION 5 — EXCEPTIONS TABLE (pattern-level grouping)
# =============================================================================

def normalize_pattern(subject: str) -> str:
    """Replace every number in a subject string with '#' so structurally
    similar strings (e.g. 'Bonus Ncrps 3:1' and 'Bonus Ncrps 46:1') collapse
    into one pattern template."""
    return PATTERN_NORMALIZE.sub('#', str(subject).strip())


_EXCEPTIONS_COLUMNS = [
    'category', 'pattern_template', 'example_subject', 'occurrence_count',
    'example_symbols', 'exdate_min', 'exdate_max', 'run_timestamp',
]


def build_exceptions_table(flagged: pd.DataFrame, run_ts: pd.Timestamp) -> pd.DataFrame:
    """
    Groups excluded_ncrps/unparsed rows by (category, normalised pattern) —
    one row per DISTINCT PATTERN, not per raw row, so this scales as history
    grows: a new NSE phrasing shows up as one row with an occurrence_count,
    not N duplicate log lines.
    """
    if flagged.empty:
        empty = pd.DataFrame(columns=_EXCEPTIONS_COLUMNS)
        empty['occurrence_count'] = empty['occurrence_count'].astype('int64')
        for col in ['category', 'pattern_template', 'example_subject', 'example_symbols']:
            empty[col] = empty[col].astype('string')
        empty['exdate_min']    = pd.to_datetime(empty['exdate_min'])
        empty['exdate_max']    = pd.to_datetime(empty['exdate_max'])
        empty['run_timestamp'] = pd.to_datetime(empty['run_timestamp'])
        return empty

    flagged = flagged.copy()
    flagged['pattern_template'] = flagged['subject'].map(normalize_pattern)

    records = []
    for (category, template), group in flagged.groupby(['category', 'pattern_template']):
        symbols = sorted(group['symbol'].unique())
        shown_symbols = symbols[:5]
        example_symbols = ';'.join(shown_symbols) + ('; ...' if len(symbols) > 5 else '')
        records.append({
            'category'         : category,
            'pattern_template' : template,
            'example_subject'  : group['subject'].iloc[0],
            'occurrence_count' : len(group),
            'example_symbols'  : example_symbols,
            'exdate_min'       : pd.to_datetime(group['exDate']).min(),
            'exdate_max'       : pd.to_datetime(group['exDate']).max(),
            'run_timestamp'    : run_ts,
        })

    return (
        pd.DataFrame(records, columns=_EXCEPTIONS_COLUMNS)
        .sort_values('occurrence_count', ascending=False)
        .reset_index(drop=True)
    )


# =============================================================================
# SECTION 6 — CUMULATIVE ADJUSTMENT FACTOR + JOIN ONTO EOD PRICES
# =============================================================================

def compute_cumulative_factors(parsed: pd.DataFrame) -> pd.DataFrame:
    """
    Input: one row per (symbol, exDate) with a single combined 'factor'
    (multiple same-day actions for one symbol must already be multiplied
    together before calling this — see run()).

    Output: [symbol, exDate, cum_factor] where cum_factor is the product of
    that action's factor and every LATER action's factor for the same
    symbol. This is the multiplier applied to raw prices strictly BEFORE
    exDate (standard backward/back-adjustment).
    """
    df = parsed.sort_values(['symbol', 'exDate']).reset_index(drop=True)
    # Reverse within each symbol group, cumulative-product forward, reverse back
    # -> gives the suffix product (this exDate's factor * all later factors).
    df['cum_factor'] = df[::-1].groupby('symbol')['factor'].cumprod()[::-1]
    return df[['symbol', 'exDate', 'cum_factor']]


def apply_adjustment(eod_df: pd.DataFrame, factor_table: pd.DataFrame) -> pd.DataFrame:
    """
    For every (symbol, date) row in eod_df, finds cum_factor = the product
    of factors for all of that symbol's actions with exDate > date (i.e.
    the first action strictly in the future), defaulting to 1.0 for symbols
    with no actions, or for dates on/after the last action.

    Adds cum_adj_factor plus adj_open/adj_high/adj_low/adj_close alongside
    the raw columns — raw prices are never overwritten.
    """
    eod_df = eod_df.copy()
    eod_df['date'] = pd.to_datetime(eod_df['date'])
    eod_df = eod_df.sort_values(['symbol', 'date']).reset_index(drop=True)

    factor_table = factor_table.copy()
    factor_table['exDate'] = pd.to_datetime(factor_table['exDate'])
    factor_table = factor_table.sort_values(['symbol', 'exDate']).reset_index(drop=True)

    adjusted_parts = []
    for symbol, eod_group in eod_df.groupby('symbol', sort=False):
        eod_group = eod_group.sort_values('date').copy()
        actions = factor_table[factor_table['symbol'] == symbol]

        if actions.empty:
            eod_group['cum_adj_factor'] = 1.0
        else:
            merged = pd.merge_asof(
                eod_group,
                actions[['exDate', 'cum_factor']].rename(columns={'exDate': 'date'}),
                on='date',
                direction='forward',
                allow_exact_matches=False,
            )
            merged['cum_factor'] = merged['cum_factor'].fillna(1.0)
            eod_group = merged.rename(columns={'cum_factor': 'cum_adj_factor'})

        adjusted_parts.append(eod_group)

    result = pd.concat(adjusted_parts, ignore_index=True)
    result['date'] = result['date'].dt.date  # match raw/eod's date type for partitioning

    for col in ['open', 'high', 'low', 'close']:
        if col in result.columns:
            result[f'adj_{col}'] = result[col] * result['cum_adj_factor']

    return result


# =============================================================================
# SECTION 7 — MAIN ORCHESTRATOR
# =============================================================================

def run() -> None:
    run_ts = pd.Timestamp.now()

    log.info('=' * 60)
    log.info('Corporate Action Price Adjustment')
    log.info(f'Mode  : {RUN_MODE}')
    log.info('=' * 60)

    # Both inputs live only in Azure — needed in DEV mode too, unlike the
    # fetch scripts (which only need Azure creds when actually writing).
    account_name, account_key = get_azure_credentials()

    log.info(f'Reading {CA_TABLE_PATH} ...')
    ca_df = read_delta_table(CA_TABLE_PATH, account_name, account_key)
    log.info(f'  {len(ca_df)} corporate action rows read')

    log.info(f'Reading {EOD_TABLE_PATH} ...')
    eod_df = read_delta_table(EOD_TABLE_PATH, account_name, account_key)
    log.info(f'  {len(eod_df):,} EOD price rows read')

    # -- Parse ------------------------------------------------------------
    parsed, flagged = parse_actions(ca_df)
    n_bonus    = int((parsed['category'] == 'bonus').sum())
    n_split    = int((parsed['category'] == 'split').sum())
    n_ncrps    = int((flagged['category'] == 'excluded_ncrps').sum())
    n_unparsed = int((flagged['category'] == 'unparsed').sum())

    log.info(f'  Parsed   : {n_bonus} bonus, {n_split} split')
    log.info(f'  Excluded : {n_ncrps} NCRPS (preference shares, not equity)')
    log.info(f'  Unparsed : {n_unparsed} (new/unrecognised subject phrasing)')

    # -- Exceptions (pattern-grouped) ------------------------------------------
    exceptions_df = build_exceptions_table(flagged, run_ts)
    if len(exceptions_df) > 0:
        log.warning(f'  {len(exceptions_df)} distinct exception pattern(s):')
        for _, r in exceptions_df.iterrows():
            log.warning(
                f"    [{r['category']}] {r['pattern_template']}  "
                f"(x{r['occurrence_count']})  e.g. \"{r['example_subject']}\""
            )

    # -- Combine same-day multi-action rows, then compute cumulative factors --
    combined = (
        parsed.groupby(['symbol', 'exDate'], as_index=False)
              .agg(factor=('factor', 'prod'))
    )
    factor_table = compute_cumulative_factors(combined)

    # -- Data-quality note: actions with no matching EOD symbol at all ---------
    eod_symbols     = set(eod_df['symbol'].unique())
    action_symbols  = set(combined['symbol'].unique())
    orphan_symbols  = sorted(action_symbols - eod_symbols)
    if orphan_symbols:
        log.warning(
            f'  {len(orphan_symbols)} symbol(s) have Bonus/Split actions but no '
            f'EOD price data — e.g. {orphan_symbols[:5]}'
        )

    # -- Join / apply -----------------------------------------------------------
    adjusted_df = apply_adjustment(eod_df, factor_table)
    n_symbols_adjusted = int(factor_table['symbol'].nunique())
    log.info(f'  Cumulative adjustment factors computed for {n_symbols_adjusted} symbols')

    # -- Write --------------------------------------------------------------
    if RUN_MODE == 'PIPELINE':
        overwrite_delta_table(
            adjusted_df, PRICES_TABLE_PATH, account_name, account_key,
            partition_by=['date'],
        )
        overwrite_delta_table(
            exceptions_df, EXCEPTIONS_TABLE_PATH, account_name, account_key,
        )
    else:
        log.info('DEV mode: no data written to Azure')
        log.info(f'  Adjusted price rows (not written): {len(adjusted_df):,}')
        log.info(f'  Exception rows (not written)      : {len(exceptions_df)}')

    # -- Summary --------------------------------------------------------------
    log.info('=' * 60)
    log.info('Adjustment complete')
    log.info(f'  CA rows processed     : {len(ca_df)}')
    log.info(f'  Bonus / Split parsed  : {n_bonus} / {n_split}')
    log.info(f'  Excluded (NCRPS)      : {n_ncrps}')
    log.info(f'  Unparsed              : {n_unparsed}')
    log.info(f'  Exception patterns    : {len(exceptions_df)}')
    log.info(f'  EOD rows adjusted     : {len(adjusted_df):,}')
    log.info(f'  Symbols with actions  : {n_symbols_adjusted}')
    if orphan_symbols:
        log.info(f'  Orphan action symbols : {len(orphan_symbols)} (no EOD data)')
    if RUN_MODE == 'PIPELINE':
        log.info(f'  Written to            : {PRICES_TABLE_PATH}, {EXCEPTIONS_TABLE_PATH} in {CONTAINER}')
    log.info('=' * 60)


if __name__ == '__main__':
    run()
