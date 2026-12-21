"""
run_all.py   (Orchestrator, step A6)
====================================
Runs the whole daily chain, in order, exactly as the Azure job will:

  1. eod_fetch.py                        NSE prices          -> raw/eod
  2. corporate_actions_fetch.py          NSE corp actions    -> raw/corporate_actions
  3. corp_action_adjusted_price_data.py  adjusted prices     -> enriched/.../prices
     -- freshness check: is there a trading day newer than the last report? --
  4. momentum_pipeline.py                Strategy C (and A/B) -> enriched/strategy_*
  5. regime_check_daily.py               M1 / M2 / YES-NO    -> enriched/regime_daily
  6. generate_report.py                  PDF -> ADLS + email

Behaviour
  - Each script runs UNCHANGED as its own process, with RUN_MODE=PIPELINE.
  - Stops at the first failing stage and emails a "RUN FAILED" notice with the
    stage name and the last lines of its log.
  - If no new trading day arrived (holiday / NSE late), stops after stage 3 and
    emails a short "no new data" notice.
  - Full log of every stage: results/logs/run_<timestamp>.log (and stdout, which
    Azure sends to Log Analytics).
  - Exit code 0 = report sent or no-new-data notice sent; 1 = failure.

Run from momentum_v2/:   python run_all.py
(Always runs in PIPELINE mode -- it is the production entry point.)
"""

import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IST  = timezone(timedelta(hours=5, minutes=30))

STAGES = [   # (name, script, timeout in minutes)
    ('Fetch prices',            'eod_fetch.py',                       30),
    ('Fetch corporate actions', 'corporate_actions_fetch.py',         15),
    ('Adjust prices',           'corp_action_adjusted_price_data.py', 30),
    ('Strategy signals',        'momentum_pipeline.py',               30),
    ('Regime check',            'regime_check_daily.py',              15),
    ('Report and email',        'generate_report.py',                 15),
]
FRESHNESS_AFTER = 'Adjust prices'
TAIL_LINES      = 60

os.environ['RUN_MODE'] = 'PIPELINE'          # before importing project modules
sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / 'results' / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / f'run_{datetime.now(IST):%Y-%m-%d_%H%M}.log'
_log_fh = open(LOG_PATH, 'a', encoding='utf-8')


def log(msg: str) -> None:
    line = f'{datetime.now(IST):%H:%M:%S}  [run_all]  {msg}'
    print(line, flush=True)
    _log_fh.write(line + '\n')
    _log_fh.flush()


def run_stage(name: str, script: str, timeout_min: int) -> tuple:
    """Run one script as a child process, streaming its output. Returns (ok, tail)."""
    log(f'--- START  {name}  ({script})')
    tail = deque(maxlen=TAIL_LINES)
    t0 = time.time()
    env = dict(os.environ, RUN_MODE='PIPELINE', PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    proc = subprocess.Popen([sys.executable, str(ROOT / script)], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace')
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
            _log_fh.write(line)
            tail.append(line.rstrip('\n'))
            if time.time() - t0 > timeout_min * 60:
                proc.kill()
                tail.append(f'*** TIMEOUT after {timeout_min} min -- stage killed ***')
                break
        proc.wait()
    finally:
        _log_fh.flush()
    ok = proc.returncode == 0 and not (tail and tail[-1].startswith('*** TIMEOUT'))
    log(f'--- {"OK   " if ok else "FAIL "}  {name}  (exit {proc.returncode}, {time.time() - t0:,.0f}s)')
    return ok, list(tail)


def is_new_trading_day() -> tuple:
    """Latest adjusted-price date vs latest date already in regime_daily."""
    import momentum_pipeline as mp
    import regime_check_daily as rcd
    import pandas as pd
    from deltalake import DeltaTable
    from deltalake.exceptions import TableNotFoundError
    mp.ACCOUNT_NAME, mp.ACCOUNT_KEY = mp.get_azure_credentials()
    latest_price = mp.get_latest_available_date()
    try:
        dt = DeltaTable(mp.adls_uri(rcd.REGIME_TABLE_PATH), storage_options=mp.storage_opts())
        last_regime = pd.to_datetime(dt.to_pandas(columns=['date'])['date']).max().date()
    except TableNotFoundError:
        last_regime = None
    return (last_regime is None or latest_price > last_regime), latest_price, last_regime


def notify(subject: str, body: str) -> None:
    """Plain-text notice through the report's single email function."""
    try:
        import generate_report as gr
        from xml.sax.saxutils import escape
        full = f'{body}\n\nLog file: {LOG_PATH.name}\n\n{gr.DISCLAIMER}'
        gr.send_email(subject, full, '<pre>' + escape(full) + '</pre>', attachment=None)
        log(f'Notice emailed: {subject}')
    except Exception as e:
        log(f'!! Could not send notice email ({type(e).__name__}: {e})')


def main() -> int:
    start = datetime.now(IST)
    log('=' * 60)
    log(f'Daily run started {start:%d %b %Y %H:%M} IST  |  log: {LOG_PATH}')
    log('=' * 60)

    for name, script, timeout_min in STAGES:
        ok, tail = run_stage(name, script, timeout_min)
        if not ok:
            notify(f'Momentum run FAILED at "{name}" ({start:%d %b %Y})',
                   f'The daily run stopped at stage "{name}" ({script}).\n'
                   f'Later stages did not run, so no report was produced today.\n\n'
                   f'Last {len(tail)} log lines:\n' + '\n'.join(tail))
            return 1

        if name == FRESHNESS_AFTER:
            try:
                fresh, latest, last = is_new_trading_day()
            except Exception as e:
                notify(f'Momentum run FAILED at "freshness check" ({start:%d %b %Y})',
                       f'Could not compare data dates: {type(e).__name__}: {e}')
                return 1
            log(f'Freshness: latest price date {latest}, last report date {last} -> '
                f'{"NEW DATA" if fresh else "no new data"}')
            if not fresh:
                notify(f'Momentum: no new market data ({start:%d %b %Y})',
                       f'No trading day newer than {last} was found (latest price data: {latest}).\n'
                       f'Likely an NSE holiday, or NSE had not published the day\'s data yet.\n'
                       f'No report today. The regime signal from {last} still stands.')
                return 0

    log(f'Daily run complete in {(datetime.now(IST) - start).seconds // 60} min.')
    return 0


if __name__ == '__main__':
    code = main()
    _log_fh.close()
    sys.exit(code)
