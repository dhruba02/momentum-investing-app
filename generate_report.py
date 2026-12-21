"""
generate_report.py   (Stage 5 -- Report, step A5)
=================================================
Builds the daily Momentum Regime Report (PDF) and delivers it.

READS  (Azure):  enriched/regime_daily   (M1, M2, signal, Top 10 per day)
                 enriched/strategy_c     (Top 30 detail per day)
                 Key Vault secret 'anthropic-api-key'
WRITES:          results/reports/momentum_report_<date>.pdf   (local copy, always)
                 PIPELINE mode only:
                   - ADLS  momentum-data/reports/momentum_report_<date>.pdf
                   - email to RECIPIENT via Azure Communication Services

Numbers come ONLY from the tables. Claude (API) writes a short plain-language
commentary from those numbers; it is told not to give buy/sell advice. If the
Claude call fails, the report is still produced with a note in its place.
Definitions are fixed text built from the code's own parameters, so they stay
accurate if a parameter changes.

Email sending lives in ONE function (send_email) so the channel can be swapped
later (ACS Email retires 30-Sep-2028) without touching anything else.

Authentication: DefaultAzureCredential -- on the laptop it uses the
service principal env vars; in Azure it will use the job's managed identity.

Strategy A and B are never imported, referenced, or touched.

Run from momentum_v2/ (after regime_check_daily.py):
  python generate_report.py            (DEV: builds the PDF locally only)
  set RUN_MODE=PIPELINE  then  python generate_report.py   (also upload + email)
"""

import base64
import json
import logging
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
from deltalake import DeltaTable                                   # noqa: E402
from reportlab.lib import colors                                   # noqa: E402
from reportlab.lib.enums import TA_CENTER                          # noqa: E402
from reportlab.lib.pagesizes import A4                             # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm                                 # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph,    # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import momentum_pipeline as mp                                     # noqa: E402
import regime_check_daily as rcd                                   # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)-8s  %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)
logging.getLogger('azure').setLevel(logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ACS_ENDPOINT   = os.environ['ACS_ENDPOINT']
SENDER_ADDRESS = os.environ['SENDER_ADDRESS']
RECIPIENT      = os.environ['RECIPIENT']
CLAUDE_MODEL   = 'claude-sonnet-5'
CLAUDE_SECRET  = 'anthropic-api-key'
REPORTS_DIR    = 'reports'                     # folder inside the ADLS container
LOCAL_DIR      = ROOT / 'results' / 'reports'
CHART_DAYS     = 60                            # trading days shown in charts / strip
GRID_DAYS      = 10                            # trading days in the Top 10 grid
HOLD_DAYS      = 30                            # calendar-day hold (Path 1 routine)
IST            = timezone(timedelta(hours=5, minutes=30))
CREATED_BY     = 'Created by Dhrubajyoti Das + AI'
DISCLAIMER     = ('This is an AI-assisted capital market investment tool build project, '
                  'not financial advice.')

# Colours (dataviz reference palette: text tokens, series-1, status good/critical)
C_TEXT, C_TEXT2, C_MUTED = '#0b0b0b', '#52514e', '#8a8984'
C_SERIES, C_GRID         = '#2a78d6', '#e4e3df'
C_YES, C_NO, C_NA        = '#0ca30c', '#d03b3b', '#c9c8c3'


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_regime() -> pd.DataFrame:
    dt = DeltaTable(mp.adls_uri(rcd.REGIME_TABLE_PATH), storage_options=mp.storage_opts())
    df = dt.to_pandas()
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values('date').reset_index(drop=True)


def load_strategy_c(dates: list) -> pd.DataFrame:
    dt = DeltaTable(mp.adls_uri(mp.SIGNALS_C_PATH), storage_options=mp.storage_opts())
    df = dt.to_pandas(columns=['signal_date', 'symbol', 'rank_c', 'ret_1m', 'ret_3m', 'ret_6m',
                               'consistency', 'volume_ratio', 'momentum_score_c'])
    df['signal_date'] = pd.to_datetime(df['signal_date'])
    return df[df['signal_date'].isin(dates)]


def current_streak(signals: pd.Series) -> tuple:
    last = signals.iloc[-1]
    n = 0
    for s in reversed(signals.tolist()):
        if s != last:
            break
        n += 1
    return last, n


def build_grid(sc: pd.DataFrame, grid_dates: list, today_top10: list) -> pd.DataFrame:
    top = sc[sc['rank_c'] <= rcd.TOP_K]
    ranks = top.pivot_table(index='symbol', columns='signal_date', values='rank_c', aggfunc='first')
    ranks = ranks.reindex(columns=grid_dates)
    ranks['days'] = ranks.notna().sum(axis=1)
    last_seen = ranks[grid_dates].notna().to_numpy()[:, ::-1].argmax(axis=1)   # 0 = seen today
    ranks['_last_seen'] = last_seen
    today = ranks.reindex(today_top10)
    others = ranks.drop(index=[s for s in today_top10 if s in ranks.index])
    others = others.sort_values(['_last_seen', 'days'], ascending=[True, False])
    return pd.concat([today, others]).drop(columns='_last_seen')


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _style_axes(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT2, labelsize=7.5)
    ax.grid(axis='y', color=C_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def line_chart(df: pd.DataFrame, col: str, threshold: float, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.1), dpi=200)
    ax.plot(df['date'], df[col], color=C_SERIES, linewidth=1.6)
    ax.axhline(threshold, color=C_TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(df['date'].iloc[0], threshold, f'  threshold {threshold:g}', color=C_TEXT2,
            fontsize=7, va='bottom')
    last = df.iloc[-1]
    ax.plot([last['date']], [last[col]], marker='o', markersize=4.5, color=C_SERIES)
    ax.annotate(f'{last[col]:.1f}', (last['date'], last[col]), xytext=(5, 0),
                textcoords='offset points', fontsize=7.5, color=C_TEXT, va='center')
    ax.set_ylabel(ylabel, fontsize=7.5, color=C_TEXT2)
    _style_axes(ax)
    fig.autofmt_xdate(rotation=0, ha='center')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def signal_strip(df: pd.DataFrame, path: Path) -> None:
    cmap = {'YES': C_YES, 'NO': C_NO, 'NA': C_NA}
    fig, ax = plt.subplots(figsize=(7.2, 0.95), dpi=200)
    x = np.arange(len(df))
    ax.bar(x, 1, width=0.82, color=[cmap.get(s, C_NA) for s in df['signal']])
    ax.set_yticks([])
    ticks = x[::10].tolist() + ([x[-1]] if x[-1] % 10 else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels([df['date'].iloc[i].strftime('%d %b') for i in ticks], fontsize=7, color=C_TEXT2)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(C_GRID)
    ax.set_xlim(-0.6, len(df) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[k]) for k in ('YES', 'NO', 'NA')]
    ax.legend(handles, ['YES', 'NO', 'n/a'], ncol=3, fontsize=7, frameon=False,
              loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1, handleheight=1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Claude commentary
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You write the short commentary section of a private daily report for one
retail investor in India who runs a rules-based momentum strategy (Strategy C Top 10,
deployed only when M1 > 0 AND M2 > 50%).

Rules:
- Use ONLY the numbers in the JSON you are given. Never invent figures, news or reasons
  for a stock's move. If something cannot be explained from the data, say so.
- Explain in plain English: today's signal and why; what changed versus recent days;
  the trend in M1 and M2; how far each metric is from its threshold; what would need
  to change for the signal to flip; notable churn in the Top 10.
- Do NOT recommend buying or selling anything and do not predict prices. Describe, don't advise.
- 150-230 words, 2-4 short paragraphs, no headings, no bullet lists, no markdown."""


def get_commentary(payload: dict) -> str:
    try:
        import anthropic
        from azure.identity import DefaultAzureCredential
        from azure.keyvault.secrets import SecretClient
        key = SecretClient(vault_url=mp.KEY_VAULT_URL,
                           credential=DefaultAzureCredential()).get_secret(CLAUDE_SECRET).value
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=800, system=SYSTEM_PROMPT,
            messages=[{'role': 'user', 'content': json.dumps(payload, default=str)}],
        )
        text = ''.join(b.text for b in msg.content if b.type == 'text').strip()
        log.info(f'Claude commentary OK ({msg.usage.input_tokens} in / {msg.usage.output_tokens} out tokens)')
        return text or 'Commentary unavailable today (empty response). All figures in this report are unaffected.'
    except Exception as e:                                        # report must still go out
        log.warning(f'Claude commentary failed: {type(e).__name__}: {e}')
        return f'Commentary unavailable today ({type(e).__name__}). All figures in this report are unaffected.'


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _styles():
    ss = getSampleStyleSheet()
    base = dict(fontName='Helvetica', textColor=colors.HexColor(C_TEXT))
    return {
        'title': ParagraphStyle('t', parent=ss['Title'], fontSize=17, leading=21, spaceAfter=2, **base),
        'sub':   ParagraphStyle('s', fontSize=9, leading=12, textColor=colors.HexColor(C_TEXT2), alignment=TA_CENTER),
        'h2':    ParagraphStyle('h2', fontName='Helvetica-Bold', fontSize=12, leading=15, spaceBefore=10,
                                spaceAfter=4, textColor=colors.HexColor(C_TEXT)),
        'body':  ParagraphStyle('b', fontSize=9, leading=12.5, spaceAfter=4, **base),
        'defn':  ParagraphStyle('d', fontSize=8.3, leading=11.3, spaceAfter=4, leftIndent=6,
                                textColor=colors.HexColor(C_TEXT2), borderPadding=(4, 4, 4, 6),
                                backColor=colors.HexColor('#f4f3ef')),
        'small': ParagraphStyle('sm', fontSize=7.5, leading=10, textColor=colors.HexColor(C_MUTED)),
        'cell':  ParagraphStyle('c', fontSize=7.5, leading=9, **base),
    }


def _table(data, col_widths, header_bg='#ecebe6', align_right_from=1, font=7.5):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ('FONT', (0, 0), (-1, -1), 'Helvetica', font),
        ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', font),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor(C_TEXT)),
        ('ALIGN', (align_right_from, 0), (-1, -1), 'RIGHT'),
        ('LINEBELOW', (0, 0), (-1, -1), 0.3, colors.HexColor(C_GRID)),
        ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    return t


def build_pdf(path: Path, ctx: dict, charts: dict) -> None:
    st = _styles()
    P = lambda text, style='body': Paragraph(text, st[style])       # noqa: E731
    today, sig = ctx['today'], ctx['today']['signal']
    w = [c for c in mp.MOMENTUM_C_WEIGHTS.values()]
    story = []

    # 1. Header + signal + gate rule
    story += [P('Momentum Regime Report', 'title'),
              P(CREATED_BY, 'sub'),
              P(f'Data as of {ctx["date_str"]} (NSE close)  |  Generated {ctx["run_ist"]} IST', 'sub'),
              Spacer(1, 8)]
    sig_colour = {'YES': C_YES, 'NO': C_NO}.get(sig, C_NA)
    sig_text = {'YES': 'YES - conditions met to deploy',
                'NO': 'NO - stay in cash',
                'NA': 'NOT AVAILABLE - insufficient data'}.get(sig, sig)
    box = Table([[Paragraph(f'<font size=20><b>{sig}</b></font>', ParagraphStyle('x', textColor=colors.white, alignment=TA_CENTER, leading=24)),
                  Paragraph(f'<b>Today\'s signal: {sig_text}</b><br/>'
                            f'M1 {today["m1_inflight_pct"]:+.2f}% (need &gt; {rcd.M1_THRESHOLD:g}) '
                            f'{"PASS" if today["m1_inflight_pct"] > rcd.M1_THRESHOLD else "FAIL"}  |  '
                            f'M2 {today["m2_breadth_pct"]:.1f}% (need &gt; {rcd.M2_THRESHOLD:g}) '
                            f'{"PASS" if today["m2_breadth_pct"] > rcd.M2_THRESHOLD else "FAIL"}<br/>'
                            f'Current run: {ctx["streak_sig"]} for {ctx["streak_n"]} trading day(s)', st['body'])]],
                colWidths=[32 * mm, 138 * mm])
    box.setStyle(TableStyle([('BACKGROUND', (0, 0), (0, 0), colors.HexColor(sig_colour)),
                             ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                             ('BOX', (0, 0), (-1, -1), 0.6, colors.HexColor(sig_colour)),
                             ('LEFTPADDING', (1, 0), (1, 0), 8)]))
    story += [box, Spacer(1, 5),
              P(f'<b>Gate rule.</b> Deploy only when <b>M1 &gt; {rcd.M1_THRESHOLD:g}</b> AND '
                f'<b>M2 &gt; {rcd.M2_THRESHOLD:g}%</b>; otherwise stay in cash. '
                f'<b>Routine:</b> when in cash, check this report daily; on YES, buy the Strategy C '
                f'Top {rcd.TOP_K} in equal weight at the <b>next trading day\'s close</b>; hold '
                f'<b>{HOLD_DAYS} calendar days</b> with no stops or targets; at exit, re-check the '
                f'signal that evening - reinvest if YES, otherwise cash.', 'defn')]

    # 2. M1
    story += [KeepTogether([
        P('M1 - In-flight P&amp;L of recent picks', 'h2'),
        P(f'<b>What it measures:</b> "Are recent picks working right now?" <b>How:</b> for each of the '
          f'Top {rcd.TOP_K} portfolios formed {rcd.INFLIGHT_MIN_AGE}-{rcd.INFLIGHT_MAX_AGE} trading days '
          f'ago (entered at the next day\'s close), take its average open return as of today; M1 is the '
          f'average across those portfolios (at least {rcd.M1_MIN_PORTFOLIOS} needed). '
          f'<b>Threshold {rcd.M1_THRESHOLD:g}:</b> above zero means recent momentum picks are, on '
          f'average, in profit.', 'defn'),
        P(f'Today: <b>{today["m1_inflight_pct"]:+.2f}%</b> across {int(today["m1_portfolios"])} portfolios.'),
        Image(str(charts['m1']), width=180 * mm, height=52.5 * mm)])]

    # 3. M2
    story += [KeepTogether([
        P('M2 - Market breadth', 'h2'),
        P(f'<b>What it measures:</b> "Is the rally broad or narrow?" <b>How:</b> the percentage of '
          f'non-ETF NSE stocks whose close is above their own {rcd.SMA_DAYS}-day simple moving average. '
          f'<b>Threshold {rcd.M2_THRESHOLD:g}%:</b> above it, most stocks are in uptrends, which in '
          f'backtests coincided with the favourable regimes for this strategy.', 'defn'),
        P(f'Today: <b>{today["m2_breadth_pct"]:.2f}%</b> of stocks above their {rcd.SMA_DAYS}-day average.'),
        Image(str(charts['m2']), width=180 * mm, height=52.5 * mm)])]

    # 4. Signal history
    yes_n = int((ctx['hist']['signal'] == 'YES').sum())
    story += [KeepTogether([
        P(f'Signal history - last {len(ctx["hist"])} trading days', 'h2'),
        P('Each bar is one trading day: green = YES (both conditions met), red = NO, grey = not '
          'available. Long unbroken runs suggest a stable regime; frequent flips suggest the signal '
          'is oscillating and a single YES deserves less trust.', 'defn'),
        Image(str(charts['strip']), width=180 * mm, height=23.75 * mm),
        P(f'YES on {yes_n} of the last {len(ctx["hist"])} days. Current run: <b>{ctx["streak_sig"]} '
          f'for {ctx["streak_n"]} day(s)</b>. Last change: {ctx["last_flip"]}.')])]

    # 5. Top 10
    story += [P(f'Strategy C - Top {rcd.TOP_K}', 'h2'),
              P(f'<b>Universe:</b> NSE equities using prices adjusted for bonuses and splits '
                f'(demergers, rights and mergers are not adjusted). A stock needs at least '
                f'{mp.MIN_TRADING_DAYS} trading days of data in the lookback window. '
                f'<b>Excluded:</b> ETFs per NSE\'s own ETF list, plus manual exclusions '
                f'({", ".join(sorted(mp.MANUAL_ETF_EXCLUSIONS))}).', 'defn'),
              P(f'<b>Selection steps:</b> (1) Volume gate - the last {mp.VOLUME_RECENT_MONTHS}-month average '
                f'volume must be at least {mp.VOLUME_RATIO_MIN:g}x the prior {mp.VOLUME_BASELINE_MONTHS}-month '
                f'average. (2) 1-, 3- and 6-month returns are each converted to cross-sectional Z-scores, '
                f'capped at +/-{mp.Z_WINSOR_LIMIT:g}, and blended {w[0]:.0%} / {w[1]:.0%} / {w[2]:.0%}. '
                f'(3) The top {mp.TOP_N} by that score are re-ranked by <b>consistency</b> = 3-month return '
                f'divided by the sum of absolute weekly moves over the same 3 months (1.0 = a perfectly '
                f'smooth climb). (4) The first {rcd.TOP_K} by consistency form the Top {rcd.TOP_K}.', 'defn')]

    d = ctx['detail']
    rows = [['Rank', 'Symbol', '1M %', '3M %', '6M %', 'Consistency', 'Vol ratio', 'New?']]
    for _, r in d.iterrows():
        rows.append([int(r['rank_c']), r['symbol'], f'{r["ret_1m"]*100:.1f}', f'{r["ret_3m"]*100:.1f}',
                     f'{r["ret_6m"]*100:.1f}', f'{r["consistency"]:.2f}', f'{r["volume_ratio"]:.2f}',
                     'NEW' if r['symbol'] in ctx['new_entries'] else ''])
    story += [P(f'<b>Today\'s Top {rcd.TOP_K}</b> ({ctx["date_str"]})'),
              _table(rows, [13*mm, 32*mm, 18*mm, 18*mm, 18*mm, 24*mm, 20*mm, 15*mm], align_right_from=2),
              P('Columns: 1M/3M/6M % = price return over 1/3/6 months; Consistency = smoothness of the '
                '3-month climb (higher is steadier); Vol ratio = recent 1-month volume / prior 6-month volume; '
                'NEW = not in the Top 10 on the previous trading day.', 'small'),
              Spacer(1, 6)]

    g = ctx['grid']
    gdates = ctx['grid_dates']
    head = ['Symbol'] + [dd.strftime('%d-%b') for dd in gdates] + ['Days']
    grows = [head]
    for sym, r in g.iterrows():
        grows.append([sym] + [('' if pd.isna(r[dd]) else str(int(r[dd]))) for dd in gdates] + [f'{int(r["days"])}/{len(gdates)}'])
    gt = _table(grows, [28*mm] + [13.2*mm]*len(gdates) + [14*mm], align_right_from=1, font=7)
    gt.setStyle(TableStyle([('ALIGN', (1, 0), (-1, -1), 'CENTER')]))
    story += [KeepTogether([
        P(f'<b>Top {rcd.TOP_K} over the last {len(gdates)} trading days</b> (cell = rank that day; blank = not in Top {rcd.TOP_K})'),
        gt,
        P(f'Rows: today\'s Top {rcd.TOP_K} first (in rank order), then recent drop-outs. Names present on '
          f'most days are stable leaders; names that appear and disappear indicate churn.', 'small')])]

    # 6. Commentary + 7. caveats
    block = [P('Commentary', 'h2')]
    for para in [p.strip() for p in ctx['commentary'].split('\n\n') if p.strip()]:
        block.append(P(escape(para).replace('\n', ' ')))
    block.append(P(f'Written by Claude ({CLAUDE_MODEL}) from the figures in this report only. '
                   'It describes; it does not advise.', 'small'))
    story.append(KeepTogether(block))
    story += [P('Caveats', 'h2'),
              P('Backtest evidence is thin: the M1 &amp; M2 routine produced only 8 positions (Dec 2024 - '
                'Sep 2026), one of which made more than half the profit, and the rule was chosen after '
                'seeing the data. Trading costs are about 0.9% per 30-day cycle. M2 is slow to signal '
                're-entry after a bad regime (it missed the Mar-2026 rebound). Price adjustments cover '
                'bonus/split only. Over the full history this strategy is not a steady monthly income source.',
                'defn'),
              Spacer(1, 4), P(f'<b>{DISCLAIMER}</b>', 'small')]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 7)
        canvas.setFillColor(colors.HexColor(C_MUTED))
        canvas.drawString(15 * mm, 9 * mm, f'Momentum Regime Report  |  {ctx["date_str"]}  |  {DISCLAIMER}')
        canvas.drawRightString(195 * mm, 9 * mm, f'Page {doc.page}')
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15*mm, rightMargin=15*mm,
                            topMargin=14*mm, bottomMargin=16*mm,
                            title=f'Momentum Regime Report {ctx["date_str"]}', author='Dhrubajyoti Das + AI')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------
def upload_pdf(path: Path) -> None:
    from azure.storage.filedatalake import DataLakeServiceClient
    from azure.identity import DefaultAzureCredential
    svc = DataLakeServiceClient(account_url=f'https://{mp.ACCOUNT_NAME}.dfs.core.windows.net',
                                credential=DefaultAzureCredential())
    fc = svc.get_file_system_client(mp.CONTAINER).get_file_client(f'{REPORTS_DIR}/{path.name}')
    fc.upload_data(path.read_bytes(), overwrite=True)
    log.info(f'Uploaded -> {mp.CONTAINER}/{REPORTS_DIR}/{path.name}')


def send_email(subject: str, body_text: str, body_html: str, attachment: Path) -> None:
    """The ONLY place that knows the email channel. Swap this function to change provider."""
    from azure.communication.email import EmailClient
    from azure.identity import DefaultAzureCredential
    client = EmailClient(ACS_ENDPOINT, DefaultAzureCredential())
    message = {
        'senderAddress': SENDER_ADDRESS,
        'recipients': {'to': [{'address': RECIPIENT}]},
        'content': {'subject': subject, 'plainText': body_text, 'html': body_html},
    }
    if attachment is not None:
        message['attachments'] = [{'name': attachment.name, 'contentType': 'application/pdf',
                                   'contentInBase64': base64.b64encode(attachment.read_bytes()).decode()}]
    result = client.begin_send(message).result()
    log.info(f'Email status: {result.get("status")} (id {result.get("id")})')
    if str(result.get('status')).lower() != 'succeeded':
        raise RuntimeError(f'Email not sent: {result}')


# ---------------------------------------------------------------------------
def run() -> int:
    log.info('=' * 60)
    log.info(f'Report | RUN_MODE: {mp.RUN_MODE}')
    log.info('=' * 60)

    mp.ACCOUNT_NAME, mp.ACCOUNT_KEY = mp.get_azure_credentials()
    reg = load_regime()
    today = reg.iloc[-1].to_dict()
    report_date = reg['date'].iloc[-1]
    hist = reg.tail(CHART_DAYS).reset_index(drop=True)
    grid_dates = reg['date'].tail(GRID_DAYS).tolist()

    sc = load_strategy_c(grid_dates)
    if report_date not in set(sc['signal_date']):
        log.error(f'Strategy C for {report_date.date()} missing -- run the pipeline first.')
        return 1
    today_sc = sc[sc['signal_date'] == report_date].sort_values('rank_c')
    detail = today_sc[today_sc['rank_c'] <= rcd.TOP_K]
    today_top10 = detail['symbol'].tolist()
    prev_top10 = sc[(sc['signal_date'] == grid_dates[-2]) & (sc['rank_c'] <= rcd.TOP_K)]['symbol'].tolist() \
        if len(grid_dates) > 1 else []
    new_entries = [s for s in today_top10 if s not in prev_top10]

    streak_sig, streak_n = current_streak(reg['signal'])
    flips = reg[reg['signal'] != reg['signal'].shift()]
    last_flip = (f'{flips["date"].iloc[-1].strftime("%d %b %Y")} (to {flips["signal"].iloc[-1]})'
                 if len(flips) > 1 else 'none in available history')

    ctx = {
        'today': today, 'date_str': report_date.strftime('%d %b %Y'),
        'run_ist': datetime.now(IST).strftime('%d %b %Y %H:%M'),
        'hist': hist, 'streak_sig': streak_sig, 'streak_n': streak_n, 'last_flip': last_flip,
        'detail': detail, 'new_entries': new_entries,
        'grid': build_grid(sc, grid_dates, today_top10), 'grid_dates': grid_dates,
    }

    payload = {
        'date': ctx['date_str'], 'signal': today['signal'],
        'rule': f'YES only if M1 > {rcd.M1_THRESHOLD:g} AND M2 > {rcd.M2_THRESHOLD:g}',
        'm1_pct': round(today['m1_inflight_pct'], 2), 'm2_pct': round(today['m2_breadth_pct'], 2),
        'current_run': f'{streak_sig} for {streak_n} trading days', 'last_change': last_flip,
        'last_20_days': [{'date': r['date'].strftime('%d-%b'), 'm1': round(r['m1_inflight_pct'], 2),
                          'm2': round(r['m2_breadth_pct'], 2), 'signal': r['signal']}
                         for _, r in reg.tail(20).iterrows()],
        'top10_today': [{'rank': int(r['rank_c']), 'symbol': r['symbol'],
                         'ret_1m_pct': round(r['ret_1m'] * 100, 1), 'ret_3m_pct': round(r['ret_3m'] * 100, 1),
                         'ret_6m_pct': round(r['ret_6m'] * 100, 1), 'consistency': round(r['consistency'], 2)}
                        for _, r in detail.iterrows()],
        'new_in_top10_today': new_entries,
        'dropped_from_top10_today': [s for s in prev_top10 if s not in today_top10],
    }
    ctx['commentary'] = get_commentary(payload)

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = LOCAL_DIR / f'momentum_report_{report_date.date()}.pdf'
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        charts = {'m1': tmp / 'm1.png', 'm2': tmp / 'm2.png', 'strip': tmp / 'strip.png'}
        line_chart(hist, 'm1_inflight_pct', rcd.M1_THRESHOLD, 'M1 (%)', charts['m1'])
        line_chart(hist, 'm2_breadth_pct', rcd.M2_THRESHOLD, 'M2 (%)', charts['m2'])
        signal_strip(hist, charts['strip'])
        build_pdf(pdf_path, ctx, charts)
    log.info(f'PDF written -> {pdf_path}')

    if mp.RUN_MODE != 'PIPELINE':
        log.info('DEV: PDF built locally only (no upload, no email).')
        return 0

    upload_pdf(pdf_path)
    subject = f'Momentum report {ctx["date_str"]}: {today["signal"]}'
    text = (f'Signal: {today["signal"]}\nM1: {today["m1_inflight_pct"]:+.2f}% (need > {rcd.M1_THRESHOLD:g})\n'
            f'M2: {today["m2_breadth_pct"]:.2f}% (need > {rcd.M2_THRESHOLD:g})\n'
            f'Top 10: {", ".join(today_top10)}\n\nFull report attached.\n\n{DISCLAIMER}')
    html = '<p>' + escape(text).replace('\n', '<br/>') + '</p>'
    send_email(subject, text, html, pdf_path)
    return 0


if __name__ == '__main__':
    sys.exit(run())
