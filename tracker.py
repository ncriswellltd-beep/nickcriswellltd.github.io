#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║     HEDGE FUND STOCK SCREENER & PORTFOLIO TRACKER            ║
║     Run: python tracker.py                                   ║
╚══════════════════════════════════════════════════════════════╝

Factors scored: Momentum · Value · Quality · Growth
Signals:        Buy/Sell thresholds + Golden/Death cross
Output:         Rich terminal dashboard + CSV export
"""

import sys
import warnings
import yaml
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.rule import Rule

warnings.filterwarnings("ignore")

console = Console()


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        console.print(f"[red]ERROR: {path} not found. Run from the project root.[/red]")
        sys.exit(1)


# ─── Data Fetching ────────────────────────────────────────────────────────────

def fetch_ticker(ticker: str, period: str = "2y") -> dict:
    """Fetch price history and fundamentals for one ticker."""
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period=period, auto_adjust=True)
        info = t.info or {}
        if hist.empty:
            return {"ticker": ticker, "history": None, "info": info, "error": "No history"}
        return {"ticker": ticker, "history": hist, "info": info, "error": None}
    except Exception as exc:
        return {"ticker": ticker, "history": None, "info": {}, "error": str(exc)}


def fetch_all(tickers: list, period: str = "2y") -> list:
    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        task = progress.add_task("Fetching tickers…", total=len(tickers))
        for ticker in tickers:
            progress.update(task, description=f"  Fetching [bold]{ticker}[/bold]…")
            results.append(fetch_ticker(ticker, period))
            progress.advance(task)
    return results


# ─── Factor Extraction ────────────────────────────────────────────────────────

def momentum_returns(hist: pd.DataFrame) -> dict:
    """3-month, 6-month, 12-month price returns (%)."""
    if hist is None or len(hist) < 10:
        return {"mom_3mo": None, "mom_6mo": None, "mom_12mo": None}
    close = hist["Close"]
    current = close.iloc[-1]

    def ret(n_days):
        if len(close) < n_days:
            return None
        return (current - close.iloc[-n_days]) / close.iloc[-n_days] * 100

    return {"mom_3mo": ret(63), "mom_6mo": ret(126), "mom_12mo": ret(252)}


def value_metrics(info: dict) -> dict:
    return {
        "pe":        info.get("trailingPE") or info.get("forwardPE"),
        "pb":        info.get("priceToBook"),
        "ev_ebitda": info.get("enterpriseToEbitda"),
    }


def quality_metrics(info: dict) -> dict:
    roe = info.get("returnOnEquity")
    roa = info.get("returnOnAssets")
    de  = info.get("debtToEquity")
    return {
        "roe": roe * 100 if roe is not None else None,
        "roa": roa * 100 if roa is not None else None,
        "de":  de,
    }


def growth_metrics(info: dict) -> dict:
    rev  = info.get("revenueGrowth")
    earn = info.get("earningsGrowth")
    return {
        "rev_growth":  rev  * 100 if rev  is not None else None,
        "earn_growth": earn * 100 if earn is not None else None,
    }


def ma_signal(hist: pd.DataFrame) -> str:
    """50-day vs 200-day moving average crossover."""
    if hist is None or len(hist) < 200:
        return "NEUTRAL"
    close = hist["Close"]
    ma50  = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    if pd.isna(ma50) or pd.isna(ma200):
        return "NEUTRAL"
    return "GOLDEN_CROSS" if ma50 > ma200 else "DEATH_CROSS"


# ─── Scoring Engine ───────────────────────────────────────────────────────────

def pct_rank(series: pd.Series, value, higher_is_better: bool = True) -> float:
    """Percentile rank of `value` within `series` → score 0–100."""
    if value is None or pd.isna(value):
        return 50.0
    valid = series.dropna()
    if len(valid) == 0:
        return 50.0
    if higher_is_better:
        return float((valid <= value).sum() / len(valid) * 100)
    else:
        return float((valid >= value).sum() / len(valid) * 100)


def _sanitize(series: pd.Series, lo: float = -1e6, hi: float = 1e6) -> pd.Series:
    """Clip extreme or negative outliers (e.g. negative P/E)."""
    return series.where((series > lo) & (series < hi))


def build_dataframe(all_data: list) -> pd.DataFrame:
    rows = []
    for d in all_data:
        if d["error"] and d["history"] is None:
            continue
        hist = d["history"]
        info = d["info"]
        price = hist["Close"].iloc[-1] if hist is not None and not hist.empty else None

        row = {"ticker": d["ticker"], "price": price}
        row.update(momentum_returns(hist))
        row.update(value_metrics(info))
        row.update(quality_metrics(info))
        row.update(growth_metrics(info))
        row["ma_signal"] = ma_signal(hist)
        rows.append(row)

    return pd.DataFrame(rows)


def score_all(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Compute per-factor scores (0–100) and weighted composite."""
    if df.empty:
        return df

    # Sanitize value columns (remove nonsensical negatives / extreme outliers)
    for col in ["pe", "pb", "ev_ebitda"]:
        df[col] = _sanitize(df[col], lo=0, hi=999)

    # ── Momentum ─────────────────────────────────────────────────────────────
    for col in ["mom_3mo", "mom_6mo", "mom_12mo"]:
        score_col = f"score_{col}"
        df[score_col] = df[col].apply(lambda v: pct_rank(df[col], v, higher_is_better=True))
    df["score_momentum"] = df[["score_mom_3mo", "score_mom_6mo", "score_mom_12mo"]].mean(axis=1)

    # ── Value (lower ratio → better) ─────────────────────────────────────────
    df["score_pe"]       = df["pe"].apply(lambda v: pct_rank(df["pe"],       v, higher_is_better=False))
    df["score_pb"]       = df["pb"].apply(lambda v: pct_rank(df["pb"],       v, higher_is_better=False))
    df["score_ev_ebitda"]= df["ev_ebitda"].apply(lambda v: pct_rank(df["ev_ebitda"], v, higher_is_better=False))
    df["score_value"]    = df[["score_pe", "score_pb", "score_ev_ebitda"]].mean(axis=1)

    # ── Quality ───────────────────────────────────────────────────────────────
    df["score_roe"]     = df["roe"].apply(lambda v: pct_rank(df["roe"], v, higher_is_better=True))
    df["score_roa"]     = df["roa"].apply(lambda v: pct_rank(df["roa"], v, higher_is_better=True))
    df["score_de"]      = df["de"].apply(lambda v: pct_rank(df["de"],  v, higher_is_better=False))
    df["score_quality"] = df[["score_roe", "score_roa", "score_de"]].mean(axis=1)

    # ── Growth ────────────────────────────────────────────────────────────────
    df["score_rev_growth"]  = df["rev_growth"].apply(lambda v: pct_rank(df["rev_growth"],  v, higher_is_better=True))
    df["score_earn_growth"] = df["earn_growth"].apply(lambda v: pct_rank(df["earn_growth"], v, higher_is_better=True))
    df["score_growth"]      = df[["score_rev_growth", "score_earn_growth"]].mean(axis=1)

    # ── Composite ─────────────────────────────────────────────────────────────
    w_mom  = weights.get("momentum", 0.30)
    w_val  = weights.get("value",    0.25)
    w_qual = weights.get("quality",  0.25)
    w_grow = weights.get("growth",   0.20)

    df["composite"] = (
        df["score_momentum"] * w_mom +
        df["score_value"]    * w_val +
        df["score_quality"]  * w_qual +
        df["score_growth"]   * w_grow
    ).round(1)

    return df


# ─── Signal Generation ────────────────────────────────────────────────────────

def make_signal(composite: float, ma: str, buy_thresh: float, sell_thresh: float) -> str:
    if composite >= buy_thresh and ma == "GOLDEN_CROSS":
        return "STRONG BUY"
    elif composite >= buy_thresh:
        return "BUY"
    elif composite <= sell_thresh and ma == "DEATH_CROSS":
        return "STRONG SELL"
    elif composite <= sell_thresh:
        return "SELL"
    elif ma == "GOLDEN_CROSS":
        return "WATCH +"
    elif ma == "DEATH_CROSS":
        return "WATCH -"
    else:
        return "HOLD"


# ─── Portfolio P&L ────────────────────────────────────────────────────────────

def portfolio_pnl(portfolio: dict, price_map: dict) -> tuple:
    rows = []
    total_cost  = 0.0
    total_value = 0.0

    for ticker, pos in portfolio.items():
        shares    = pos.get("shares", 0)
        avg_cost  = pos.get("avg_cost", 0.0)
        price     = price_map.get(ticker)

        if price is None:
            rows.append({
                "ticker": ticker, "shares": shares, "avg_cost": avg_cost,
                "price": None, "mkt_value": None, "pnl": None, "pnl_pct": None,
            })
            continue

        cost_basis = shares * avg_cost
        mkt_value  = shares * price
        pnl        = mkt_value - cost_basis
        pnl_pct    = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0

        total_cost  += cost_basis
        total_value += mkt_value

        rows.append({
            "ticker": ticker, "shares": shares, "avg_cost": avg_cost,
            "price": price, "mkt_value": mkt_value, "pnl": pnl, "pnl_pct": pnl_pct,
        })

    return rows, total_value, total_cost


# ─── Dashboard Rendering ──────────────────────────────────────────────────────

def _score_color(score: float) -> str:
    if score >= 70:
        return "bold green"
    elif score >= 50:
        return "yellow"
    else:
        return "red"


def _signal_color(signal: str) -> str:
    return {
        "STRONG BUY":  "bold bright_green",
        "BUY":         "green",
        "STRONG SELL": "bold bright_red",
        "SELL":        "red",
        "WATCH +":     "yellow",
        "WATCH -":     "dark_orange",
        "HOLD":        "white",
    }.get(signal, "white")


def _fmt(val, fmt: str = ".1f", prefix: str = "", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    try:
        return f"{prefix}{val:{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "—"


def _ma_display(ma: str) -> tuple:
    if ma == "GOLDEN_CROSS":
        return "Golden X", "bold green"
    elif ma == "DEATH_CROSS":
        return "Death X", "bold red"
    return "Neutral", "dim white"


def render_header(config: dict):
    buy_t  = config["thresholds"]["buy_signal"]
    sell_t = config["thresholds"]["sell_signal"]
    now    = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    console.print()
    console.print(Panel(
        f"[bold cyan]HEDGE FUND  ·  STOCK SCREENER & PORTFOLIO TRACKER[/bold cyan]\n"
        f"[dim]{now}    Buy threshold ≥ {buy_t}    Sell threshold ≤ {sell_t}[/dim]",
        box=box.DOUBLE_EDGE,
        border_style="cyan",
        padding=(0, 2),
    ))


def render_watchlist(df: pd.DataFrame, buy_t: float, sell_t: float):
    console.print()
    console.print(Rule("[bold cyan]WATCHLIST SCORES[/bold cyan]", style="cyan"))

    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", show_edge=True)
    t.add_column("Ticker",    width=8,  style="bold white")
    t.add_column("Price",     width=10, justify="right")
    t.add_column("Composite", width=11, justify="center")
    t.add_column("Momentum",  width=10, justify="center")
    t.add_column("Value",     width=8,  justify="center")
    t.add_column("Quality",   width=9,  justify="center")
    t.add_column("Growth",    width=8,  justify="center")
    t.add_column("MA",        width=10, justify="center")
    t.add_column("Signal",    width=13, justify="center")

    for _, row in df.sort_values("composite", ascending=False).iterrows():
        ma_txt, ma_col = _ma_display(row["ma_signal"])
        sig = make_signal(row["composite"], row["ma_signal"], buy_t, sell_t)

        t.add_row(
            row["ticker"],
            _fmt(row["price"], ".2f", "$"),
            Text(_fmt(row["composite"], ".1f"), style=_score_color(row["composite"])),
            Text(_fmt(row["score_momentum"], ".0f"), style=_score_color(row["score_momentum"])),
            Text(_fmt(row["score_value"],    ".0f"), style=_score_color(row["score_value"])),
            Text(_fmt(row["score_quality"],  ".0f"), style=_score_color(row["score_quality"])),
            Text(_fmt(row["score_growth"],   ".0f"), style=_score_color(row["score_growth"])),
            Text(ma_txt, style=ma_col),
            Text(sig, style=_signal_color(sig)),
        )

    console.print(t)


def render_top_n(df: pd.DataFrame, buy_t: float, sell_t: float, n: int):
    console.print()
    console.print(Rule(f"[bold cyan]TOP {n} SCREENER RESULTS[/bold cyan]", style="cyan"))

    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", show_edge=True)
    t.add_column("#",         width=4,  justify="right")
    t.add_column("Ticker",    width=8,  style="bold white")
    t.add_column("Score",     width=8,  justify="center")
    t.add_column("3m Ret%",   width=9,  justify="right")
    t.add_column("6m Ret%",   width=9,  justify="right")
    t.add_column("12m Ret%",  width=10, justify="right")
    t.add_column("P/E",       width=8,  justify="right")
    t.add_column("P/B",       width=8,  justify="right")
    t.add_column("EV/EBITDA", width=10, justify="right")
    t.add_column("ROE%",      width=8,  justify="right")
    t.add_column("Rev Gr%",   width=9,  justify="right")
    t.add_column("Signal",    width=13, justify="center")

    top = df.sort_values("composite", ascending=False).head(n)

    for rank, (_, row) in enumerate(top.iterrows(), 1):
        sig = make_signal(row["composite"], row["ma_signal"], buy_t, sell_t)

        t.add_row(
            str(rank),
            row["ticker"],
            Text(_fmt(row["composite"], ".1f"), style=_score_color(row["composite"])),
            _fmt(row.get("mom_3mo"),    ".1f"),
            _fmt(row.get("mom_6mo"),    ".1f"),
            _fmt(row.get("mom_12mo"),   ".1f"),
            _fmt(row.get("pe"),         ".1f"),
            _fmt(row.get("pb"),         ".2f"),
            _fmt(row.get("ev_ebitda"),  ".1f"),
            _fmt(row.get("roe"),        ".1f"),
            _fmt(row.get("rev_growth"), ".1f"),
            Text(sig, style=_signal_color(sig)),
        )

    console.print(t)


def render_portfolio(port_rows: list, total_value: float, total_cost: float,
                     df: pd.DataFrame, buy_t: float, sell_t: float):
    if not port_rows:
        return

    console.print()
    console.print(Rule("[bold cyan]PORTFOLIO POSITIONS[/bold cyan]", style="cyan"))

    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", show_edge=True)
    t.add_column("Ticker",   width=8,  style="bold white")
    t.add_column("Shares",   width=8,  justify="right")
    t.add_column("Avg Cost", width=11, justify="right")
    t.add_column("Price",    width=11, justify="right")
    t.add_column("Mkt Val",  width=13, justify="right")
    t.add_column("P&L $",    width=13, justify="right")
    t.add_column("P&L %",    width=9,  justify="right")
    t.add_column("Score",    width=7,  justify="center")
    t.add_column("Signal",   width=13, justify="center")

    for pos in port_rows:
        ticker   = pos["ticker"]
        price    = pos["price"]
        pnl      = pos["pnl"]
        pnl_pct  = pos["pnl_pct"]
        mv       = pos["mkt_value"]

        if pnl is None:
            pnl_str = "—"; pnl_pct_str = "—"; pnl_style = "white"
            price_str = "—"; mv_str = "—"
        else:
            pnl_str     = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
            pnl_pct_str = f"+{pnl_pct:.1f}%" if pnl_pct >= 0 else f"{pnl_pct:.1f}%"
            pnl_style   = "green" if pnl >= 0 else "red"
            price_str   = f"${price:,.2f}"
            mv_str      = f"${mv:,.2f}"

        # Look up screener score and signal
        match = df[df["ticker"] == ticker]
        if not match.empty:
            r   = match.iloc[0]
            sig = make_signal(r["composite"], r["ma_signal"], buy_t, sell_t)
            score_txt = Text(_fmt(r["composite"], ".1f"), style=_score_color(r["composite"]))
            sig_txt   = Text(sig, style=_signal_color(sig))
        else:
            score_txt = Text("—")
            sig_txt   = Text("—")

        t.add_row(
            ticker,
            str(pos["shares"]),
            f"${pos['avg_cost']:,.2f}",
            price_str,
            mv_str,
            Text(pnl_str, style=pnl_style),
            Text(pnl_pct_str, style=pnl_style),
            score_txt,
            sig_txt,
        )

    # Summary row
    total_pnl     = total_value - total_cost
    total_pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0
    pnl_style     = "green" if total_pnl >= 0 else "red"
    pnl_str       = f"+${total_pnl:,.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):,.2f}"
    pnl_pct_str   = f"+{total_pnl_pct:.1f}%" if total_pnl_pct >= 0 else f"{total_pnl_pct:.1f}%"

    t.add_section()
    t.add_row(
        "[bold]TOTAL[/bold]", "",
        f"[bold]${total_cost:,.2f}[/bold]", "",
        f"[bold]${total_value:,.2f}[/bold]",
        Text(f"[bold]{pnl_str}[/bold]", style=f"bold {pnl_style}"),
        Text(f"[bold]{pnl_pct_str}[/bold]", style=f"bold {pnl_style}"),
        "", "",
    )

    console.print(t)


def render_signals_summary(df: pd.DataFrame, buy_t: float, sell_t: float):
    """Print a quick summary of buy/sell alerts."""
    buys  = []
    sells = []

    for _, row in df.iterrows():
        sig = make_signal(row["composite"], row["ma_signal"], buy_t, sell_t)
        if "BUY" in sig:
            buys.append((row["ticker"], sig, row["composite"]))
        elif "SELL" in sig:
            sells.append((row["ticker"], sig, row["composite"]))

    console.print()
    console.print(Rule("[bold cyan]SIGNAL ALERTS[/bold cyan]", style="cyan"))

    if buys:
        buy_strs = [f"[bold green]{t}[/bold green] ({s}, {sc:.0f})" for t, s, sc in buys]
        console.print(f"  BUY  signals : {' | '.join(buy_strs)}")
    else:
        console.print("  BUY  signals : [dim]none[/dim]")

    if sells:
        sell_strs = [f"[bold red]{t}[/bold red] ({s}, {sc:.0f})" for t, s, sc in sells]
        console.print(f"  SELL signals : {' | '.join(sell_strs)}")
    else:
        console.print("  SELL signals : [dim]none[/dim]")

    console.print()


# ─── CSV Export ───────────────────────────────────────────────────────────────

def export_results(df: pd.DataFrame, port_rows: list, config: dict):
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    buy_t   = config["thresholds"]["buy_signal"]
    sell_t  = config["thresholds"]["sell_signal"]

    # Screener CSV
    score_cols = [
        "ticker", "price", "composite",
        "score_momentum", "score_value", "score_quality", "score_growth",
        "mom_3mo", "mom_6mo", "mom_12mo",
        "pe", "pb", "ev_ebitda",
        "roe", "roa", "de",
        "rev_growth", "earn_growth",
        "ma_signal",
    ]
    out = df[[c for c in score_cols if c in df.columns]].copy()
    out["signal"]    = out.apply(
        lambda r: make_signal(r["composite"], r["ma_signal"], buy_t, sell_t), axis=1
    )
    out["timestamp"] = datetime.now().isoformat()
    out = out.sort_values("composite", ascending=False)

    screen_file = f"screener_{ts}.csv"
    out.to_csv(screen_file, index=False)
    console.print(f"[green]Screener CSV  → {screen_file}[/green]")

    # Portfolio CSV
    if port_rows:
        port_file = f"portfolio_{ts}.csv"
        pd.DataFrame(port_rows).to_csv(port_file, index=False)
        console.print(f"[green]Portfolio CSV → {port_file}[/green]")

    console.print()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    config    = load_config()
    watchlist = config.get("watchlist", [])
    portfolio = config.get("portfolio", {})
    weights   = config.get("weights", {})
    settings  = config.get("settings", {})
    thresholds= config.get("thresholds", {})

    buy_t  = thresholds.get("buy_signal",  65)
    sell_t = thresholds.get("sell_signal", 35)
    top_n  = settings.get("top_n", 10)
    period = settings.get("data_period", "2y")

    # Merge portfolio tickers not already in watchlist
    all_tickers = list(watchlist)
    for t in portfolio:
        if t not in all_tickers:
            all_tickers.append(t)

    console.print(
        f"\n[cyan]Fetching data for [bold]{len(all_tickers)}[/bold] tickers "
        f"([dim]{period} history[/dim])…[/cyan]"
    )

    all_data = fetch_all(all_tickers, period)

    failed = [d["ticker"] for d in all_data if d["error"] and d["history"] is None]
    if failed:
        console.print(f"[yellow]Could not load: {', '.join(failed)}[/yellow]")

    console.print("[cyan]Scoring factors…[/cyan]")
    df = build_dataframe(all_data)

    if df.empty:
        console.print("[red]No data returned. Check your internet connection.[/red]")
        sys.exit(1)

    df = score_all(df, weights)

    # Build price map for portfolio P&L
    price_map = {}
    for d in all_data:
        if d["history"] is not None and not d["history"].empty:
            price_map[d["ticker"]] = float(d["history"]["Close"].iloc[-1])

    port_rows, total_value, total_cost = portfolio_pnl(portfolio, price_map)

    # ── Render ────────────────────────────────────────────────────────────────
    render_header(config)
    render_watchlist(df, buy_t, sell_t)
    render_top_n(df, buy_t, sell_t, top_n)
    render_portfolio(port_rows, total_value, total_cost, df, buy_t, sell_t)
    render_signals_summary(df, buy_t, sell_t)

    # ── Export ────────────────────────────────────────────────────────────────
    if settings.get("export_csv", True):
        export_results(df, port_rows, config)


if __name__ == "__main__":
    main()
