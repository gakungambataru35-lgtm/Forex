# ============================================================
#  SCRIPT 16: Multi-Pair 4-Hour Dual-Regime Portfolio Backtest
#  forex_bot / 16_multipair_4h_backtest.py
#
#  PURPOSE:
#    Script 15 tested Dual-Regime on EUR/USD only.
#    Before running 09_live_paper_trader.py across 4 pairs, we
#    must validate the shared strategy.py rules across ALL 4 pairs
#    with live-matched portfolio risk constraints:
#      • MAX_OPEN_POSITIONS = 2 (prevents 4x correlated USD exposure)
#      • DAILY_LOSS_LIMIT_PCT = 2.0% (UTC daily circuit breaker)
#      • Pair-specific spreads (1.0p EURUSD, 1.2p GBPUSD/USDJPY/AUDUSD)
# ============================================================

import os
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from strategy import (
    resample_to_4h,
    add_dual_regime_signals,
    calculate_sl_tp_distances,
)

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

STARTING_CAPITAL     = 10_000.0
RISK_PER_TRADE       = 0.0075
MAX_OPEN_POSITIONS   = 2
DAILY_LOSS_LIMIT_PCT = 0.02

PAIRS = [
    {"name": "EUR/USD", "yahoo": "EURUSD=X", "csv": "data/EURUSD_1h.csv", "min_sl": 0.0008, "pip": 0.0001, "spread_pips": 1.0, "is_jpy": False},
    {"name": "GBP/USD", "yahoo": "GBPUSD=X", "csv": "data/GBPUSD_1h.csv", "min_sl": 0.0008, "pip": 0.0001, "spread_pips": 1.2, "is_jpy": False},
    {"name": "USD/JPY", "yahoo": "USDJPY=X", "csv": "data/USDJPY_1h.csv", "min_sl": 0.0800, "pip": 0.0100, "spread_pips": 1.2, "is_jpy": True},
    {"name": "AUD/USD", "yahoo": "AUDUSD=X", "csv": "data/AUDUSD_1h.csv", "min_sl": 0.0008, "pip": 0.0001, "spread_pips": 1.2, "is_jpy": False},
]


def load_pair_4h_signals(pair_cfg):
    """Download (if needed) 730d 1H bars, resample to 4H, and attach strategy.py signals."""
    path = pair_cfg["csv"]
    if not os.path.exists(path):
        print(f"📡 Downloading 730d 1H data for {pair_cfg['name']}...")
        dl = yf.download(pair_cfg["yahoo"], period="730d", interval="1h", progress=False)
        dl = dl.dropna()
        dl.to_csv(path)

    try:
        raw = pd.read_csv(path, index_col=0, parse_dates=True, header=[0, 1])
        raw.columns = raw.columns.get_level_values(0)
    except Exception:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)

    raw = raw.loc[:, ~raw.columns.duplicated()].copy()
    raw.index = pd.to_datetime(raw.index, utc=True)
    for col in ["Open", "High", "Low", "Close"]:
        raw[col] = raw[col].astype(float)

    df_4h = resample_to_4h(raw)
    return add_dual_regime_signals(df_4h)


def calc_pnl_usd(side, entry_p, exit_p, units, is_jpy):
    diff = (exit_p - entry_p) if side == "LONG" else (entry_p - exit_p)
    return ((diff * units) / exit_p) if is_jpy else (diff * units)


def calc_units(capital, risk_pct, sl_dist, price, is_jpy):
    risk_dlr = capital * risk_pct
    if is_jpy:
        return max(round((risk_dlr * price) / sl_dist), 1)
    return max(round(risk_dlr / sl_dist), 1)


def run_portfolio_backtest(pair_dfs, mode, label, start_dt=None):
    """Simulate 4-pair 4H portfolio with max-open-positions and daily loss caps."""
    all_dates = sorted(set().union(*[df.index for df in pair_dfs.values()]))
    if start_dt is not None:
        all_dates = [d for d in all_dates if d >= start_dt]

    capital = STARTING_CAPITAL
    positions = {p["name"]: None for p in PAIRS}
    last_prices = {}
    total_costs = 0.0
    trade_log = []
    equity_curve = [capital]
    equity_dates = [all_dates[0]]

    current_day = all_dates[0].date()
    day_start_bal = capital
    day_realized_pnl = 0.0
    daily_halted_count = 0
    cap_blocked_count = 0

    for dt in all_dates:
        if dt.date() != current_day:
            current_day = dt.date()
            day_start_bal = capital
            day_realized_pnl = 0.0

        # 1. Manage open positions first
        for pcfg in PAIRS:
            name = pcfg["name"]
            df = pair_dfs[name]
            if dt not in df.index:
                continue
            row = df.loc[dt]
            p, h, l = float(row["Close"]), float(row["High"]), float(row["Low"])
            last_prices[name] = p

            pos = positions[name]
            if pos is not None:
                exit_p = None
                reason = None
                if pos["side"] == "LONG":
                    if l <= pos["sl"]:
                        exit_p, reason = pos["sl"], "STOP-LOSS"
                    elif h >= pos["tp"]:
                        exit_p, reason = pos["tp"], "TAKE-PROFIT"
                else:
                    if h >= pos["sl"]:
                        exit_p, reason = pos["sl"], "STOP-LOSS"
                    elif l <= pos["tp"]:
                        exit_p, reason = pos["tp"], "TAKE-PROFIT"

                if exit_p is not None:
                    cost = pcfg["spread_pips"] * pcfg["pip"] * pos["units"]
                    if pcfg["is_jpy"]:
                        cost = cost / exit_p
                    pnl = calc_pnl_usd(pos["side"], pos["entry"], exit_p, pos["units"], pcfg["is_jpy"]) - cost
                    capital += pnl
                    day_realized_pnl += pnl
                    total_costs += cost
                    trade_log.append({
                        "Pair": name,
                        "Engine": pos["engine"],
                        "Side": pos["side"],
                        "Entry Date": pos["date"],
                        "Exit Date": dt,
                        "P&L ($)": round(pnl, 2),
                        "Reason": reason,
                        "Result": "WIN" if pnl > 0 else "LOSS",
                    })
                    positions[name] = None

        # 2. Check new entries subject to daily loss limit & max open positions
        for pcfg in PAIRS:
            name = pcfg["name"]
            df = pair_dfs[name]
            if dt not in df.index or positions[name] is not None:
                continue

            row = df.loc[dt]
            chosen_engine = None
            sig = "HOLD"
            if mode in ("trend", "dual") and row["Trend_Sig"] != "HOLD":
                chosen_engine, sig = "TREND", row["Trend_Sig"]
            elif mode in ("mean_reversion", "dual") and row["MR_Sig"] != "HOLD":
                chosen_engine, sig = "MEAN_REV", row["MR_Sig"]

            if sig == "HOLD":
                continue

            unrealized = sum(
                calc_pnl_usd(pos["side"], pos["entry"], last_prices[pn], pos["units"],
                             next(x["is_jpy"] for x in PAIRS if x["name"] == pn))
                for pn, pos in positions.items() if pos is not None and pn in last_prices
            )
            if (day_realized_pnl + unrealized) <= -(day_start_bal * DAILY_LOSS_LIMIT_PCT):
                daily_halted_count += 1
                continue

            open_cnt = sum(1 for pos in positions.values() if pos is not None)
            if open_cnt >= MAX_OPEN_POSITIONS:
                cap_blocked_count += 1
                continue

            p = float(row["Close"])
            atr = float(row["ATR"])
            sl_dist, tp_dist = calculate_sl_tp_distances(
                chosen_engine, atr, row["BB_Mid"], p, pcfg["min_sl"]
            )
            units = calc_units(capital, RISK_PER_TRADE, sl_dist, p, pcfg["is_jpy"])
            side = "LONG" if sig == "BUY_LONG" else "SHORT"
            sl = (p - sl_dist) if side == "LONG" else (p + sl_dist)
            tp = (p + tp_dist) if side == "LONG" else (p - tp_dist)
            positions[name] = {
                "side": side, "engine": chosen_engine, "entry": p,
                "sl": sl, "tp": tp, "units": units, "date": dt,
            }

        unrealized_eod = sum(
            calc_pnl_usd(pos["side"], pos["entry"], last_prices[pn], pos["units"],
                         next(x["is_jpy"] for x in PAIRS if x["name"] == pn))
            for pn, pos in positions.items() if pos is not None and pn in last_prices
        )
        equity_curve.append(capital + unrealized_eod)
        equity_dates.append(dt)

    tdf = pd.DataFrame(trade_log)
    n_trades = len(tdf)
    wins = tdf[tdf["P&L ($)"] > 0] if n_trades > 0 else pd.DataFrame()
    losses = tdf[tdf["P&L ($)"] <= 0] if n_trades > 0 else pd.DataFrame()
    win_rate = (len(wins) / n_trades * 100) if n_trades > 0 else 0.0
    pf = (wins["P&L ($)"].sum() / abs(losses["P&L ($)"].sum())) if len(losses) > 0 and losses["P&L ($)"].sum() != 0 else 0.0
    ret_pct = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100

    eq_s = pd.Series(equity_curve)
    dd = (eq_s - eq_s.cummax()) / eq_s.cummax() * 100
    max_dd = abs(dd.min())
    rets = eq_s.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252 * 6)) if rets.std() > 0 else 0.0

    return {
        "Strategy": label,
        "Trades": n_trades,
        "Win Rate %": round(win_rate, 1),
        "Spread Cost ($)": round(total_costs, 2),
        "Profit Factor": round(pf, 2),
        "Sharpe": round(sharpe, 2),
        "Max DD %": round(max_dd, 2),
        "Final ($)": round(capital, 2),
        "Net Return %": round(ret_pct, 2),
        "Cap Blocks": cap_blocked_count,
        "Daily Halts": daily_halted_count,
        "_dates": equity_dates,
        "_equity": equity_curve,
        "_trades": tdf,
    }


if __name__ == "__main__":
    print("📂 Loading / preparing 4H signals for all 4 Forex pairs...")
    pair_dfs = {}
    for pcfg in PAIRS:
        pair_dfs[pcfg["name"]] = load_pair_4h_signals(pcfg)
        print(f"   ✅ {pcfg['name']}: {len(pair_dfs[pcfg['name']]):,} 4H bars")

    common_dates = sorted(set().union(*[df.index for df in pair_dfs.values()]))
    oos_cutoff = common_dates[int(len(common_dates) * 0.6)]

    modes = [
        ("trend",          "4-Pair Trend Only (ADX >= 22)"),
        ("mean_reversion", "4-Pair Mean-Rev Only (ADX < 20)"),
        ("dual",           "4-Pair Dual-Regime (Trend + MR)"),
    ]

    full_res = [run_portfolio_backtest(pair_dfs, m, lbl) for m, lbl in modes]
    oos_res  = [run_portfolio_backtest(pair_dfs, m, lbl, start_dt=oos_cutoff) for m, lbl in modes]

    cols = ["Strategy", "Trades", "Win Rate %", "Spread Cost ($)", "Profit Factor", "Sharpe", "Max DD %", "Final ($)", "Net Return %"]
    full_tbl = pd.DataFrame([{k: r[k] for k in cols} for r in full_res])
    oos_tbl  = pd.DataFrame([{k: r[k] for k in cols} for r in oos_res])

    print("\n" + "=" * 98)
    print(f"   🌐 MULTI-PAIR 4H PORTFOLIO (Max Open: {MAX_OPEN_POSITIONS} | Daily Loss Cap: {DAILY_LOSS_LIMIT_PCT*100:.1f}% | Spread: 1.0-1.2p)")
    print("=" * 98)
    print(full_tbl.to_string(index=False))

    print("\n" + "=" * 98)
    print(f"   🔬 RECENT 40% OUT-OF-SAMPLE WINDOW (From {oos_cutoff.strftime('%Y-%m-%d')} onward)")
    print("=" * 98)
    print(oos_tbl.to_string(index=False))
    print("=" * 98)

    dual_trades = full_res[2]["_trades"]
    if len(dual_trades) > 0:
        print("\n📊 Dual-Regime Breakdown by Pair (Full 2Y):")
        for pair, grp in dual_trades.groupby("Pair"):
            wr = (grp["P&L ($)"] > 0).mean() * 100
            pf_w = grp[grp["P&L ($)"] > 0]["P&L ($)"].sum()
            pf_l = abs(grp[grp["P&L ($)"] <= 0]["P&L ($)"].sum())
            pf = (pf_w / pf_l) if pf_l > 0 else 0.0
            print(f"   • {pair:8}: {len(grp):3} trades | WR: {wr:5.1f}% | PF: {pf:4.2f} | Net P&L: ${grp['P&L ($)'].sum():+,.2f}")

        print("\n🔧 Dual-Regime Breakdown by Engine (Full 2Y):")
        for eng, grp in dual_trades.groupby("Engine"):
            wr = (grp["P&L ($)"] > 0).mean() * 100
            print(f"   • {eng:10}: {len(grp):3} trades | WR: {wr:5.1f}% | Net P&L: ${grp['P&L ($)'].sum():+,.2f}")

    print(f"\n🛡️ Risk Guard Stats (Dual-Regime 2Y): Cap Blocked {full_res[2]['Cap Blocks']} signals | Daily Limit Halted {full_res[2]['Daily Halts']} signals")

    # Save chart & CSVs
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#2563eb", "#f59e0b", "#10b981"]
    for res, col in zip(full_res, colors):
        ax.plot(res["_dates"], res["_equity"], label=f"{res['Strategy']} ({res['Net Return %']:+.2f}%, {res['Trades']} trades)",
                linewidth=2.0, color=col)

    ax.axhline(STARTING_CAPITAL, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axvline(oos_cutoff, color="#dc2626", linestyle=":", linewidth=1.2, label="Recent 40% Window Start")
    ax.set_title("Multi-Pair 4H Portfolio (EURUSD, GBPUSD, USDJPY, AUDUSD)\nMax 2 Open Positions + 2% Daily Loss Cap", fontsize=13, fontweight="bold")
    ax.set_ylabel("Portfolio Value (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()

    chart_path = "results/multipair_4h_backtest.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    full_tbl["Window"] = "Full 2Y"
    oos_tbl["Window"]  = "Recent 40% OOS"
    pd.concat([full_tbl, oos_tbl], ignore_index=True).to_csv("results/multipair_4h_summary.csv", index=False)
    if len(dual_trades) > 0:
        dual_trades.to_csv("results/multipair_4h_trade_log.csv", index=False)

    print(f"\n💾 Summary saved to: results/multipair_4h_summary.csv")
    print(f"📈 Chart saved to: {chart_path}")
