# ============================================================
#  SCRIPT 17: Mean-Reversion Filter & Pair-Selection Experiment
#  forex_bot / 17_mr_filter_experiment.py
#
#  QUESTIONS TESTED ON REAL 4-PAIR 4H DATA (1.0-1.2p spread):
#    1. What happens when we drop USD/JPY (PF 0.90 in Script 16)?
#    2. Does adding a Bounce-Candle + stricter RSI filter to Mean-
#       Reversion (instead of catching falling knives) improve
#       Profit Factor and reduce Max Drawdown?
# ============================================================

import importlib
import pandas as pd

from strategy import MR_ADX_MAX

mp16 = importlib.import_module("16_multipair_4h_backtest")


def apply_mr_variant(pair_dfs, variant):
    """Return a copy of pair_dfs with modified MR_Sig rules."""
    out = {}
    for name, df in pair_dfs.items():
        d = df.copy()
        if variant == "baseline":
            pass
        elif variant == "bounce_candle":
            # Require price touched/pierced outer BB AND closed in reversal direction
            d["MR_Sig"] = "HOLD"
            mr_long = (
                (d["ADX"] < MR_ADX_MAX) &
                (d["Low"] <= d["BB_Low"]) &
                (d["Close"] > d["Open"]) &
                (d["RSI"] < 35.0)
            )
            mr_short = (
                (d["ADX"] < MR_ADX_MAX) &
                (d["High"] >= d["BB_High"]) &
                (d["Close"] < d["Open"]) &
                (d["RSI"] > 65.0)
            )
            d.loc[mr_long, "MR_Sig"] = "BUY_LONG"
            d.loc[mr_short, "MR_Sig"] = "SELL_SHORT"
        elif variant == "strict_rsi_30_70":
            d["MR_Sig"] = "HOLD"
            mr_long  = (d["ADX"] < MR_ADX_MAX) & (d["Close"] <= d["BB_Low"]) & (d["RSI"] < 30.0)
            mr_short = (d["ADX"] < MR_ADX_MAX) & (d["Close"] >= d["BB_High"]) & (d["RSI"] > 70.0)
            d.loc[mr_long, "MR_Sig"] = "BUY_LONG"
            d.loc[mr_short, "MR_Sig"] = "SELL_SHORT"
        out[name] = d
    return out


if __name__ == "__main__":
    print("📂 Loading cached 4H data for all 4 pairs...")
    base_dfs = {pcfg["name"]: mp16.load_pair_4h_signals(pcfg) for pcfg in mp16.PAIRS}
    common_dates = sorted(set().union(*[df.index for df in base_dfs.values()]))
    oos_cutoff = common_dates[int(len(common_dates) * 0.6)]

    # Save original PAIRS list to filter cleanly for 3-pair test
    all_pairs = list(mp16.PAIRS)
    no_jpy_pairs = [p for p in all_pairs if p["name"] != "USD/JPY"]

    experiments = [
        ("4-Pair Baseline Dual",        all_pairs,    "baseline"),
        ("3-Pair (No JPY) Dual",        no_jpy_pairs, "baseline"),
        ("4-Pair MR Bounce Candle",     all_pairs,    "bounce_candle"),
        ("3-Pair (No JPY) MR Bounce",   no_jpy_pairs, "bounce_candle"),
        ("3-Pair (No JPY) RSI 30/70",   no_jpy_pairs, "strict_rsi_30_70"),
    ]

    cols = ["Strategy", "Trades", "Win Rate %", "Spread Cost ($)", "Profit Factor", "Sharpe", "Max DD %", "Final ($)", "Net Return %"]
    full_rows = []
    oos_rows = []

    for label, plist, variant in experiments:
        mp16.PAIRS = plist
        subset_dfs = {p["name"]: base_dfs[p["name"]] for p in plist}
        mod_dfs = apply_mr_variant(subset_dfs, variant)
        r_full = mp16.run_portfolio_backtest(mod_dfs, "dual", label)
        r_oos  = mp16.run_portfolio_backtest(mod_dfs, "dual", label, start_dt=oos_cutoff)
        full_rows.append({k: r_full[k] for k in cols})
        oos_rows.append({k: r_oos[k] for k in cols})

    mp16.PAIRS = all_pairs

    full_df = pd.DataFrame(full_rows)
    oos_df  = pd.DataFrame(oos_rows)

    print("\n" + "=" * 98)
    print("   🧪 FULL ~2Y EXPERIMENT: PAIR SELECTION & MEAN-REVERSION FILTERS (4H, 1.0-1.2p spread)")
    print("=" * 98)
    print(full_df.to_string(index=False))

    print("\n" + "=" * 98)
    print(f"   🔬 RECENT 40% OUT-OF-SAMPLE WINDOW (From {oos_cutoff.strftime('%Y-%m-%d')} onward)")
    print("=" * 98)
    print(oos_df.to_string(index=False))
    print("=" * 98)

    full_df["Window"] = "Full 2Y"
    oos_df["Window"]  = "Recent 40% OOS"
    pd.concat([full_df, oos_df], ignore_index=True).to_csv("results/mr_filter_experiment.csv", index=False)
    print("\n💾 Saved experiment summary to: results/mr_filter_experiment.csv")
