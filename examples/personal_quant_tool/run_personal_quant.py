import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    benchmark: str
    rebalance_freq: str
    lookbacks: Tuple[int, int, int]
    lookback_weights: Tuple[float, float, float]
    min_momentum_score: float
    max_assets: int
    max_weight_per_asset: float
    target_portfolio_vol: float
    max_daily_turnover: float
    market_sma_days: int
    asset_sma_days: int
    dd_kill_switch: float
    cooldown_days: int
    fee_rate: float
    slippage_rate: float
    initial_cash: float
    strategy_blend: Tuple[float, float]
    reversion_lookback: int
    min_reversion_score: float
    max_daily_loss_stop: float
    consecutive_loss_limit: int
    de_risk_factor: float


def _load_single_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    required = ["date", "close"]
    for col in required:
        if col not in cols:
            raise ValueError(f"{path} 缺少必要列: {col}")
    rename_map = {cols["date"]: "date", cols["close"]: "close"}
    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df[["close"]].astype(float)


def load_price_matrix(data_dir: Path) -> pd.DataFrame:
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"未找到 CSV 文件: {data_dir}")

    series_list = []
    for file in csv_files:
        symbol = file.stem.upper()
        sdf = _load_single_csv(file).rename(columns={"close": symbol})
        series_list.append(sdf)

    prices = pd.concat(series_list, axis=1).sort_index()
    prices = prices.ffill().dropna(how="all")
    if prices.empty:
        raise ValueError("价格矩阵为空，请检查输入数据。")
    return prices


def compute_signals(prices: pd.DataFrame, cfg: StrategyConfig) -> Dict[str, pd.DataFrame]:
    l1, l2, l3 = cfg.lookbacks
    w1, w2, w3 = cfg.lookback_weights

    ret1 = prices.pct_change(l1)
    ret2 = prices.pct_change(l2)
    ret3 = prices.pct_change(l3)
    momentum = w1 * ret1 + w2 * ret2 + w3 * ret3
    reversion = -prices.pct_change(cfg.reversion_lookback)
    daily_ret = prices.pct_change()
    vol20 = daily_ret.rolling(20).std() * np.sqrt(252)
    sma_asset = prices.rolling(cfg.asset_sma_days).mean()

    benchmark_close = prices[cfg.benchmark]
    benchmark_sma = benchmark_close.rolling(cfg.market_sma_days).mean()
    market_ok = benchmark_close > benchmark_sma
    asset_ok = prices > sma_asset

    return {
        "momentum": momentum,
        "reversion": reversion,
        "vol20": vol20,
        "market_ok": market_ok.to_frame("market_ok"),
        "asset_ok": asset_ok,
        "daily_ret": daily_ret,
    }


def _normalize_weights(raw_weights: pd.Series, cap: float) -> pd.Series:
    if raw_weights.sum() <= 0:
        return raw_weights * 0
    w = raw_weights / raw_weights.sum()
    w = w.clip(upper=cap)
    s = w.sum()
    return w / s if s > 0 else w


def _limit_turnover(prev_w: pd.Series, target_w: pd.Series, max_turnover: float) -> pd.Series:
    change = (target_w - prev_w).abs().sum()
    if change <= max_turnover:
        return target_w
    ratio = max_turnover / change
    return prev_w + (target_w - prev_w) * ratio


def run_backtest(prices: pd.DataFrame, cfg: StrategyConfig) -> Dict[str, pd.DataFrame]:
    signals = compute_signals(prices, cfg)
    momentum = signals["momentum"]
    reversion = signals["reversion"]
    vol20 = signals["vol20"]
    market_ok = signals["market_ok"]["market_ok"]
    asset_ok = signals["asset_ok"]
    daily_ret = signals["daily_ret"].fillna(0.0)

    dates = prices.index
    symbols = prices.columns

    freq_alias = "ME" if cfg.rebalance_freq == "M" else cfg.rebalance_freq
    rebalance_days = pd.Series(dates, index=dates).resample(freq_alias).last().dropna()
    rebalance_set = set(pd.to_datetime(rebalance_days.values))

    weights = pd.DataFrame(0.0, index=dates, columns=symbols)
    equity = pd.Series(index=dates, dtype=float)
    turnover = pd.Series(0.0, index=dates)
    costs = pd.Series(0.0, index=dates)
    risk_scale = pd.Series(1.0, index=dates)

    current_w = pd.Series(0.0, index=symbols)
    equity.iloc[0] = cfg.initial_cash
    peak_equity = cfg.initial_cash
    kill_until = None
    daily_loss_pause_until = None
    loss_streak = 0

    for i, dt in enumerate(dates):
        if i > 0:
            pnl = (current_w * daily_ret.iloc[i]).sum()
            gross = equity.iloc[i - 1] * (1 + pnl)
            cost_cash = equity.iloc[i - 1] * costs.iloc[i]
            equity.iloc[i] = gross - cost_cash
            peak_equity = max(peak_equity, equity.iloc[i])
            if pnl < 0:
                loss_streak += 1
            else:
                loss_streak = 0
            if pnl <= -cfg.max_daily_loss_stop:
                daily_loss_pause_until = dt + pd.Timedelta(days=1)

        current_risk_scale = 1.0 if loss_streak < cfg.consecutive_loss_limit else cfg.de_risk_factor
        risk_scale.iloc[i] = current_risk_scale

        if kill_until is not None and dt <= kill_until:
            current_w = current_w * 0.0
        else:
            kill_until = None
        if daily_loss_pause_until is not None and dt <= daily_loss_pause_until:
            current_w = current_w * 0.0
        else:
            daily_loss_pause_until = None

        drawdown = equity.iloc[i] / peak_equity - 1 if peak_equity > 0 else 0
        if drawdown <= -cfg.dd_kill_switch:
            current_w = current_w * 0.0
            if cfg.cooldown_days > 0:
                kill_until = dt + pd.Timedelta(days=cfg.cooldown_days)

        if dt in rebalance_set and (kill_until is None) and (daily_loss_pause_until is None):
            mom = momentum.loc[dt].replace([np.inf, -np.inf], np.nan).dropna()
            rev = reversion.loc[dt].replace([np.inf, -np.inf], np.nan).dropna()
            if not market_ok.loc[dt]:
                target_w = pd.Series(0.0, index=symbols)
            else:
                trend_candidates = mom[(mom > cfg.min_momentum_score) & (asset_ok.loc[dt])]
                rev_candidates = rev[(rev > cfg.min_reversion_score) & (asset_ok.loc[dt])]
                top_trend = trend_candidates.sort_values(ascending=False).head(cfg.max_assets)
                top_rev = rev_candidates.sort_values(ascending=False).head(cfg.max_assets)
                trend_w = pd.Series(0.0, index=symbols)
                rev_w = pd.Series(0.0, index=symbols)

                if not top_trend.empty:
                    risk_adj = (top_trend / vol20.loc[dt, top_trend.index].replace(0, np.nan)).dropna()
                    trend_w.loc[risk_adj.index] = _normalize_weights(risk_adj.clip(lower=0), cfg.max_weight_per_asset)
                if not top_rev.empty:
                    risk_adj = (top_rev / vol20.loc[dt, top_rev.index].replace(0, np.nan)).dropna()
                    rev_w.loc[risk_adj.index] = _normalize_weights(risk_adj.clip(lower=0), cfg.max_weight_per_asset)

                blend_trend, blend_rev = cfg.strategy_blend
                target_w = blend_trend * trend_w + blend_rev * rev_w
                if target_w.sum() <= 0:
                    target_w = pd.Series(0.0, index=symbols)
                else:
                    target_w = _normalize_weights(target_w.clip(lower=0), cfg.max_weight_per_asset)
                    port_vol = np.sqrt((target_w * vol20.loc[dt].fillna(0)).pow(2).sum())
                    if port_vol > 0:
                        scale = min(1.0, cfg.target_portfolio_vol / port_vol)
                        target_w = target_w * scale * current_risk_scale

            limited_w = _limit_turnover(current_w, target_w.fillna(0.0), cfg.max_daily_turnover)
            day_turnover = (limited_w - current_w).abs().sum()
            turnover.iloc[i] = day_turnover
            day_cost = day_turnover * (cfg.fee_rate + cfg.slippage_rate)
            costs.iloc[i] = day_cost
            current_w = limited_w

        weights.iloc[i] = current_w

    result = pd.DataFrame(index=dates)
    result["equity"] = equity.ffill()
    result["ret"] = result["equity"].pct_change().fillna(0.0)
    result["turnover"] = turnover
    result["cost_rate"] = costs
    result["risk_scale"] = risk_scale

    return {"portfolio": result, "weights": weights}


def calc_metrics(portfolio: pd.DataFrame) -> Dict[str, float]:
    ret = portfolio["ret"]
    ann = 252
    total_return = float(portfolio["equity"].iloc[-1] / portfolio["equity"].iloc[0] - 1)
    cagr = float((1 + total_return) ** (ann / max(len(ret), 1)) - 1)
    vol = float(ret.std() * np.sqrt(ann))
    sharpe = float((ret.mean() * ann) / vol) if vol > 1e-9 else 0.0
    cummax = portfolio["equity"].cummax()
    dd = portfolio["equity"] / cummax - 1
    max_dd = float(dd.min())
    win_rate = float((ret > 0).mean())
    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
    }


def clone_config(cfg: StrategyConfig, updates: Optional[Dict[str, Any]] = None) -> StrategyConfig:
    data = cfg.__dict__.copy()
    if updates:
        data.update(updates)
    return StrategyConfig(**data)


def build_param_grid(raw_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    if not raw_grid:
        return []
    keys = list(raw_grid.keys())
    values = [raw_grid[k] for k in keys]
    combos = []
    for combo in itertools.product(*values):
        item = {}
        for k, v in zip(keys, combo):
            if k in {"lookbacks", "lookback_weights", "strategy_blend"}:
                item[k] = tuple(v)
            else:
                item[k] = v
        combos.append(item)
    return combos


def tune_parameters(prices: pd.DataFrame, base_cfg: StrategyConfig, raw_grid: Dict[str, List[Any]]) -> Dict[str, Any]:
    grid = build_param_grid(raw_grid)
    if not grid:
        bt = run_backtest(prices, base_cfg)
        return {"best_cfg_updates": {}, "best_metrics": calc_metrics(bt["portfolio"]), "trials": []}

    trials = []
    best_score = -1e9
    best_item: Dict[str, Any] = {}
    best_metrics: Dict[str, float] = {}
    for item in grid:
        cfg = clone_config(base_cfg, item)
        bt = run_backtest(prices, cfg)
        m = calc_metrics(bt["portfolio"])
        score = m["sharpe"] - 0.5 * abs(m["max_drawdown"])
        trials.append({"params": item, "score": score, "metrics": m})
        if score > best_score:
            best_score = score
            best_item = item
            best_metrics = m
    trials = sorted(trials, key=lambda x: x["score"], reverse=True)
    return {"best_cfg_updates": best_item, "best_metrics": best_metrics, "trials": trials}


def _param_value_to_str(v: Any) -> str:
    if isinstance(v, tuple):
        return "-".join([str(x) for x in v])
    return str(v)


def generate_stability_heatmap(
    tune_result: Dict[str, Any], output_dir: Path, x_param: str = "target_portfolio_vol", y_param: str = "dd_kill_switch"
) -> Optional[Path]:
    trials = tune_result.get("trials", [])
    if not trials:
        return None
    rows = []
    for t in trials:
        p = t.get("params", {})
        m = t.get("metrics", {})
        if x_param in p and y_param in p:
            rows.append(
                {
                    x_param: _param_value_to_str(p[x_param]),
                    y_param: _param_value_to_str(p[y_param]),
                    "score": t.get("score", 0.0),
                    "sharpe": m.get("sharpe", 0.0),
                    "max_drawdown": m.get("max_drawdown", 0.0),
                }
            )
    if not rows:
        return None

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index=y_param, columns=x_param, values="score", aggfunc="mean")
    pivot = pivot.sort_index().reindex(sorted(pivot.columns), axis=1)

    plt.figure(figsize=(8, 5))
    im = plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(im, label="stability score")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel(x_param)
    plt.ylabel(y_param)
    plt.title("Parameter Stability Heatmap")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                plt.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    out = output_dir / "stability_heatmap.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def build_live_whitelist(
    tune_result: Dict[str, Any],
    min_sharpe: float = 0.3,
    max_drawdown_limit: float = -0.2,
    top_pct: float = 0.2,
) -> Dict[str, Any]:
    trials = tune_result.get("trials", [])
    if not trials:
        return {"selected": [], "rules": {}}

    sorted_trials = sorted(trials, key=lambda x: x.get("score", -1e9), reverse=True)
    cutoff = max(1, int(len(sorted_trials) * top_pct))
    top_trials = sorted_trials[:cutoff]

    selected = []
    for t in top_trials:
        m = t.get("metrics", {})
        sharpe = float(m.get("sharpe", 0.0))
        max_dd = float(m.get("max_drawdown", 0.0))
        if sharpe >= min_sharpe and max_dd >= max_drawdown_limit:
            selected.append(
                {
                    "params": t.get("params", {}),
                    "score": t.get("score", 0.0),
                    "metrics": m,
                }
            )

    return {
        "selected": selected,
        "rules": {
            "top_pct": top_pct,
            "min_sharpe": min_sharpe,
            "max_drawdown_limit": max_drawdown_limit,
        },
        "selected_count": len(selected),
        "total_trials": len(trials),
    }


def run_walkforward(
    prices: pd.DataFrame,
    base_cfg: StrategyConfig,
    raw_grid: Dict[str, List[Any]],
    train_years: int,
    test_years: int,
    step_years: int,
) -> Dict[str, Any]:
    years = sorted(prices.index.year.unique().tolist())
    folds = []
    all_portfolios = []

    start_idx = 0
    while start_idx + train_years + test_years <= len(years):
        train_start, train_end = years[start_idx], years[start_idx + train_years - 1]
        test_start, test_end = years[start_idx + train_years], years[start_idx + train_years + test_years - 1]
        train_mask = (prices.index.year >= train_start) & (prices.index.year <= train_end)
        test_mask = (prices.index.year >= test_start) & (prices.index.year <= test_end)
        train_px = prices.loc[train_mask]
        test_px = prices.loc[test_mask]
        if len(train_px) < 252 or len(test_px) < 100:
            start_idx += step_years
            continue

        tune_res = tune_parameters(train_px, base_cfg, raw_grid)
        test_cfg = clone_config(base_cfg, tune_res["best_cfg_updates"])
        test_bt = run_backtest(test_px, test_cfg)
        test_metrics = calc_metrics(test_bt["portfolio"])
        folds.append(
            {
                "train_period": f"{train_start}-{train_end}",
                "test_period": f"{test_start}-{test_end}",
                "best_params": tune_res["best_cfg_updates"],
                "train_best_metrics": tune_res["best_metrics"],
                "test_metrics": test_metrics,
            }
        )
        all_portfolios.append(test_bt["portfolio"][["equity", "ret"]])
        start_idx += step_years

    if not all_portfolios:
        return {"folds": [], "aggregate_metrics": {}}

    merged = pd.concat(all_portfolios).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    synthetic = pd.DataFrame(index=merged.index)
    synthetic["equity"] = (1 + merged["ret"]).cumprod() * base_cfg.initial_cash
    synthetic["ret"] = synthetic["equity"].pct_change().fillna(0.0)
    agg_metrics = calc_metrics(synthetic)
    return {"folds": folds, "aggregate_metrics": agg_metrics, "portfolio": synthetic}


def read_config(path: Path) -> StrategyConfig:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return StrategyConfig(
        benchmark=cfg.get("benchmark", "SPY"),
        rebalance_freq=cfg.get("rebalance_freq", "M"),
        lookbacks=tuple(cfg.get("lookbacks", [20, 60, 120])),
        lookback_weights=tuple(cfg.get("lookback_weights", [0.5, 0.3, 0.2])),
        min_momentum_score=float(cfg.get("min_momentum_score", 0.0)),
        max_assets=int(cfg.get("max_assets", 5)),
        max_weight_per_asset=float(cfg.get("max_weight_per_asset", 0.35)),
        target_portfolio_vol=float(cfg.get("target_portfolio_vol", 0.18)),
        max_daily_turnover=float(cfg.get("max_daily_turnover", 0.6)),
        market_sma_days=int(cfg.get("market_sma_days", 200)),
        asset_sma_days=int(cfg.get("asset_sma_days", 200)),
        dd_kill_switch=float(cfg.get("dd_kill_switch", 0.12)),
        cooldown_days=int(cfg.get("cooldown_days", 10)),
        fee_rate=float(cfg.get("fee_rate", 0.0005)),
        slippage_rate=float(cfg.get("slippage_rate", 0.0005)),
        initial_cash=float(cfg.get("initial_cash", 100000)),
        strategy_blend=tuple(cfg.get("strategy_blend", [0.7, 0.3])),
        reversion_lookback=int(cfg.get("reversion_lookback", 5)),
        min_reversion_score=float(cfg.get("min_reversion_score", 0.0)),
        max_daily_loss_stop=float(cfg.get("max_daily_loss_stop", 0.03)),
        consecutive_loss_limit=int(cfg.get("consecutive_loss_limit", 3)),
        de_risk_factor=float(cfg.get("de_risk_factor", 0.5)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="个人量化工具：动量轮动 + 风控回测")
    parser.add_argument("--data_dir", required=True, help="CSV 目录，文件名即标的代码")
    parser.add_argument("--config", required=True, help="JSON 配置路径")
    parser.add_argument("--output_dir", default="personal_quant_output", help="输出目录")
    parser.add_argument(
        "--mode",
        default="all",
        choices=["backtest", "tune", "walkforward", "all"],
        help="运行模式：回测/调参/滚动验证/全部",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = read_config(config_path)
    cfg_json = json.loads(config_path.read_text(encoding="utf-8"))
    param_grid = cfg_json.get("param_grid", {})
    walkforward_cfg = cfg_json.get("walkforward", {"train_years": 5, "test_years": 1, "step_years": 1})
    stability_cfg = cfg_json.get(
        "stability",
        {
            "heatmap_x_param": "target_portfolio_vol",
            "heatmap_y_param": "dd_kill_switch",
            "whitelist": {"min_sharpe": 0.3, "max_drawdown_limit": -0.2, "top_pct": 0.2},
        },
    )
    prices = load_price_matrix(data_dir)
    if cfg.benchmark not in prices.columns:
        raise ValueError(f"基准 {cfg.benchmark} 不在数据列中，当前列: {list(prices.columns)}")

    if args.mode in {"backtest", "all"}:
        bt = run_backtest(prices, cfg)
        metrics = calc_metrics(bt["portfolio"])
        bt["portfolio"].to_csv(output_dir / "portfolio.csv", encoding="utf-8")
        bt["weights"].to_csv(output_dir / "weights.csv", encoding="utf-8")
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("=== 回测完成 ===")
        for k, v in metrics.items():
            print(f"{k}: {v:.6f}")

    if args.mode in {"tune", "all"}:
        tune_res = tune_parameters(prices, cfg, param_grid)
        (output_dir / "tuning_result.json").write_text(
            json.dumps(tune_res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        heatmap_path = generate_stability_heatmap(
            tune_result=tune_res,
            output_dir=output_dir,
            x_param=stability_cfg.get("heatmap_x_param", "target_portfolio_vol"),
            y_param=stability_cfg.get("heatmap_y_param", "dd_kill_switch"),
        )
        wl_cfg = stability_cfg.get("whitelist", {})
        whitelist = build_live_whitelist(
            tune_result=tune_res,
            min_sharpe=float(wl_cfg.get("min_sharpe", 0.3)),
            max_drawdown_limit=float(wl_cfg.get("max_drawdown_limit", -0.2)),
            top_pct=float(wl_cfg.get("top_pct", 0.2)),
        )
        (output_dir / "live_param_whitelist.json").write_text(
            json.dumps(whitelist, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("=== 自动调参完成 ===")
        print(f"best_params: {tune_res['best_cfg_updates']}")
        for k, v in tune_res["best_metrics"].items():
            print(f"train_best_{k}: {v:.6f}")
        if heatmap_path is not None:
            print(f"stability_heatmap: {heatmap_path}")
        print(f"live_whitelist_count: {whitelist['selected_count']}/{whitelist['total_trials']}")

    if args.mode in {"walkforward", "all"}:
        wf = run_walkforward(
            prices=prices,
            base_cfg=cfg,
            raw_grid=param_grid,
            train_years=int(walkforward_cfg.get("train_years", 5)),
            test_years=int(walkforward_cfg.get("test_years", 1)),
            step_years=int(walkforward_cfg.get("step_years", 1)),
        )
        wf_out = {k: v for k, v in wf.items() if k != "portfolio"}
        (output_dir / "walkforward_result.json").write_text(
            json.dumps(wf_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if "portfolio" in wf:
            wf["portfolio"].to_csv(output_dir / "walkforward_portfolio.csv", encoding="utf-8")
        print("=== 滚动样本外验证完成 ===")
        for k, v in wf.get("aggregate_metrics", {}).items():
            print(f"walkforward_{k}: {v:.6f}")

    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
