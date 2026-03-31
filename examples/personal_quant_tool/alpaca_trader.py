"""
Alpaca 自动交易调度器 —— 动态再平衡 + ML 信号驱动。

再平衡策略（动态）：
- 基础频率：每周一开盘前
- 波动率触发：SPY 20日年化波动 > 25% 时切换至每日监控
- 回撤触发：组合回撤 > 5% 时立即紧急再平衡
- 信号强度：ML 分数变化超过阈值时触发
- 成本过滤：若换手率 < 5% 则跳过（节省交易成本）
"""

import json
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure this directory is on the path for relative imports
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from alpha_engine import (
    combine_factors_panel,
    compute_alpha158_single,
    cross_sectional_zscore,
)
from alpaca_connector import AlpacaConnector
from ml_predictor import MLPredictor


# ── 默认标的池 ────────────────────────────────────────────
# 多资产类别，高流动性，总共 25 只
DEFAULT_SYMBOLS = [
    # 美股宽基 ETF (4)
    "SPY", "QQQ", "IWM", "DIA",
    # 行业 ETF (6) — 覆盖科技/金融/能源/医疗/工业/通信
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLC",
    # 国际 (2)
    "EFA", "EEM",
    # 债券 (2) — 对冲权益下行
    "TLT", "IEF",
    # 另类 (3) — 黄金/白银/地产
    "GLD", "SLV", "VNQ",
    # 大盘科技股 (8) — 高alpha潜力
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM",
]


def _compute_spy_vol(closes: pd.DataFrame, window: int = 20) -> float:
    """计算 SPY 年化波动率（或第一只标的）。"""
    spy = closes.get("SPY", closes.iloc[:, 0])
    ret = spy.pct_change().dropna()
    if len(ret) < window:
        return 0.15
    return float(ret.tail(window).std() * np.sqrt(252))


def _market_regime(vol: float) -> str:
    """基于波动率判断市场状态。"""
    if vol < 0.12:
        return "low_vol"
    elif vol < 0.20:
        return "normal"
    elif vol < 0.30:
        return "high_vol"
    else:
        return "crisis"


class AlpacaTrader:
    """自动交易调度器。"""

    def __init__(
        self,
        config_path: Path,
    ):
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.cfg = cfg

        # Alpaca 连接
        self.connector = AlpacaConnector(
            api_key=cfg["alpaca"]["api_key"],
            secret_key=cfg["alpaca"]["secret_key"],
            paper=cfg["alpaca"].get("paper", True),
        )

        # 标的池
        self.symbols = cfg.get("symbols", DEFAULT_SYMBOLS)

        # 策略参数
        strat = cfg.get("strategy", {})
        self.benchmark = strat.get("benchmark", "SPY")
        self.max_assets = strat.get("max_assets", 10)
        self.max_weight = strat.get("max_weight_per_asset", 0.15)
        self.target_vol = strat.get("target_portfolio_vol", 0.15)
        self.dd_kill = strat.get("dd_kill_switch", 0.10)
        self.cooldown_days = strat.get("cooldown_days", 5)
        self.ml_weight = strat.get("ml_signal_weight", 0.6)
        self.momentum_weight = strat.get("momentum_signal_weight", 0.25)
        self.reversion_weight = strat.get("reversion_signal_weight", 0.15)
        self.lookback_days = strat.get("data_lookback_days", 365)
        self.min_turnover = strat.get("min_turnover_to_trade", 0.05)

        # 动态再平衡参数
        rebal = cfg.get("rebalance", {})
        self.base_freq = rebal.get("base_frequency", "weekly")
        self.vol_threshold = rebal.get("high_vol_threshold", 0.25)
        self.dd_emergency = rebal.get("emergency_dd_threshold", 0.05)

        # ML 模型
        model_cfg = cfg.get("ml_model", {})
        self.model_dir = Path(model_cfg.get("model_dir", str(_THIS_DIR / "ml_models")))
        self.retrain_interval_days = model_cfg.get("retrain_interval_days", 7)

        # 输出目录
        self.output_dir = Path(cfg.get("output_dir", str(_THIS_DIR / "alpaca_output")))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 状态
        self.state_file = self.output_dir / "trader_state.json"
        self.trade_log = self.output_dir / "alpaca_trades.csv"
        self.equity_log = self.output_dir / "alpaca_equity.csv"

    # ── 状态管理 ──────────────────────────────────────────

    def _load_state(self) -> Dict[str, Any]:
        if self.state_file.exists():
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        return {
            "peak_equity": 100000.0,
            "last_rebalance": "",
            "last_retrain": "",
            "kill_until": "",
            "rebalance_count": 0,
        }

    def _save_state(self, state: Dict[str, Any]) -> None:
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self.state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 动态再平衡判断 ────────────────────────────────────

    def should_rebalance(
        self,
        closes: pd.DataFrame,
        state: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """
        判断是否应该再平衡。

        Returns
        -------
        (should_rebalance, reason)
        """
        now = datetime.now()
        last_rebal_str = state.get("last_rebalance", "")
        kill_until_str = state.get("kill_until", "")

        # 冷却期检查
        if kill_until_str:
            kill_dt = datetime.fromisoformat(kill_until_str)
            if now < kill_dt:
                return False, f"cooldown until {kill_until_str}"

        # 回撤紧急触发
        acct = self.connector.get_account()
        equity = acct["equity"]
        peak = max(state.get("peak_equity", equity), equity)
        dd = equity / peak - 1 if peak > 0 else 0
        if dd < -self.dd_emergency:
            return True, f"emergency_drawdown={dd:.2%}"

        # 波动率regime
        spy_vol = _compute_spy_vol(closes)
        regime = _market_regime(spy_vol)

        # 基于regime的频率
        if last_rebal_str:
            last_dt = datetime.fromisoformat(last_rebal_str)
            days_since = (now - last_dt).days
        else:
            days_since = 999

        if regime == "crisis":
            # 每日
            if days_since >= 1:
                return True, f"crisis_regime (vol={spy_vol:.2%})"
        elif regime == "high_vol":
            # 每3天
            if days_since >= 3:
                return True, f"high_vol_regime (vol={spy_vol:.2%})"
        else:
            # 每周
            weekday = now.weekday()
            if days_since >= 5 or (weekday == 0 and days_since >= 3):
                return True, f"weekly_schedule (vol={spy_vol:.2%}, regime={regime})"

        return False, f"no_trigger (days_since={days_since}, regime={regime})"

    # ── 信号生成 ──────────────────────────────────────────

    def compute_signals(
        self,
        ohlcv: Dict[str, pd.DataFrame],
        closes: pd.DataFrame,
    ) -> pd.Series:
        """
        计算综合信号分数 = ml_weight × ML + mom_weight × Momentum + rev_weight × Reversion

        Returns: Series(index=symbol), 分数越高越看涨
        """
        # 1. ML 信号
        ml_scores = pd.Series(0.0, index=self.symbols)
        try:
            predictor = MLPredictor(model_dir=self.model_dir)
            state = self._load_state()
            last_retrain = state.get("last_retrain", "")
            need_retrain = True
            if last_retrain:
                days_since = (datetime.now() - datetime.fromisoformat(last_retrain)).days
                need_retrain = days_since >= self.retrain_interval_days
            if not predictor.load() or need_retrain:
                # 训练
                factor_dict = {}
                for sym, df in ohlcv.items():
                    factor_dict[sym] = compute_alpha158_single(df)
                panel = combine_factors_panel(factor_dict)
                panel_z = cross_sectional_zscore(panel)
                panel_z = panel_z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                predictor.train(panel_z, closes)
                state["last_retrain"] = datetime.now().isoformat(timespec="seconds")
                self._save_state(state)
                ml_scores_raw = predictor.predict_latest(panel_z)
            else:
                factor_dict = {}
                for sym, df in ohlcv.items():
                    factor_dict[sym] = compute_alpha158_single(df)
                panel = combine_factors_panel(factor_dict)
                panel_z = cross_sectional_zscore(panel)
                panel_z = panel_z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                ml_scores_raw = predictor.predict_latest(panel_z)
            for sym in ml_scores_raw.index:
                if sym in ml_scores.index:
                    ml_scores[sym] = ml_scores_raw[sym]
        except Exception as e:
            print(f"[ML] warning: {e}")
            traceback.print_exc()

        # 2. 动量信号 (多周期加权)
        mom_scores = pd.Series(0.0, index=self.symbols)
        for sym in self.symbols:
            if sym not in closes.columns or len(closes[sym].dropna()) < 120:
                continue
            px = closes[sym].dropna()
            r20 = float(px.iloc[-1] / px.iloc[-20] - 1) if len(px) >= 20 else 0
            r60 = float(px.iloc[-1] / px.iloc[-60] - 1) if len(px) >= 60 else 0
            r120 = float(px.iloc[-1] / px.iloc[-120] - 1) if len(px) >= 120 else 0
            mom_scores[sym] = 0.5 * r20 + 0.3 * r60 + 0.2 * r120

        # 3. 均值回归信号 (5日反转)
        rev_scores = pd.Series(0.0, index=self.symbols)
        for sym in self.symbols:
            if sym not in closes.columns or len(closes[sym].dropna()) < 5:
                continue
            px = closes[sym].dropna()
            rev_scores[sym] = -(float(px.iloc[-1] / px.iloc[-5] - 1))

        # 截面标准化
        def _zscore(s: pd.Series) -> pd.Series:
            m = s.mean()
            sd = s.std()
            return (s - m) / (sd + 1e-12) if sd > 1e-9 else s * 0

        ml_z = _zscore(ml_scores)
        mom_z = _zscore(mom_scores)
        rev_z = _zscore(rev_scores)

        # 混合
        composite = (
            self.ml_weight * ml_z
            + self.momentum_weight * mom_z
            + self.reversion_weight * rev_z
        )
        return composite

    # ── 目标权重生成 ──────────────────────────────────────

    def generate_target_weights(
        self,
        scores: pd.Series,
        closes: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        从分数生成目标权重，包含风控逻辑。

        - 趋势过滤：只买入在 50/200 日均线上方的标的
        - 风险平价加权：score / vol
        - 波动率约束：总组合波动率 <= target_vol
        - 单标的权重上限
        """
        # 市场趋势过滤 (benchmark > SMA200)
        bench = closes.get(self.benchmark)
        if bench is not None and len(bench.dropna()) >= 200:
            sma200 = bench.rolling(200).mean().iloc[-1]
            sma50 = bench.rolling(50).mean().iloc[-1]
            market_ok = bench.iloc[-1] > sma200
            # 如果50日均线都破了，更严格的过滤
            if bench.iloc[-1] < sma50:
                market_ok = False
        else:
            market_ok = True

        if not market_ok:
            # 市场趋势不好 → 只配安全资产
            safe_assets = {"TLT", "IEF", "GLD", "SHY"}
            available = [s for s in scores.index if s in safe_assets and s in closes.columns]
            if not available:
                return {}
            weights = {s: 1.0 / len(available) * 0.5 for s in available}  # 50% 仓位
            return weights

        # 个股趋势过滤：close > SMA50
        valid = []
        for sym in scores.index:
            if sym not in closes.columns:
                continue
            px = closes[sym].dropna()
            if len(px) < 50:
                continue
            sma50 = px.rolling(50).mean().iloc[-1]
            if px.iloc[-1] > sma50:
                valid.append(sym)

        if not valid:
            return {}

        # 取分数最高的 top-N
        top_scores = scores.reindex(valid).sort_values(ascending=False).head(self.max_assets)
        top_scores = top_scores[top_scores > 0]  # 只做多（正分）

        if top_scores.empty:
            return {}

        # 风险调整权重: score / vol
        vol20 = {}
        for sym in top_scores.index:
            px = closes[sym].dropna()
            ret = px.pct_change().dropna()
            v = float(ret.tail(20).std() * np.sqrt(252)) if len(ret) >= 20 else 0.20
            vol20[sym] = max(v, 0.05)  # 最低5%波动假设

        risk_adj = {sym: max(top_scores[sym], 0) / vol20[sym] for sym in top_scores.index}
        total = sum(risk_adj.values())
        if total <= 0:
            return {}

        weights = {sym: v / total for sym, v in risk_adj.items()}

        # 单标的权重上限
        weights = {sym: min(w, self.max_weight) for sym, w in weights.items()}
        total = sum(weights.values())
        if total > 0:
            weights = {sym: w / total for sym, w in weights.items()}

        # 波动率约束
        port_vol = np.sqrt(sum((weights[s] * vol20[s]) ** 2 for s in weights))
        if port_vol > 0 and port_vol > self.target_vol:
            scale = self.target_vol / port_vol
            weights = {sym: w * scale for sym, w in weights.items()}

        return weights

    # ── 主循环 ────────────────────────────────────────────

    def run_cycle(self) -> Dict[str, Any]:
        """
        执行一个完整的交易周期。

        1. 拉取数据
        2. 计算因子 + ML 预测
        3. 生成目标权重
        4. 判断是否需要交易
        5. 执行交易
        6. 记录状态

        Returns: 周期执行结果
        """
        cycle_result: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": "pending",
        }

        try:
            # 1. 拉取数据
            start_date = (datetime.now() - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
            print(f"[trader] fetching data for {len(self.symbols)} symbols from {start_date}...")
            ohlcv = self.connector.get_bars(self.symbols, start_date)
            closes = pd.DataFrame({sym: df["close"] for sym, df in ohlcv.items()}).sort_index().ffill()

            if closes.empty or len(closes) < 60:
                cycle_result["status"] = "insufficient_data"
                cycle_result["error"] = f"only {len(closes)} rows"
                return cycle_result

            # 2. 判断是否需要再平衡
            state = self._load_state()
            should, reason = self.should_rebalance(closes, state)
            cycle_result["should_rebalance"] = should
            cycle_result["rebalance_reason"] = reason

            acct = self.connector.get_account()
            equity = acct["equity"]
            state["peak_equity"] = max(state.get("peak_equity", equity), equity)
            cycle_result["account"] = acct

            # 记录净值
            self._log_equity(acct)

            if not should:
                cycle_result["status"] = "skipped"
                self._save_state(state)
                return cycle_result

            # 3. 计算信号
            print(f"[trader] computing signals...")
            scores = self.compute_signals(ohlcv, closes)
            cycle_result["top_scores"] = {
                sym: float(scores[sym]) for sym in scores.sort_values(ascending=False).head(10).index
            }

            # 4. 生成目标权重
            target_weights = self.generate_target_weights(scores, closes)
            cycle_result["target_weights"] = target_weights

            # 5. 检查换手率
            current_weights = self.connector.get_position_weights()
            all_syms = set(list(target_weights.keys()) + list(current_weights.keys()))
            turnover = sum(
                abs(target_weights.get(s, 0) - current_weights.get(s, 0)) for s in all_syms
            )
            cycle_result["turnover"] = turnover

            if turnover < self.min_turnover:
                cycle_result["status"] = "low_turnover_skip"
                self._save_state(state)
                return cycle_result

            # 6. 回撤熔断
            dd = equity / state["peak_equity"] - 1
            if dd < -self.dd_kill:
                print(f"[trader] DRAWDOWN KILL: dd={dd:.2%}")
                # 清仓 + 冷却
                self.connector.close_all_positions()
                state["kill_until"] = (datetime.now() + timedelta(days=self.cooldown_days)).isoformat(
                    timespec="seconds"
                )
                cycle_result["status"] = "drawdown_kill"
                cycle_result["drawdown"] = dd
                self._save_state(state)
                return cycle_result

            # 7. 执行交易
            print(f"[trader] executing trades: {len(target_weights)} targets, turnover={turnover:.2%}")
            trades = self.connector.execute_target_weights(
                target_weights=target_weights,
                min_trade_value=50.0,
                log_path=self.trade_log,
            )
            cycle_result["trades"] = trades
            cycle_result["trade_count"] = len(trades)

            # 8. 更新状态
            state["last_rebalance"] = datetime.now().isoformat(timespec="seconds")
            state["rebalance_count"] = state.get("rebalance_count", 0) + 1
            state["kill_until"] = ""
            self._save_state(state)

            cycle_result["status"] = "executed"

        except Exception as e:
            cycle_result["status"] = "error"
            cycle_result["error"] = str(e)
            traceback.print_exc()

        # 保存结果
        result_path = self.output_dir / "last_cycle_result.json"
        result_path.write_text(json.dumps(cycle_result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return cycle_result

    def _log_equity(self, acct: Dict[str, Any]) -> None:
        """记录净值快照。"""
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "equity": acct["equity"],
            "cash": acct["cash"],
            "buying_power": acct["buying_power"],
        }
        df = pd.DataFrame([row])
        header = not self.equity_log.exists()
        df.to_csv(self.equity_log, mode="a", header=header, index=False, encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Alpaca 自动交易调度器")
    parser.add_argument("--config", required=True, help="Alpaca 配置文件路径")
    parser.add_argument(
        "--action",
        default="cycle",
        choices=["cycle", "status", "close_all"],
        help="执行动作",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    trader = AlpacaTrader(config_path)

    if args.action == "cycle":
        result = trader.run_cycle()
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    elif args.action == "status":
        acct = trader.connector.get_account()
        positions = trader.connector.get_positions()
        print("=== Account ===")
        print(json.dumps(acct, indent=2))
        print(f"\n=== Positions ({len(positions)}) ===")
        for p in positions:
            print(f"  {p['symbol']:6s}  qty={p['qty']:.2f}  mv={p['market_value']:.2f}  pnl={p['unrealized_pl']:.2f}")
    elif args.action == "close_all":
        results = trader.connector.close_all_positions()
        print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
