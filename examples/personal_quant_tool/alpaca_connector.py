"""
Alpaca 连接器 —— 数据获取 + 交易执行。

使用 alpaca-py (官方最新 SDK)。
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
    from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

    HAS_ALPACA = True
except ImportError:
    HAS_ALPACA = False


class AlpacaConnector:
    """Alpaca Paper Trading 连接器。"""

    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        if not HAS_ALPACA:
            raise ImportError("alpaca-py is required: pip install alpaca-py")
        self.api_key = api_key
        self.secret_key = secret_key
        self.paper = paper

        self.trading_client = TradingClient(api_key, secret_key, paper=paper)
        self.data_client = StockHistoricalDataClient(api_key, secret_key)

    # ── 账户 ──────────────────────────────────────────────

    def get_account(self) -> Dict[str, Any]:
        """获取账户信息。"""
        acct = self.trading_client.get_account()
        return {
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "portfolio_value": float(acct.portfolio_value),
            "long_market_value": float(acct.long_market_value),
            "short_market_value": float(acct.short_market_value),
            "day_trade_count": int(acct.daytrade_count),
            "status": str(acct.status),
            "currency": str(acct.currency),
        }

    # ── 持仓 ──────────────────────────────────────────────

    def get_positions(self) -> List[Dict[str, Any]]:
        """获取当前持仓。"""
        positions = self.trading_client.get_all_positions()
        result = []
        for p in positions:
            result.append(
                {
                    "symbol": str(p.symbol),
                    "qty": float(p.qty),
                    "market_value": float(p.market_value),
                    "avg_entry_price": float(p.avg_entry_price),
                    "current_price": float(p.current_price),
                    "unrealized_pl": float(p.unrealized_pl),
                    "unrealized_plpc": float(p.unrealized_plpc),
                    "side": str(p.side),
                }
            )
        return result

    def get_position_weights(self) -> Dict[str, float]:
        """获取持仓权重 (symbol -> weight)。"""
        acct = self.get_account()
        equity = acct["equity"]
        if equity <= 0:
            return {}
        positions = self.get_positions()
        weights = {}
        for p in positions:
            weights[p["symbol"]] = p["market_value"] / equity
        return weights

    # ── 历史数据 ──────────────────────────────────────────

    def get_bars(
        self,
        symbols: List[str],
        start_date: str,
        end_date: Optional[str] = None,
        timeframe: str = "day",
    ) -> Dict[str, pd.DataFrame]:
        """
        获取历史 OHLCV 数据。

        Returns: dict[symbol -> DataFrame(date, open, high, low, close, volume)]
        """
        if end_date is None:
            end_dt = datetime.now(timezone.utc)
        else:
            end_dt = pd.Timestamp(end_date, tz="America/New_York")

        start_dt = pd.Timestamp(start_date, tz="America/New_York")

        tf = TimeFrame.Day
        if timeframe == "hour":
            tf = TimeFrame.Hour

        request = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=tf,
            start=start_dt,
            end=end_dt,
            feed=DataFeed.IEX,
        )
        bars = self.data_client.get_stock_bars(request)
        df = bars.df

        result: Dict[str, pd.DataFrame] = {}
        if df.empty:
            return result

        for sym in symbols:
            try:
                if sym in df.index.get_level_values("symbol"):
                    sym_df = df.xs(sym, level="symbol").copy()
                    sym_df.index = pd.to_datetime(sym_df.index).tz_localize(None).normalize()
                    sym_df = sym_df.rename(
                        columns={
                            "open": "open",
                            "high": "high",
                            "low": "low",
                            "close": "close",
                            "volume": "volume",
                        }
                    )
                    sym_df = sym_df[["open", "high", "low", "close", "volume"]]
                    sym_df = sym_df[~sym_df.index.duplicated(keep="last")]
                    sym_df = sym_df.sort_index()
                    result[sym] = sym_df
            except (KeyError, TypeError):
                continue
        return result

    def get_close_prices(
        self,
        symbols: List[str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取收盘价矩阵 (index=date, columns=symbol)。"""
        bars = self.get_bars(symbols, start_date, end_date)
        close_dict = {}
        for sym, df in bars.items():
            close_dict[sym] = df["close"]
        prices = pd.DataFrame(close_dict).sort_index().ffill()
        return prices

    # ── 交易 ──────────────────────────────────────────────

    def submit_market_order(
        self,
        symbol: str,
        qty: float,
        side: str = "buy",
    ) -> Dict[str, Any]:
        """提交市价单。"""
        order_data = MarketOrderRequest(
            symbol=symbol,
            qty=abs(qty),
            side=OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = self.trading_client.submit_order(order_data=order_data)
        return {
            "order_id": str(order.id),
            "symbol": str(order.symbol),
            "qty": float(order.qty) if order.qty else 0,
            "side": str(order.side),
            "type": str(order.type),
            "status": str(order.status),
            "submitted_at": str(order.submitted_at),
        }

    def submit_notional_order(
        self,
        symbol: str,
        notional: float,
        side: str = "buy",
    ) -> Dict[str, Any]:
        """提交按金额的市价单（适合按权重分配资金）。"""
        order_data = MarketOrderRequest(
            symbol=symbol,
            notional=round(abs(notional), 2),
            side=OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = self.trading_client.submit_order(order_data=order_data)
        return {
            "order_id": str(order.id),
            "symbol": str(order.symbol),
            "notional": float(order.notional) if order.notional else 0,
            "side": str(order.side),
            "type": str(order.type),
            "status": str(order.status),
            "submitted_at": str(order.submitted_at),
        }

    def close_position(self, symbol: str) -> Dict[str, Any]:
        """平仓指定标的。"""
        try:
            order = self.trading_client.close_position(symbol)
            return {
                "symbol": symbol,
                "status": "closed",
                "order_id": str(order.id) if hasattr(order, "id") else "",
            }
        except Exception as e:
            return {"symbol": symbol, "status": "error", "error": str(e)}

    def close_all_positions(self) -> List[Dict[str, Any]]:
        """平仓所有持仓。"""
        try:
            responses = self.trading_client.close_all_positions(cancel_orders=True)
            results = []
            for r in responses:
                body = r.body if hasattr(r, "body") else {}
                results.append(
                    {
                        "symbol": str(body.get("symbol", "")),
                        "status": str(r.status) if hasattr(r, "status") else "unknown",
                    }
                )
            return results
        except Exception as e:
            return [{"error": str(e)}]

    def get_orders(self, status: str = "all", limit: int = 50) -> List[Dict[str, Any]]:
        """获取历史订单。"""
        request = GetOrdersRequest(status=status, limit=limit)
        orders = self.trading_client.get_orders(filter=request)
        result = []
        for o in orders:
            result.append(
                {
                    "order_id": str(o.id),
                    "symbol": str(o.symbol),
                    "qty": float(o.qty) if o.qty else 0,
                    "filled_qty": float(o.filled_qty) if o.filled_qty else 0,
                    "side": str(o.side),
                    "type": str(o.type),
                    "status": str(o.status),
                    "submitted_at": str(o.submitted_at),
                    "filled_at": str(o.filled_at) if o.filled_at else "",
                    "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else 0,
                }
            )
        return result

    # ── 执行目标权重 ──────────────────────────────────────

    def execute_target_weights(
        self,
        target_weights: Dict[str, float],
        min_trade_value: float = 50.0,
        log_path: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        """
        计算当前持仓与目标权重的差异，执行交易使持仓趋近目标。

        Parameters
        ----------
        target_weights : dict[symbol -> weight]，权重之和 <= 1.0
        min_trade_value : 低于此金额的交易忽略（减少微小交易）
        log_path : 交易日志记录路径

        Returns
        -------
        交易记录列表
        """
        acct = self.get_account()
        equity = acct["equity"]
        current = self.get_position_weights()
        all_symbols = set(list(target_weights.keys()) + list(current.keys()))

        trades = []
        now_ts = datetime.now().isoformat(timespec="seconds")

        # 先卖后买
        sell_list = []
        buy_list = []

        for sym in all_symbols:
            cur_w = current.get(sym, 0.0)
            tgt_w = target_weights.get(sym, 0.0)
            diff_w = tgt_w - cur_w
            diff_value = diff_w * equity

            if abs(diff_value) < min_trade_value:
                continue

            if diff_value < 0:
                sell_list.append((sym, abs(diff_value)))
            else:
                buy_list.append((sym, diff_value))

        # 执行卖单
        for sym, value in sell_list:
            # 检查是否整仓清掉
            if target_weights.get(sym, 0.0) <= 0.001:
                result = self.close_position(sym)
                trades.append({"timestamp": now_ts, "symbol": sym, "side": "sell", "action": "close", **result})
            else:
                result = self.submit_notional_order(sym, value, side="sell")
                trades.append({"timestamp": now_ts, "symbol": sym, "side": "sell", "notional": value, **result})

        # 执行买单
        for sym, value in buy_list:
            result = self.submit_notional_order(sym, value, side="buy")
            trades.append({"timestamp": now_ts, "symbol": sym, "side": "buy", "notional": value, **result})

        # 记录日志
        if log_path and trades:
            df = pd.DataFrame(trades)
            header = not log_path.exists()
            df.to_csv(log_path, mode="a", header=header, index=False, encoding="utf-8")

        return trades
