import argparse
import json
import os
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

from run_personal_quant import load_price_matrix, read_config, run_backtest


def load_state(path: Path, initial_cash: float) -> Dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "cash": initial_cash,
        "positions": {},
        "last_prices": {},
        "equity": initial_cash,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_state(path: Path, state: Dict) -> None:
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def current_equity(state: Dict, prices: pd.Series) -> float:
    cash = float(state.get("cash", 0.0))
    positions = state.get("positions", {})
    mv = 0.0
    for symbol, shares in positions.items():
        px = float(prices.get(symbol, 0.0))
        mv += float(shares) * px
    return cash + mv


def append_trade(log_path: Path, row: Dict) -> None:
    df = pd.DataFrame([row])
    header = not log_path.exists()
    df.to_csv(log_path, mode="a", header=header, index=False, encoding="utf-8")


def append_equity(curve_path: Path, row: Dict) -> None:
    df = pd.DataFrame([row])
    header = not curve_path.exists()
    df.to_csv(curve_path, mode="a", header=header, index=False, encoding="utf-8")


RUNNING = True


def _handle_stop(_sig, _frame) -> None:
    global RUNNING
    RUNNING = False


def main() -> None:
    parser = argparse.ArgumentParser(description="准实时模拟盘引擎")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--interval_sec", type=int, default=30)
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    output_dir = Path(args.output_dir).resolve()
    rt_dir = output_dir / "realtime"
    rt_dir.mkdir(parents=True, exist_ok=True)

    pid_file = rt_dir / "sim.pid"
    state_file = rt_dir / "account_state.json"
    trade_log = rt_dir / "trade_log.csv"
    equity_curve = rt_dir / "equity_curve.csv"

    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    cfg = read_config(Path(args.config).resolve())
    state = load_state(state_file, cfg.initial_cash)

    print(f"[realtime] started pid={os.getpid()}")
    print(f"[realtime] data_dir={args.data_dir}")
    print(f"[realtime] interval_sec={args.interval_sec}")

    while RUNNING:
        try:
            prices = load_price_matrix(Path(args.data_dir).resolve())
            bt = run_backtest(prices, cfg)
            target_w = bt["weights"].iloc[-1]
            latest_px = prices.iloc[-1]
            now_ts = datetime.now().isoformat(timespec="seconds")

            equity_before = current_equity(state, latest_px)
            positions = state.get("positions", {})
            cash = float(state.get("cash", 0.0))

            for symbol in latest_px.index:
                px = float(latest_px[symbol])
                if px <= 0:
                    continue
                target_value = equity_before * float(target_w.get(symbol, 0.0))
                target_shares = int(target_value // px)
                curr_shares = int(positions.get(symbol, 0))
                delta = target_shares - curr_shares
                if delta == 0:
                    continue
                trade_value = delta * px
                fee = abs(trade_value) * (cfg.fee_rate + cfg.slippage_rate)
                cash = cash - trade_value - fee
                positions[symbol] = curr_shares + delta
                append_trade(
                    trade_log,
                    {
                        "timestamp": now_ts,
                        "symbol": symbol,
                        "delta_shares": delta,
                        "price": px,
                        "trade_value": trade_value,
                        "fee": fee,
                    },
                )

            state["positions"] = {k: int(v) for k, v in positions.items() if int(v) != 0}
            state["cash"] = cash
            state["last_prices"] = {k: float(v) for k, v in latest_px.to_dict().items()}
            state["equity"] = current_equity(state, latest_px)
            save_state(state_file, state)
            append_equity(
                equity_curve,
                {
                    "timestamp": now_ts,
                    "equity": state["equity"],
                    "cash": state["cash"],
                    "position_count": len(state["positions"]),
                },
            )
            print(f"[realtime] tick={now_ts} equity={state['equity']:.2f} positions={len(state['positions'])}")
        except Exception as exc:
            print(f"[realtime][error] {exc}")

        slept = 0
        while RUNNING and slept < args.interval_sec:
            time.sleep(1)
            slept += 1

    if pid_file.exists():
        pid_file.unlink()
    print("[realtime] stopped")


if __name__ == "__main__":
    main()
