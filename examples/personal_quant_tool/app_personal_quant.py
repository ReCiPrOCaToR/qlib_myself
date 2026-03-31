import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import streamlit as st


ROOT = Path("d:/My_Cursor_Project/qlib/examples/personal_quant_tool")
DEFAULT_DATA_DIR = ROOT / "cn_csv_data"
DEFAULT_CONFIG = ROOT / "config.cn.test.json"
DEFAULT_OUTPUT = ROOT / "output_cn_test"
RUN_SCRIPT = ROOT / "run_personal_quant.py"
PREP_SCRIPT = ROOT / "prepare_cn_test_data.py"
HISTORY_FILE = ROOT / "run_history.json"
RUNTIME_DIR = ROOT / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
REALTIME_PID = RUNTIME_DIR / "realtime_sim.pid"
REALTIME_LOG = RUNTIME_DIR / "realtime_sim.log"
REALTIME_SCRIPT = ROOT / "realtime_simulator.py"
MODEL_HUB_SCRIPT = ROOT / "qlib_model_hub.py"
ALPACA_TRADER_SCRIPT = ROOT / "alpaca_trader.py"
ALPACA_CONFIG = ROOT / "config.alpaca.json"
ALPACA_OUTPUT = ROOT / "alpaca_output"


def run_cmd(cmd: str) -> Tuple[int, str]:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output


def start_background(cmd: str, pid_file: Path, log_file: Path) -> bool:
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    with open(log_file, "a", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=f,
            stderr=f,
            creationflags=flags,
        )
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    return proc.pid > 0


def is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    code, out = run_cmd(f'tasklist /FI "PID eq {pid}"')
    return code == 0 and str(pid) in out


def stop_pid(pid: int) -> Tuple[int, str]:
    return run_cmd(f"taskkill /PID {pid} /T /F")


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def append_run_history(record: Dict) -> None:
    history = []
    if HISTORY_FILE.exists():
        try:
            history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(record)
    HISTORY_FILE.write_text(json.dumps(history[-200:], ensure_ascii=False, indent=2), encoding="utf-8")


def load_run_history() -> pd.DataFrame:
    if not HISTORY_FILE.exists():
        return pd.DataFrame()
    try:
        history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        df = pd.DataFrame(history)
        if not df.empty and "run_time" in df.columns:
            df["run_time"] = pd.to_datetime(df["run_time"], errors="coerce")
            df = df.sort_values("run_time", ascending=False)
        return df
    except Exception:
        return pd.DataFrame()


def risk_level(sharpe: float, max_drawdown: float) -> Tuple[str, str]:
    if sharpe >= 1.0 and max_drawdown >= -0.15:
        return "低风险", "#16a34a"
    if sharpe >= 0.3 and max_drawdown >= -0.25:
        return "中风险", "#f59e0b"
    return "高风险", "#dc2626"


def show_metrics(metrics: Dict) -> None:
    if not metrics:
        st.info("暂无 metrics.json，请先运行策略。")
        return
    sharpe = float(metrics.get("sharpe", 0))
    max_dd = float(metrics.get("max_drawdown", 0))
    level, color = risk_level(sharpe, max_dd)
    cols = st.columns(6)
    cols[0].metric("总收益", f"{metrics.get('total_return', 0):.2%}")
    cols[1].metric("CAGR", f"{metrics.get('cagr', 0):.2%}")
    cols[2].metric("年化波动", f"{metrics.get('annual_vol', 0):.2%}")
    cols[3].metric("Sharpe", f"{metrics.get('sharpe', 0):.3f}")
    cols[4].metric("最大回撤", f"{metrics.get('max_drawdown', 0):.2%}")
    cols[5].metric("胜率", f"{metrics.get('win_rate', 0):.2%}")
    st.markdown(
        f"风险等级：<span style='color:{color};font-weight:700'>{level}</span> "
        f"(基于 Sharpe 与最大回撤)",
        unsafe_allow_html=True,
    )


def apply_preset(cfg: Dict, preset_name: str) -> Dict:
    preset_map = {
        "保守": {
            "target_portfolio_vol": 0.10,
            "dd_kill_switch": 0.08,
            "max_assets": 5,
            "strategy_blend": [0.75, 0.25],
            "max_daily_loss_stop": 0.02,
            "de_risk_factor": 0.4,
        },
        "平衡": {
            "target_portfolio_vol": 0.15,
            "dd_kill_switch": 0.12,
            "max_assets": 8,
            "strategy_blend": [0.70, 0.30],
            "max_daily_loss_stop": 0.03,
            "de_risk_factor": 0.5,
        },
        "进攻": {
            "target_portfolio_vol": 0.22,
            "dd_kill_switch": 0.18,
            "max_assets": 10,
            "strategy_blend": [0.60, 0.40],
            "max_daily_loss_stop": 0.04,
            "de_risk_factor": 0.7,
        },
    }
    cfg.update(preset_map[preset_name])
    return cfg


def render_walkforward_panel(walkforward: Dict) -> None:
    st.subheader("Walk-forward 样本外诊断")
    folds = walkforward.get("folds", [])
    agg = walkforward.get("aggregate_metrics", {})
    if not folds:
        st.info("暂无 walkforward_result.json 或无有效折数。")
        return

    fold_rows = []
    for i, f in enumerate(folds, start=1):
        tm = f.get("test_metrics", {})
        fold_rows.append(
            {
                "折号": i,
                "训练区间": f.get("train_period", ""),
                "测试区间": f.get("test_period", ""),
                "测试总收益": tm.get("total_return"),
                "测试CAGR": tm.get("cagr"),
                "测试Sharpe": tm.get("sharpe"),
                "测试最大回撤": tm.get("max_drawdown"),
                "测试胜率": tm.get("win_rate"),
                "最优参数": json.dumps(f.get("best_params", {}), ensure_ascii=False),
            }
        )
    df = pd.DataFrame(fold_rows)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("折数", str(len(df)))
    c2.metric("正收益折数", f"{int((df['测试总收益'] > 0).sum())}/{len(df)}")
    c3.metric("Sharpe>0 折数", f"{int((df['测试Sharpe'] > 0).sum())}/{len(df)}")
    c4.metric("回撤<-10% 折数", f"{int((df['测试最大回撤'] < -0.10).sum())}/{len(df)}")

    if agg:
        st.markdown("**样本外汇总（拼接净值）**")
        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.metric("总收益", f"{agg.get('total_return', 0):.2%}")
        ac2.metric("CAGR", f"{agg.get('cagr', 0):.2%}")
        ac3.metric("Sharpe", f"{agg.get('sharpe', 0):.3f}")
        ac4.metric("最大回撤", f"{agg.get('max_drawdown', 0):.2%}")

    st.markdown("**按折表现对比**")
    metric_map = {
        "测试总收益": "测试总收益",
        "测试CAGR": "测试CAGR",
        "测试Sharpe": "测试Sharpe",
        "测试最大回撤": "测试最大回撤",
    }
    sel = st.selectbox("选择对比指标", options=list(metric_map.keys()), key="wf_metric_select")
    plot_df = df[["折号", metric_map[sel]]].copy().set_index("折号")
    st.bar_chart(plot_df, height=220)

    st.markdown("**按折明细表（可筛选）**")
    show_df = df.copy()
    for col in ["测试总收益", "测试CAGR", "测试最大回撤", "测试胜率"]:
        show_df[col] = show_df[col].map(lambda x: f"{x:.2%}" if pd.notna(x) else "-")
    show_df["测试Sharpe"] = show_df["测试Sharpe"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
    st.dataframe(show_df, use_container_width=True, hide_index=True)


def render_realtime_panel(output_dir: Path, conda_env: str, data_dir: str, config_path: str) -> None:
    st.subheader("实时模拟盘（准实时）")
    rt_dir = output_dir / "realtime"
    state_file = rt_dir / "account_state.json"
    trade_file = rt_dir / "trade_log.csv"
    curve_file = rt_dir / "equity_curve.csv"

    pid = 0
    if REALTIME_PID.exists():
        try:
            pid = int(REALTIME_PID.read_text(encoding="utf-8").strip())
        except Exception:
            pid = 0
    running = is_pid_running(pid) if pid > 0 else False
    if pid > 0 and not running and REALTIME_PID.exists():
        REALTIME_PID.unlink()

    c1, c2, c3 = st.columns([1, 1, 2])
    interval = c1.number_input("轮询秒数", min_value=5, max_value=3600, value=30, step=5)
    if running:
        c2.success(f"运行中 PID={pid}")
    else:
        c2.info("未运行")

    if c3.button("启动实时模拟", disabled=running, use_container_width=True):
        cmd = (
            f'conda run -n {conda_env} python "{REALTIME_SCRIPT}" '
            f'--data_dir "{Path(data_dir)}" '
            f'--config "{Path(config_path)}" '
            f'--output_dir "{output_dir}" '
            f"--interval_sec {int(interval)}"
        )
        ok = start_background(cmd, REALTIME_PID, REALTIME_LOG)
        if ok:
            st.success("已启动后台实时模拟")
            st.rerun()
        else:
            st.error("启动失败")

    if st.button("停止实时模拟", disabled=not running, use_container_width=True):
        code, out = stop_pid(pid)
        st.code(out, language="text")
        if code == 0:
            if REALTIME_PID.exists():
                REALTIME_PID.unlink()
            st.success("已停止")
            st.rerun()
        else:
            st.error("停止失败")

    if state_file.exists():
        state = load_json(state_file)
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("当前净值", f"{float(state.get('equity', 0)):.2f}")
        rc2.metric("现金", f"{float(state.get('cash', 0)):.2f}")
        rc3.metric("持仓数", str(len(state.get("positions", {}))))
        rc4.metric("最近更新时间", str(state.get("updated_at", "-")))
        pos = state.get("positions", {})
        if pos:
            rows = [{"symbol": k, "shares": v} for k, v in pos.items()]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("当前无持仓")
    else:
        st.info("暂无账户状态，请先启动实时模拟。")

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**实时净值曲线**")
        if curve_file.exists():
            curve = pd.read_csv(curve_file)
            if {"timestamp", "equity"}.issubset(set(curve.columns)):
                curve["timestamp"] = pd.to_datetime(curve["timestamp"])
                st.line_chart(curve.set_index("timestamp")[["equity"]], height=240)
        else:
            st.info("暂无 equity_curve.csv")
    with cc2:
        st.markdown("**最近交易（最多50条）**")
        if trade_file.exists():
            trades = pd.read_csv(trade_file).tail(50)
            st.dataframe(trades, use_container_width=True, hide_index=True)
        else:
            st.info("暂无 trade_log.csv")

    with st.expander("后台日志（最近80行）", expanded=False):
        if REALTIME_LOG.exists():
            lines = REALTIME_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
            st.code("\n".join(lines[-80:]), language="text")
        else:
            st.info("暂无日志")


def render_qlib_model_hub_panel(output_dir: Path, conda_env: str) -> None:
    st.subheader("Qlib 全模型接入中心")
    registry_path = output_dir / "qlib_model_registry.json"
    runs_path = output_dir / "qlib_model_runs.json"

    c1, c2 = st.columns(2)
    if c1.button("发现全部模型配置", use_container_width=True, disabled=st.session_state.running):
        st.session_state.running = True
        cmd = (
            f'conda run -n {conda_env} python "{MODEL_HUB_SCRIPT}" '
            f'--action discover --output_dir "{output_dir}" --conda_env {conda_env}'
        )
        code, out = run_cmd(cmd)
        st.code(out, language="text")
        st.session_state.running = False
        if code == 0:
            st.success("模型发现完成")
            st.rerun()
        else:
            st.error("模型发现失败")

    registry = load_json(registry_path) if registry_path.exists() else []
    model_ids = [m.get("model_id", "") for m in registry]
    selected = c2.multiselect(
        "选择要运行的模型（留空表示 all）",
        options=model_ids,
        default=[],
    )

    timeout_sec = st.number_input("单模型超时(秒)", min_value=300, max_value=7200, value=1800, step=300)
    if st.button("运行选中模型", type="primary", use_container_width=True, disabled=st.session_state.running):
        st.session_state.running = True
        models_arg = "all" if not selected else ",".join(selected)
        cmd = (
            f'conda run -n {conda_env} python "{MODEL_HUB_SCRIPT}" '
            f'--action run --output_dir "{output_dir}" --conda_env {conda_env} '
            f'--models "{models_arg}" --timeout_sec {int(timeout_sec)}'
        )
        code, out = run_cmd(cmd)
        st.code(out, language="text")
        st.session_state.running = False
        if code == 0:
            st.success("模型运行任务完成")
            st.rerun()
        else:
            st.error("模型运行任务失败（可能部分模型已输出结果）")

    if registry:
        st.markdown(f"已发现模型配置数：**{len(registry)}**")
    else:
        st.info("尚未发现模型，先点“发现全部模型配置”。")

    if runs_path.exists():
        runs = load_json(runs_path)
        if isinstance(runs, list) and runs:
            rdf = pd.DataFrame(runs)
            succ = int((rdf["status"] == "success").sum()) if "status" in rdf.columns else 0
            fail = int((rdf["status"] == "failed").sum()) if "status" in rdf.columns else 0
            timeout = int((rdf["status"] == "timeout").sum()) if "status" in rdf.columns else 0
            s1, s2, s3 = st.columns(3)
            s1.metric("成功", succ)
            s2.metric("失败", fail)
            s3.metric("超时", timeout)

            rows = []
            for r in runs:
                m = r.get("metrics", {})
                rows.append(
                    {
                        "model_id": r.get("model_id"),
                        "status": r.get("status"),
                        "annualized_return": m.get("annualized_return"),
                        "information_ratio": m.get("information_ratio"),
                        "max_drawdown": m.get("max_drawdown"),
                        "return_code": r.get("return_code"),
                    }
                )
            score_df = pd.DataFrame(rows)
            if not score_df.empty:
                score_df["annualized_return"] = pd.to_numeric(score_df["annualized_return"], errors="coerce")
                score_df["information_ratio"] = pd.to_numeric(score_df["information_ratio"], errors="coerce")
                score_df["max_drawdown"] = pd.to_numeric(score_df["max_drawdown"], errors="coerce")
                score_df["score"] = score_df["information_ratio"].fillna(-99) - score_df["max_drawdown"].abs().fillna(9)
                leaderboard = score_df.sort_values("score", ascending=False)
                st.markdown("**模型排行榜（基于日志解析指标）**")
                st.dataframe(leaderboard, use_container_width=True, hide_index=True)

            with st.expander("查看最近模型日志尾部", expanded=False):
                pick = st.selectbox(
                    "选择模型日志",
                    options=[r.get("model_id", "") for r in runs],
                    key="model_log_picker",
                )
                rec = next((r for r in runs if r.get("model_id") == pick), None)
                if rec:
                    st.code(rec.get("log_tail", ""), language="text")
        else:
            st.info("暂无模型运行记录。")
    else:
        st.info("暂无 qlib_model_runs.json。")


def render_alpaca_panel(conda_env: str) -> None:
    """Alpaca Paper Trading 自动交易控制面板。"""
    st.subheader("🇺🇸 Alpaca Paper Trading — ML 驱动自动交易")

    # 读取配置
    alpaca_cfg = load_json(ALPACA_CONFIG) if ALPACA_CONFIG.exists() else {}
    if not alpaca_cfg:
        st.warning("未找到 config.alpaca.json，请先创建配置文件。")
        return

    alpaca_out = Path(alpaca_cfg.get("output_dir", str(ALPACA_OUTPUT)))

    # --- 账户状态 ---
    acct_col, pos_col = st.columns([1, 1])
    with acct_col:
        st.markdown("**账户状态**")
        last_cycle = load_json(alpaca_out / "last_cycle_result.json")
        acct = last_cycle.get("account", {})
        if acct:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("净值", f"${acct.get('equity', 0):,.2f}")
            a2.metric("现金", f"${acct.get('cash', 0):,.2f}")
            a3.metric("购买力", f"${acct.get('buying_power', 0):,.2f}")
            a4.metric("状态", acct.get("status", "-"))
        else:
            st.info("暂无账户数据，请先执行交易周期。")

    with pos_col:
        st.markdown("**最新交易周期结果**")
        if last_cycle:
            r1, r2, r3 = st.columns(3)
            r1.metric("状态", last_cycle.get("status", "-"))
            r2.metric("换手率", f"{last_cycle.get('turnover', 0):.2%}")
            r3.metric("交易数", str(last_cycle.get("trade_count", 0)))
            reason = last_cycle.get("rebalance_reason", "")
            if reason:
                st.caption(f"触发原因: {reason}")
        else:
            st.info("暂无周期结果")

    # --- 一键操作 ---
    st.markdown("---")
    op1, op2, op3, op4 = st.columns(4)

    if op1.button("📡 查询账户", use_container_width=True, disabled=st.session_state.running):
        st.session_state.running = True
        cmd = (
            f'conda run -n {conda_env} python "{ALPACA_TRADER_SCRIPT}" '
            f'--config "{ALPACA_CONFIG}" --action status'
        )
        code, out = run_cmd(cmd)
        st.code(out, language="text")
        st.session_state.running = False
        if code == 0:
            st.success("查询完成")
            st.rerun()

    if op2.button("🚀 执行交易周期", type="primary", use_container_width=True, disabled=st.session_state.running):
        st.session_state.running = True
        progress = st.progress(0, text="正在执行交易周期...")
        cmd = (
            f'conda run -n {conda_env} python "{ALPACA_TRADER_SCRIPT}" '
            f'--config "{ALPACA_CONFIG}" --action cycle'
        )
        progress.progress(10, text="拉取数据 + 计算因子 + ML预测...")
        code, out = run_cmd(cmd)
        progress.progress(100, text="交易周期完成")
        st.code(out, language="text")
        st.session_state.running = False
        if code == 0:
            st.success("交易周期执行完成")
            st.rerun()
        else:
            st.error("执行失败")

    if op3.button("🔴 清仓所有", use_container_width=True, disabled=st.session_state.running):
        st.session_state.running = True
        cmd = (
            f'conda run -n {conda_env} python "{ALPACA_TRADER_SCRIPT}" '
            f'--config "{ALPACA_CONFIG}" --action close_all'
        )
        code, out = run_cmd(cmd)
        st.code(out, language="text")
        st.session_state.running = False
        if code == 0:
            st.success("已清仓")
            st.rerun()

    if op4.button("🔄 刷新面板", use_container_width=True):
        st.rerun()

    # --- 目标权重 ---
    if last_cycle:
        tw_col, ts_col = st.columns([1, 1])
        with tw_col:
            st.markdown("**目标权重**")
            tw = last_cycle.get("target_weights", {})
            if tw:
                tw_df = pd.DataFrame(
                    [{"symbol": k, "weight": f"{v:.2%}"} for k, v in sorted(tw.items(), key=lambda x: -x[1])]
                )
                st.dataframe(tw_df, use_container_width=True, hide_index=True)
            else:
                st.info("暂无目标权重")

        with ts_col:
            st.markdown("**Top 信号分数**")
            ts = last_cycle.get("top_scores", {})
            if ts:
                ts_df = pd.DataFrame(
                    [{"symbol": k, "score": f"{v:.4f}"} for k, v in sorted(ts.items(), key=lambda x: -x[1])]
                )
                st.dataframe(ts_df, use_container_width=True, hide_index=True)
            else:
                st.info("暂无信号分数")

    # --- 净值曲线 ---
    equity_csv = alpaca_out / "alpaca_equity.csv"
    if equity_csv.exists():
        st.markdown("**Alpaca 账户净值曲线**")
        eq = pd.read_csv(equity_csv)
        if "timestamp" in eq.columns and "equity" in eq.columns:
            eq["timestamp"] = pd.to_datetime(eq["timestamp"])
            st.line_chart(eq.set_index("timestamp")[["equity"]], height=260)

    # --- 交易流水 ---
    trade_csv = alpaca_out / "alpaca_trades.csv"
    if trade_csv.exists():
        st.markdown("**最近交易记录（最多 50 条）**")
        trades = pd.read_csv(trade_csv).tail(50)
        st.dataframe(trades, use_container_width=True, hide_index=True)

    # --- ML 模型信息 ---
    model_dir = Path(alpaca_cfg.get("ml_model", {}).get("model_dir", str(ROOT / "ml_models")))
    train_log_path = model_dir / "train_log.json"
    if train_log_path.exists():
        with st.expander("ML 模型训练信息", expanded=False):
            tlog = load_json(train_log_path)
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("训练样本", str(tlog.get("train_samples", "-")))
            t2.metric("验证 IC", f"{tlog.get('valid_ic', 0):.4f}")
            t3.metric("最佳迭代", str(tlog.get("best_iteration", "-")))
            t4.metric("训练时间", str(tlog.get("trained_at", "-")))
            st.json(tlog, expanded=False)

    # --- 特征重要性 ---
    fi_path = model_dir / "feature_importance.csv"
    if fi_path.exists():
        with st.expander("特征重要性 Top 20", expanded=False):
            fi = pd.read_csv(fi_path, index_col=0, header=None).squeeze()
            fi = fi.sort_values(ascending=False).head(20)
            st.bar_chart(fi, height=300)

    # --- Trader state ---
    state_path = alpaca_out / "trader_state.json"
    if state_path.exists():
        with st.expander("交易调度器状态", expanded=False):
            st.json(load_json(state_path), expanded=True)


def main() -> None:
    st.set_page_config(page_title="个人量化工具控制台", layout="wide")
    st.title("个人量化工具控制台")
    st.caption("基于 Qlib 数据的回测/调参/样本外验证 + Alpaca Paper Trading 一体化页面")
    if "running" not in st.session_state:
        st.session_state.running = False

    with st.sidebar:
        st.subheader("运行配置")
        conda_env = st.text_input("Conda 环境名", value="Qlib")
        data_dir = st.text_input("数据目录", value=str(DEFAULT_DATA_DIR))
        config_path = st.text_input("配置文件", value=str(DEFAULT_CONFIG))
        output_dir = st.text_input("输出目录", value=str(DEFAULT_OUTPUT))
        mode = st.selectbox("运行模式", options=["all", "backtest", "tune", "walkforward"], index=0)

        st.markdown("---")
        st.subheader("参数快捷调整")
        cfg_file = Path(config_path)
        cfg = load_json(cfg_file)
        if cfg:
            preset = st.radio("参数模板", ["保守", "平衡", "进攻"], horizontal=True, index=1)
            if st.button("应用参数模板", use_container_width=True, disabled=st.session_state.running):
                cfg = apply_preset(cfg, preset)
                cfg_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
                st.success(f"已应用 {preset} 模板并保存")
                st.rerun()

            cfg["target_portfolio_vol"] = st.slider(
                "目标组合波动 target_portfolio_vol", 0.05, 0.35, float(cfg.get("target_portfolio_vol", 0.18)), 0.01
            )
            cfg["dd_kill_switch"] = st.slider(
                "回撤熔断 dd_kill_switch", 0.05, 0.30, float(cfg.get("dd_kill_switch", 0.12)), 0.01
            )
            cfg["max_assets"] = st.slider("最大持仓数 max_assets", 1, 20, int(cfg.get("max_assets", 8)), 1)
            trend_default, rev_default = cfg.get("strategy_blend", [0.7, 0.3])
            trend_w = st.slider("动量权重", 0.0, 1.0, float(trend_default), 0.05)
            cfg["strategy_blend"] = [trend_w, round(1.0 - trend_w, 4)]

            if st.button("保存配置", use_container_width=True, disabled=st.session_state.running):
                cfg_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
                st.success(f"配置已保存: {cfg_file}")

        st.markdown("---")
        if st.button("1) 准备 CN 测试数据", use_container_width=True, disabled=st.session_state.running):
            st.session_state.running = True
            progress = st.progress(0, text="正在准备测试数据...")
            cmd = f'conda run -n {conda_env} python "{PREP_SCRIPT}"'
            progress.progress(20, text="启动数据准备脚本...")
            code, out = run_cmd(cmd)
            progress.progress(100, text="数据准备任务结束")
            st.code(out, language="text")
            if code == 0:
                st.success("数据准备完成")
            else:
                st.error("数据准备失败")
            st.session_state.running = False

        if st.button("2) 运行策略", type="primary", use_container_width=True, disabled=st.session_state.running):
            st.session_state.running = True
            progress = st.progress(0, text="正在运行策略...")
            cmd = (
                f'conda run -n {conda_env} python "{RUN_SCRIPT}" '
                f'--data_dir "{Path(data_dir)}" '
                f'--config "{Path(config_path)}" '
                f'--output_dir "{Path(output_dir)}" '
                f"--mode {mode}"
            )
            progress.progress(15, text="已启动策略脚本...")
            code, out = run_cmd(cmd)
            progress.progress(95, text="脚本执行完成，正在加载输出...")
            st.code(out, language="text")
            if code == 0:
                st.success("运行完成")
            else:
                st.error("运行失败")
            progress.progress(100, text="任务结束")
            metrics_after_run = load_json(Path(output_dir) / "metrics.json")
            run_record = {
                "run_time": datetime.now().isoformat(timespec="seconds"),
                "mode": mode,
                "return_code": code,
                "output_dir": str(Path(output_dir)),
                "total_return": metrics_after_run.get("total_return"),
                "cagr": metrics_after_run.get("cagr"),
                "sharpe": metrics_after_run.get("sharpe"),
                "max_drawdown": metrics_after_run.get("max_drawdown"),
            }
            append_run_history(run_record)
            st.session_state.running = False

        if st.button("3) 刷新结果面板", use_container_width=True, disabled=st.session_state.running):
            st.rerun()

    out = Path(output_dir)
    metrics = load_json(out / "metrics.json")
    tuning = load_json(out / "tuning_result.json")
    whitelist = load_json(out / "live_param_whitelist.json")
    walkforward = load_json(out / "walkforward_result.json")

    st.subheader("核心指标")
    show_metrics(metrics)

    render_alpaca_panel(conda_env=conda_env)

    render_qlib_model_hub_panel(
        output_dir=out,
        conda_env=conda_env,
    )

    render_realtime_panel(
        output_dir=out,
        conda_env=conda_env,
        data_dir=data_dir,
        config_path=config_path,
    )

    left, right = st.columns([2, 1])
    with left:
        st.subheader("净值曲线（全样本）")
        portfolio_path = out / "portfolio.csv"
        if portfolio_path.exists():
            pf = pd.read_csv(portfolio_path)
            if {"date", "equity"}.issubset(set(pf.columns)):
                pf["date"] = pd.to_datetime(pf["date"])
                st.line_chart(pf.set_index("date")[["equity"]], height=280)
            else:
                st.warning("portfolio.csv 缺少 date/equity 列。")
        else:
            st.info("暂无 portfolio.csv")

        wf_pf_path = out / "walkforward_portfolio.csv"
        st.subheader("样本外净值曲线")
        if wf_pf_path.exists():
            wpf = pd.read_csv(wf_pf_path)
            if {"date", "equity"}.issubset(set(wpf.columns)):
                wpf["date"] = pd.to_datetime(wpf["date"])
                st.line_chart(wpf.set_index("date")[["equity"]], height=240)
        else:
            st.info("暂无 walkforward_portfolio.csv")

    with right:
        st.subheader("调参摘要")
        best_params = tuning.get("best_cfg_updates", {})
        if best_params:
            st.json(best_params, expanded=False)
        else:
            st.info("暂无调参结果")

        st.subheader("白名单")
        if whitelist:
            st.metric("入选组合数", f"{whitelist.get('selected_count', 0)}/{whitelist.get('total_trials', 0)}")
            selected = whitelist.get("selected", [])
            if selected:
                rows = []
                for item in selected[:20]:
                    m = item.get("metrics", {})
                    rows.append(
                        {
                            "score": item.get("score"),
                            "sharpe": m.get("sharpe"),
                            "max_drawdown": m.get("max_drawdown"),
                            "params": json.dumps(item.get("params", {}), ensure_ascii=False),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("暂无白名单结果")
        st.markdown("**风险色标说明**")
        st.markdown("- 绿色：低风险（Sharpe 高、回撤可控）")
        st.markdown("- 黄色：中风险（收益风险均衡）")
        st.markdown("- 红色：高风险（Sharpe 低或回撤偏大）")

    st.subheader("稳健性热力图")
    heatmap = out / "stability_heatmap.png"
    if heatmap.exists():
        st.image(str(heatmap), use_container_width=True)
    else:
        st.info("暂无 stability_heatmap.png")

    render_walkforward_panel(walkforward)

    st.subheader("输出文件")
    if out.exists():
        files = [{"file": p.name, "size_kb": round(p.stat().st_size / 1024, 2)} for p in sorted(out.glob("*")) if p.is_file()]
        if files:
            st.dataframe(pd.DataFrame(files), use_container_width=True, hide_index=True)
        else:
            st.info("输出目录为空。")
    else:
        st.warning(f"输出目录不存在: {out}")

    st.subheader("运行历史面板")
    hist = load_run_history()
    if hist.empty:
        st.info("暂无运行历史，先执行一次“运行策略”。")
    else:
        view_cols = [
            c
            for c in ["run_time", "mode", "return_code", "total_return", "cagr", "sharpe", "max_drawdown", "output_dir"]
            if c in hist.columns
        ]
        show_df = hist[view_cols].copy()
        for col in ["total_return", "cagr", "max_drawdown"]:
            if col in show_df.columns:
                show_df[col] = show_df[col].map(lambda x: f"{x:.2%}" if pd.notna(x) else "-")
        if "sharpe" in show_df.columns:
            show_df["sharpe"] = show_df["sharpe"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        trend_df = hist.dropna(subset=["run_time"]).sort_values("run_time")
        metric_options = [m for m in ["sharpe", "total_return", "cagr", "max_drawdown"] if m in trend_df.columns]
        if metric_options:
            selected_metric = st.selectbox("历史指标趋势", options=metric_options, index=0)
            chart_df = trend_df[["run_time", selected_metric]].dropna()
            if not chart_df.empty:
                chart_df = chart_df.set_index("run_time")
                st.line_chart(chart_df, height=220)

        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("清空运行历史", use_container_width=True, disabled=st.session_state.running):
                if HISTORY_FILE.exists():
                    HISTORY_FILE.unlink()
                st.success("运行历史已清空")
                st.rerun()
        with c2:
            st.download_button(
                "下载运行历史 JSON",
                data=HISTORY_FILE.read_text(encoding="utf-8") if HISTORY_FILE.exists() else "[]",
                file_name="run_history.json",
                mime="application/json",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
