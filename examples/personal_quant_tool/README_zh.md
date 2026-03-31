# 个人量化工具（稳健迭代版）

这个工具基于本仓库技术栈，提供一个可运行、可回测、可迭代优化的个人量化研究模板。

## 目标定位

- 不是“保证稳定盈利”的承诺系统（任何策略都无法保证永远盈利）。
- 是一个帮助你持续逼近稳定盈利的工程化框架：
  - 多策略组合（动量 + 短周期均值回归）
  - 趋势过滤（市场/标的双过滤）
  - 波动率约束与持仓上限
  - 换手限制与交易成本建模
  - 回撤熔断 + 冷却期
  - 单日亏损暂停 + 连续亏损自动降风险
  - 自动参数搜索 + 滚动样本外验证（walk-forward）
  - **基于 Alpha158 最新因子的 LightGBM 截面打分增强预测**
  - **直接打通 Alpaca 实盘纸面交易 (Paper Trading) API，实现自动化订单**

## 数据格式

将所有标的日线 CSV 放入一个目录，文件名即标的代码（如 `SPY.csv`、`QQQ.csv`）。

每个 CSV 至少包含两列：

- `date`（日期）
- `close`（收盘价）

示例：

```csv
date,close
2020-01-02,324.87
2020-01-03,322.41
```

## 快速使用

在 `qlib` 项目根目录执行：

```bash
python examples/personal_quant_tool/run_personal_quant.py ^
  --data_dir D:\your_data\etf_daily ^
  --config examples/personal_quant_tool/config.example.json ^
  --output_dir examples/personal_quant_tool/output ^
  --mode all
```

> Windows PowerShell 也可写成一行。

## 可视化前端页面（推荐）

新增了一个交互式页面：`app_personal_quant.py`

主要功能：

- 参数面板（可直接改并保存配置）
- 参数模板（保守 / 平衡 / 进攻 一键应用）
- 一键按钮：准备数据 / 运行策略 / 刷新结果
- 运行进度条与运行中按钮禁用，避免重复触发
- 核心指标卡片、净值曲线、样本外净值曲线
- 风险等级色标（绿/黄/红）
- 调参最优参数、白名单表格、稳健性热力图
- 运行历史面板（时间、模式、收益、Sharpe、回撤）
- Walk-forward 诊断面板（按折统计、对比图、明细表）
- 输出文件清单
- **新增：Alpaca 实盘量化面板**（实时净值、交易状态、智能 ML 当日预测目标、特征重要性排行等）
- 实时模拟盘面板（本地准实时，面向 CSV 轮询）
- Qlib 全模型接入中心（发现模型、批量运行、排行榜、日志查看）

启动命令（在 `qlib` 根目录）：

```bash
conda run -n Qlib streamlit run "examples/personal_quant_tool/app_personal_quant.py"
```

启动后在浏览器打开终端提示的本地地址（通常是 `http://localhost:8501`）。

## 实时模拟盘（准实时）

页面内新增“实时模拟盘（准实时）”区域：

- 一键启动/停止后台模拟进程
- 设置轮询秒数（默认 30s）
- 实时查看账户净值、现金、持仓
- 查看实时净值曲线与最近交易流水
- 查看后台日志（用于排查）

说明：当前为“准实时”模拟，基于你本地数据目录里的最新 CSV 行情轮询计算，并非券商逐笔实盘撮合。

## Alpaca 实盘交易与 ML 深度预测 (美股)

本次工具升级集成了强大的机器学习模型（移植了 Qlib 排名第一梯队的 *Alpha158 + LightGBM* 思路）以及直接连接美国市场的纸面交易。

核心文件构成：
- `config.alpaca.json`：实盘配置文件，内含 API Keys 和默认选股池（主要包含高流动性 ETF 和大型科技股）。
- `alpha_engine.py`：完全脱离 Qlib 数据格式的纯 Pandas 因子计算器，实时提取 158 个有效特征。
- `ml_predictor.py`：对历史数据进行自动滚动训练（Rolling Train）并给出当天的最新截面择股分数。
- `alpaca_trader.py`：策略调度器与交易执行内核。它会通过 **动态再平衡（Regime-Based）** 控制手续费和滑点。在大盘崩溃时（如破均线或暴跌），其内置的**回撤熔断器**会切断所有风险资产头寸，强行切换至 TLT（长债）、IEF（中债）、GLD（黄金）的防御模式。

**使用实盘功能：**
1. 请进入 Streamlit 网页版中的 `🇺🇸 Alpaca Paper Trading` 区域。
2. 您可以实时点击 `查询账户` 和 `执行交易周期` 控制策略运作。
3. 如果您希望策略 24 小时无人值守运行，请在您的系统设定一个每日定时任务（Cron）：
   ```bash
   conda run -n Qlib python examples/personal_quant_tool/alpaca_trader.py --config examples/personal_quant_tool/config.alpaca.json --action cycle
   ```

## Qlib 全模型接入中心

页面内新增 “Qlib 全模型接入中心”：

- 点击“发现全部模型配置”自动扫描 `examples/benchmarks` 下全部 `workflow_config*.yaml`
- 支持多选运行（不选即 all）
- 每个模型可设置超时秒数，避免单模型卡死
- 自动输出运行结果与排行榜（基于日志解析到的年化收益/IR/回撤）
- 支持查看每个模型最近日志尾部，便于定位依赖缺失或训练失败

`--mode` 支持：

- `backtest`：只跑单次回测
- `tune`：只跑参数搜索
- `walkforward`：只跑滚动样本外验证
- `all`：全部执行（推荐）

## 输出结果

运行完成后生成：

- `portfolio.csv`：组合净值、日收益、换手率、成本
- `weights.csv`：每日持仓权重
- `metrics.json`：核心指标（总收益、CAGR、波动、Sharpe、最大回撤、胜率）
- `tuning_result.json`：参数搜索结果（含最优参数与全部试验）
- `stability_heatmap.png`：参数稳健性热力图（默认横轴波动率目标，纵轴回撤熔断）
- `live_param_whitelist.json`：可实盘参数白名单（按 Sharpe/回撤门限筛选）
- `walkforward_result.json`：各折样本外表现与汇总指标
- `walkforward_portfolio.csv`：滚动样本外拼接净值曲线

## 参数建议（从保守开始）

- `target_portfolio_vol`: `0.12 ~ 0.18`
- `max_weight_per_asset`: `0.2 ~ 0.35`
- `dd_kill_switch`: `0.08 ~ 0.15`
- `max_assets`: `3 ~ 8`

先用保守参数跑长周期（10年以上）和多市场阶段，再逐步优化。

## 落地到“稳定盈利”的关键流程

1. **先求稳**：控制回撤和波动，不先追求收益峰值。
2. **滚动验证**：按年份做 walk-forward，避免只在单一区间有效。
3. **参数抗扰动**：参数上下浮动后，收益和回撤不应剧烈恶化。
4. **交易成本真实化**：滑点、手续费和流动性约束必须偏保守。
5. **实盘风控开关**：配置单日亏损暂停、连续亏损降风险。
6. **小资金实盘验证**：先 paper trade，再小资金，最后逐步放大。

## 白名单筛选逻辑

默认在配置里使用：

- 先取调参结果得分前 `top_pct` 的参数组合
- 再筛选 `Sharpe >= min_sharpe`
- 且 `MaxDrawdown >= max_drawdown_limit`（例如 `-0.2`）

最终输出到 `live_param_whitelist.json`，建议只从白名单里选择参数进入模拟盘/小资金实盘。

