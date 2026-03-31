"""
ML 预测引擎 —— LightGBM 截面收益预测。

借鉴 Qlib benchmarks 中 LightGBM (Alpha158) 的超参数与训练范式：
- 滚动窗口训练
- 截面 ZScore 标签
- 多模型简单集成
"""

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb

    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from alpha_engine import (
    combine_factors_panel,
    compute_alpha158_multi,
    cross_sectional_zscore,
)


# ── Qlib LightGBM 最优超参数 ────────────────────────────
DEFAULT_LGB_PARAMS = {
    "objective": "regression",
    "metric": "mse",
    "learning_rate": 0.05,
    "num_leaves": 128,
    "max_depth": 8,
    "colsample_bytree": 0.88,
    "subsample": 0.88,
    "lambda_l1": 205.0,
    "lambda_l2": 580.0,
    "min_child_samples": 20,
    "verbosity": -1,
    "n_jobs": -1,
    "seed": 42,
}

FORWARD_DAYS = 5  # 预测未来 N 日收益


def _build_label(
    close_panel: pd.DataFrame,
    forward_days: int = FORWARD_DAYS,
) -> pd.Series:
    """
    计算未来 N 日收益率并做截面 ZScore 标准化。

    close_panel: index=date, columns=symbols (close prices)
    Returns: Series with MultiIndex(date, symbol)
    """
    fwd_ret = close_panel.shift(-forward_days) / close_panel - 1
    # stack to panel
    label = fwd_ret.stack()
    label.index.names = ["date", "symbol"]
    label.name = "label"
    # cross-sectional zscore
    grouped = label.groupby(level="date")
    mean = grouped.transform("mean")
    std = grouped.transform("std")
    label_z = (label - mean) / (std + 1e-12)
    return label_z


class MLPredictor:
    """LightGBM 截面收益预测器。"""

    def __init__(
        self,
        lgb_params: Optional[Dict[str, Any]] = None,
        forward_days: int = FORWARD_DAYS,
        train_days: int = 252,
        valid_days: int = 63,
        n_rounds: int = 500,
        early_stop: int = 50,
        model_dir: Optional[Path] = None,
    ):
        if not HAS_LGB:
            raise ImportError("lightgbm is required: pip install lightgbm")
        self.params = {**DEFAULT_LGB_PARAMS, **(lgb_params or {})}
        self.forward_days = forward_days
        self.train_days = train_days
        self.valid_days = valid_days
        self.n_rounds = n_rounds
        self.early_stop = early_stop
        self.model_dir = model_dir
        self.model: Optional[lgb.Booster] = None
        self.feature_names: List[str] = []
        self.feature_importance: Optional[pd.Series] = None
        self.train_log: Dict[str, Any] = {}

    # ── 训练 ──────────────────────────────────────────────

    def train(
        self,
        factor_panel: pd.DataFrame,
        close_prices: pd.DataFrame,
        train_end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        在训练窗口上训练 LightGBM 模型。

        factor_panel: MultiIndex(date, symbol)，因子矩阵
        close_prices: index=date, columns=symbol，收盘价
        train_end_date: 训练截止日期，None 则自动取最后日期
        """
        label_z = _build_label(close_prices, self.forward_days)

        # 对齐因子与标签
        merged = factor_panel.join(label_z, how="inner").dropna()
        if merged.empty:
            raise ValueError("No valid training data after join + dropna")

        dates = merged.index.get_level_values("date").unique().sort_values()
        if train_end_date is not None:
            train_end = pd.Timestamp(train_end_date)
        else:
            train_end = dates[-1]

        # 划分训练 / 验证
        all_before = dates[dates <= train_end]
        if len(all_before) < self.train_days + self.valid_days:
            # 数据不够，用全部
            valid_start = all_before[-self.valid_days] if len(all_before) > self.valid_days else all_before[0]
            train_dates = all_before[all_before < valid_start]
            valid_dates = all_before[all_before >= valid_start]
        else:
            valid_start = all_before[-self.valid_days]
            train_start = all_before[-(self.train_days + self.valid_days)]
            train_dates = all_before[(all_before >= train_start) & (all_before < valid_start)]
            valid_dates = all_before[all_before >= valid_start]

        feature_cols = [c for c in merged.columns if c != "label"]
        self.feature_names = feature_cols

        train_mask = merged.index.get_level_values("date").isin(train_dates)
        valid_mask = merged.index.get_level_values("date").isin(valid_dates)

        X_train = merged.loc[train_mask, feature_cols].values
        y_train = merged.loc[train_mask, "label"].values
        X_valid = merged.loc[valid_mask, feature_cols].values
        y_valid = merged.loc[valid_mask, "label"].values

        dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
        dvalid = lgb.Dataset(X_valid, label=y_valid, feature_name=feature_cols, reference=dtrain)

        callbacks = [lgb.log_evaluation(period=0)]
        if self.early_stop > 0:
            callbacks.append(lgb.early_stopping(self.early_stop))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = lgb.train(
                self.params,
                dtrain,
                num_boost_round=self.n_rounds,
                valid_sets=[dvalid],
                callbacks=callbacks,
            )

        # 特征重要性
        imp = self.model.feature_importance(importance_type="gain")
        self.feature_importance = pd.Series(imp, index=feature_cols).sort_values(ascending=False)

        # 验证集表现
        pred_valid = self.model.predict(X_valid)
        ic = np.corrcoef(pred_valid, y_valid)[0, 1] if len(y_valid) > 2 else 0.0

        self.train_log = {
            "train_samples": int(len(y_train)),
            "valid_samples": int(len(y_valid)),
            "train_dates": f"{train_dates[0].strftime('%Y-%m-%d')} ~ {train_dates[-1].strftime('%Y-%m-%d')}",
            "valid_dates": f"{valid_dates[0].strftime('%Y-%m-%d')} ~ {valid_dates[-1].strftime('%Y-%m-%d')}",
            "best_iteration": int(self.model.best_iteration) if self.model.best_iteration else self.n_rounds,
            "valid_ic": float(ic),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        }

        # 保存模型
        if self.model_dir:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_model(str(self.model_dir / "lgb_model.txt"))
            (self.model_dir / "train_log.json").write_text(
                json.dumps(self.train_log, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.feature_importance.to_csv(self.model_dir / "feature_importance.csv")

        return self.train_log

    # ── 预测 ──────────────────────────────────────────────

    def predict(self, factor_panel: pd.DataFrame) -> pd.Series:
        """
        对因子矩阵产生预测分数。

        Returns: Series with MultiIndex(date, symbol)，分数越高越看涨
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        # 确保列顺序一致
        missing = [f for f in self.feature_names if f not in factor_panel.columns]
        for f in missing:
            factor_panel[f] = 0.0
        X = factor_panel[self.feature_names].fillna(0.0).values
        scores = self.model.predict(X)
        result = pd.Series(scores, index=factor_panel.index, name="ml_score")
        return result

    def predict_latest(self, factor_panel: pd.DataFrame) -> pd.Series:
        """
        只预测最新一天的分数。

        Returns: Series(index=symbol, name="ml_score")
        """
        dates = factor_panel.index.get_level_values("date").unique()
        latest = dates.max()
        latest_data = factor_panel.loc[latest]
        if isinstance(latest_data, pd.Series):
            latest_data = latest_data.to_frame().T
        X = latest_data[self.feature_names].fillna(0.0).values
        scores = self.model.predict(X)
        symbols = latest_data.index if isinstance(latest_data.index, pd.Index) else [latest]
        return pd.Series(scores, index=symbols, name="ml_score")

    # ── 加载 ──────────────────────────────────────────────

    def load(self, model_dir: Optional[Path] = None) -> bool:
        """从磁盘加载已训练模型。"""
        d = model_dir or self.model_dir
        if d is None:
            return False
        model_path = d / "lgb_model.txt"
        if not model_path.exists():
            return False
        self.model = lgb.Booster(model_file=str(model_path))
        self.feature_names = self.model.feature_name()

        log_path = d / "train_log.json"
        if log_path.exists():
            self.train_log = json.loads(log_path.read_text(encoding="utf-8"))

        imp_path = d / "feature_importance.csv"
        if imp_path.exists():
            self.feature_importance = pd.read_csv(imp_path, index_col=0).squeeze()

        return True


def build_factors_and_predict(
    ohlcv: Dict[str, pd.DataFrame],
    close_prices: pd.DataFrame,
    model_dir: Path,
    retrain: bool = False,
    train_end_date: Optional[str] = None,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    端到端：OHLCV → 因子 → 训练/加载模型 → 预测。

    Parameters
    ----------
    ohlcv : dict[symbol -> DataFrame(date, open, high, low, close, volume)]
    close_prices : DataFrame (index=date, columns=symbol)
    model_dir : Path, 模型存储目录
    retrain : bool, 是否强制重新训练
    train_end_date : str, 训练截止日

    Returns
    -------
    (prediction_scores, train_log)
    """
    # 1. 计算因子
    factor_dict = {}
    for sym, df in ohlcv.items():
        from alpha_engine import compute_alpha158_single

        factor_dict[sym] = compute_alpha158_single(df)

    panel = combine_factors_panel(factor_dict)
    panel_z = cross_sectional_zscore(panel)
    panel_z = panel_z.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 2. 训练或加载模型
    predictor = MLPredictor(model_dir=model_dir)
    if not retrain and predictor.load():
        log = predictor.train_log
    else:
        log = predictor.train(panel_z, close_prices, train_end_date=train_end_date)

    # 3. 预测
    scores = predictor.predict_latest(panel_z)
    return scores, log
