"""
Alpha158 因子引擎 —— 从 Qlib Alpha158DL 移植的纯 pandas 实现。

不依赖 Qlib 数据引擎，仅需标准 OHLCV DataFrame 即可计算全部因子。
参考: qlib/contrib/data/loader.py  Alpha158DL.get_feature_config()
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


ROLLING_WINDOWS = [5, 10, 20, 30, 60]


def _slope(series: pd.Series, window: int) -> pd.Series:
    """Rolling linear regression slope."""
    def _calc(arr):
        n = len(arr)
        if n < 2 or np.isnan(arr).any():
            return np.nan
        x = np.arange(n, dtype=float)
        x -= x.mean()
        y = arr - arr.mean()
        denom = (x * x).sum()
        return (x * y).sum() / denom if denom > 0 else np.nan
    return series.rolling(window, min_periods=window).apply(_calc, raw=True)


def _rsquare(series: pd.Series, window: int) -> pd.Series:
    """Rolling R-squared of linear regression."""
    def _calc(arr):
        n = len(arr)
        if n < 2 or np.isnan(arr).any():
            return np.nan
        x = np.arange(n, dtype=float)
        ss_tot = ((arr - arr.mean()) ** 2).sum()
        if ss_tot < 1e-12:
            return 1.0
        slope = np.polyfit(x, arr, 1)[0]
        intercept = arr.mean() - slope * x.mean()
        predicted = slope * x + intercept
        ss_res = ((arr - predicted) ** 2).sum()
        return 1.0 - ss_res / ss_tot
    return series.rolling(window, min_periods=window).apply(_calc, raw=True)


def _resi(series: pd.Series, window: int) -> pd.Series:
    """Rolling residual (last actual - last predicted) of linear regression."""
    def _calc(arr):
        n = len(arr)
        if n < 2 or np.isnan(arr).any():
            return np.nan
        x = np.arange(n, dtype=float)
        coeffs = np.polyfit(x, arr, 1)
        predicted_last = coeffs[0] * (n - 1) + coeffs[1]
        return arr[-1] - predicted_last
    return series.rolling(window, min_periods=window).apply(_calc, raw=True)


def _idx_max(series: pd.Series, window: int) -> pd.Series:
    """Position of max value within rolling window, normalized by window."""
    def _calc(arr):
        if np.isnan(arr).any():
            return np.nan
        return float(np.argmax(arr)) / len(arr)
    return series.rolling(window, min_periods=window).apply(_calc, raw=True)


def _idx_min(series: pd.Series, window: int) -> pd.Series:
    """Position of min value within rolling window, normalized by window."""
    def _calc(arr):
        if np.isnan(arr).any():
            return np.nan
        return float(np.argmin(arr)) / len(arr)
    return series.rolling(window, min_periods=window).apply(_calc, raw=True)


def compute_alpha158_single(
    df: pd.DataFrame,
    windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    为单只标的计算 Alpha158 因子。

    Parameters
    ----------
    df : pd.DataFrame
        必须含 columns: open, high, low, close, volume (index = date)
    windows : list[int], optional
        滚动窗口列表，默认 [5, 10, 20, 30, 60]

    Returns
    -------
    pd.DataFrame — 因子矩阵，index = date
    """
    if windows is None:
        windows = ROLLING_WINDOWS

    close = df["close"].astype(float)
    opn = df["open"].astype(float) if "open" in df.columns else close
    high = df["high"].astype(float) if "high" in df.columns else close
    low = df["low"].astype(float) if "low" in df.columns else close
    volume = df["volume"].astype(float) if "volume" in df.columns else pd.Series(1.0, index=close.index)

    features: Dict[str, pd.Series] = {}

    # ── K-bar factors (9) ─────────────────────────────────
    hl = high - low + 1e-12
    features["KMID"] = (close - opn) / opn
    features["KLEN"] = hl / opn
    features["KMID2"] = (close - opn) / hl
    greater_oc = np.maximum(opn, close)
    less_oc = np.minimum(opn, close)
    features["KUP"] = (high - greater_oc) / opn
    features["KUP2"] = (high - greater_oc) / hl
    features["KLOW"] = (less_oc - low) / opn
    features["KLOW2"] = (less_oc - low) / hl
    features["KSFT"] = (2 * close - high - low) / opn
    features["KSFT2"] = (2 * close - high - low) / hl

    # ── Price ratios ──────────────────────────────────────
    features["OPEN0"] = opn / close
    features["HIGH0"] = high / close
    features["LOW0"] = low / close

    # ── Daily return & volume change ──────────────────────
    daily_ret = close / close.shift(1) - 1
    daily_vol_chg = volume / volume.shift(1).replace(0, np.nan)

    # ── Rolling factors (per window) ──────────────────────
    for d in windows:
        # ROC — rate of change
        features[f"ROC{d}"] = close.shift(d) / close

        # MA — simple moving average
        features[f"MA{d}"] = close.rolling(d).mean() / close

        # STD — standard deviation
        features[f"STD{d}"] = close.rolling(d).std() / close

        # BETA — slope of linear regression
        features[f"BETA{d}"] = _slope(close, d) / close

        # RSQR — R-squared
        features[f"RSQR{d}"] = _rsquare(close, d)

        # RESI — residual
        features[f"RESI{d}"] = _resi(close, d) / close

        # MAX — rolling max of high
        features[f"MAX{d}"] = high.rolling(d).max() / close

        # MIN — rolling min of low
        features[f"MIN{d}"] = low.rolling(d).min() / close

        # QTLU — 80% quantile
        features[f"QTLU{d}"] = close.rolling(d).quantile(0.8) / close

        # QTLD — 20% quantile
        features[f"QTLD{d}"] = close.rolling(d).quantile(0.2) / close

        # RSV — relative strength value
        roll_min = low.rolling(d).min()
        roll_max = high.rolling(d).max()
        features[f"RSV{d}"] = (close - roll_min) / (roll_max - roll_min + 1e-12)

        # IMAX — index of max
        features[f"IMAX{d}"] = _idx_max(high, d)

        # IMIN — index of min
        features[f"IMIN{d}"] = _idx_min(low, d)

        # IMXD — IMAX - IMIN
        features[f"IMXD{d}"] = features[f"IMAX{d}"] - features[f"IMIN{d}"]

        # CORR — correlation(close, log(volume+1))
        features[f"CORR{d}"] = close.rolling(d).corr(np.log(volume + 1))

        # CORD — correlation(return, log(volume_change+1))
        lr = np.log(daily_vol_chg.replace(0, np.nan) + 1)
        features[f"CORD{d}"] = daily_ret.rolling(d).corr(lr)

        # CNTP — pct of up days
        up = (close > close.shift(1)).astype(float)
        features[f"CNTP{d}"] = up.rolling(d).mean()

        # CNTN — pct of down days
        dn = (close < close.shift(1)).astype(float)
        features[f"CNTN{d}"] = dn.rolling(d).mean()

        # CNTD — diff
        features[f"CNTD{d}"] = features[f"CNTP{d}"] - features[f"CNTN{d}"]

        # SUMP — total_gain / total_abs_change  (RSI-like)
        pos_chg = (close - close.shift(1)).clip(lower=0)
        abs_chg = (close - close.shift(1)).abs()
        features[f"SUMP{d}"] = pos_chg.rolling(d).sum() / (abs_chg.rolling(d).sum() + 1e-12)

        # SUMN — total_loss / total_abs_change
        neg_chg = (close.shift(1) - close).clip(lower=0)
        features[f"SUMN{d}"] = neg_chg.rolling(d).sum() / (abs_chg.rolling(d).sum() + 1e-12)

        # SUMD
        features[f"SUMD{d}"] = features[f"SUMP{d}"] - features[f"SUMN{d}"]

        # VMA — volume moving average
        features[f"VMA{d}"] = volume.rolling(d).mean() / (volume + 1e-12)

        # VSTD — volume std
        features[f"VSTD{d}"] = volume.rolling(d).std() / (volume + 1e-12)

        # WVMA — volume-weighted price change volatility
        abs_ret_vol = (close / close.shift(1) - 1).abs() * volume
        features[f"WVMA{d}"] = abs_ret_vol.rolling(d).std() / (abs_ret_vol.rolling(d).mean() + 1e-12)

        # VSUMP — volume up ratio
        vol_pos = (volume - volume.shift(1)).clip(lower=0)
        vol_abs = (volume - volume.shift(1)).abs()
        features[f"VSUMP{d}"] = vol_pos.rolling(d).sum() / (vol_abs.rolling(d).sum() + 1e-12)

        # VSUMN — volume down ratio
        vol_neg = (volume.shift(1) - volume).clip(lower=0)
        features[f"VSUMN{d}"] = vol_neg.rolling(d).sum() / (vol_abs.rolling(d).sum() + 1e-12)

        # VSUMD
        features[f"VSUMD{d}"] = features[f"VSUMP{d}"] - features[f"VSUMN{d}"]

    result = pd.DataFrame(features, index=df.index)
    return result


def compute_alpha158_multi(
    prices: pd.DataFrame,
    volumes: Optional[pd.DataFrame] = None,
    highs: Optional[pd.DataFrame] = None,
    lows: Optional[pd.DataFrame] = None,
    opens: Optional[pd.DataFrame] = None,
    windows: Optional[List[int]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    对多标的计算 Alpha158 因子。

    Parameters
    ----------
    prices : pd.DataFrame
        close 价格矩阵 (index=date, columns=symbol)
    volumes, highs, lows, opens : pd.DataFrame, optional
        对应 OHLV 矩阵，columns 与 prices 必须一致

    Returns
    -------
    dict[symbol -> factor_df]
    """
    results: Dict[str, pd.DataFrame] = {}
    for sym in prices.columns:
        ohlcv = pd.DataFrame({"close": prices[sym]})
        if opens is not None and sym in opens.columns:
            ohlcv["open"] = opens[sym]
        if highs is not None and sym in highs.columns:
            ohlcv["high"] = highs[sym]
        if lows is not None and sym in lows.columns:
            ohlcv["low"] = lows[sym]
        if volumes is not None and sym in volumes.columns:
            ohlcv["volume"] = volumes[sym]
        results[sym] = compute_alpha158_single(ohlcv, windows=windows)
    return results


def combine_factors_panel(
    factor_dict: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    将 {symbol: factor_df} 合并为 MultiIndex(date, symbol) 的 panel。
    方便做截面操作（z-score, rank 等）。
    """
    panels = []
    for sym, fdf in factor_dict.items():
        tmp = fdf.copy()
        tmp["symbol"] = sym
        panels.append(tmp)
    panel = pd.concat(panels)
    panel = panel.reset_index()
    # Handle various index name possibilities
    date_col = None
    for candidate in ["date", "index", "datetime", "timestamp"]:
        if candidate in panel.columns:
            date_col = candidate
            break
    if date_col is None:
        # Use the first column if it looks like dates
        first_col = panel.columns[0]
        if pd.api.types.is_datetime64_any_dtype(panel[first_col]):
            date_col = first_col
        else:
            date_col = panel.columns[0]
    if date_col != "date":
        panel = panel.rename(columns={date_col: "date"})
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index(["date", "symbol"]).sort_index()
    return panel


def cross_sectional_zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """对 panel (MultiIndex: date × symbol) 做截面 ZScore 标准化。"""
    grouped = panel.groupby(level="date")
    means = grouped.transform("mean")
    stds = grouped.transform("std")
    return (panel - means) / (stds + 1e-12)
