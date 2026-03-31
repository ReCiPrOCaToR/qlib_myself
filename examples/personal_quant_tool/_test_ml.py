import sys
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, r"d:\My_Cursor_Project\qlib\examples\personal_quant_tool")
from alpaca_connector import AlpacaConnector
from alpha_engine import compute_alpha158_single, combine_factors_panel, cross_sectional_zscore
from ml_predictor import MLPredictor

# Initialize connector
c = AlpacaConnector(
    "PK7TKQ3G76L6HY2QBBSZU7DKJU",
    "HdhU8zYKFCduCEwRxmWgEA34SCjdhLEB6d5WCRj9hpDN",
    paper=True,
)

symbols = ["AAPL", "MSFT", "GOOGL"]
start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

print(f"Fetching data for {symbols} from {start_date}...")
ohlcv = c.get_bars(symbols, start_date)
closes = pd.DataFrame({sym: df["close"] for sym, df in ohlcv.items()}).sort_index().ffill()

print("Computing factors...")
factor_dict = {}
for sym, df in ohlcv.items():
    factor_dict[sym] = compute_alpha158_single(df)

panel = combine_factors_panel(factor_dict)
print("Panel columns:", panel.columns.tolist())
print("Panel index names:", panel.index.names)

print("Cross-sectional Z-score...")
panel_z = cross_sectional_zscore(panel)
panel_z = panel_z.fillna(0.0)

print("Training ML Predictor...")
predictor = MLPredictor()
log = predictor.train(panel_z, closes)
print("Train log:", log)

print("Predicting...")
scores = predictor.predict_latest(panel_z)
print("Scores:")
print(scores)
