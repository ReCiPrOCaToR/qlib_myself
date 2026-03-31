import sys, json
sys.path.insert(0, r"d:\My_Cursor_Project\qlib\examples\personal_quant_tool")
from alpaca_connector import AlpacaConnector

c = AlpacaConnector(
    "PK7TKQ3G76L6HY2QBBSZU7DKJU",
    "HdhU8zYKFCduCEwRxmWgEA34SCjdhLEB6d5WCRj9hpDN",
    paper=True,
)

# Check orders
orders = c.get_orders(status="all", limit=10)
print(f"=== Orders ({len(orders)}) ===")
for o in orders:
    print(f"  {o['symbol']:6s} side={o['side']:20s} status={o['status']:30s} filled={o['filled_qty']}")

# Check account
acct = c.get_account()
print(f"\n=== Account ===")
print(f"  Equity: ${acct['equity']:,.2f}")
print(f"  Cash:   ${acct['cash']:,.2f}")

# Check positions
positions = c.get_positions()
print(f"\n=== Positions ({len(positions)}) ===")
for p in positions:
    print(f"  {p['symbol']:6s} qty={p['qty']:.2f} mv=${p['market_value']:.2f} pnl=${p['unrealized_pl']:.2f}")
