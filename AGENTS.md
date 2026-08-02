# AGENTS.md - rules for Jules / repo

build: python -m pip install -r requirements.txt
test: pytest -q

rules:
  - Run test suite after making changes.
  - Do NOT change secrets or credentials.
  - Do NOT auto-merge PRs.

trading_constraints:
  allowed_symbols: ["XAUUSD", "GOLD"]
  max_daily_trades: 3
  require_sl_tp: true
  max_lot_per_trade: 0.5
  require_admin_approval_for_real_trades: true