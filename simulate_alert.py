import json
from pathlib import Path
p = Path("reports") / "tv_signal.json"
p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps({"action":"BUY","score":0.99}))
# call the function that processes signals:
import live_bot
live_bot.get_signal()