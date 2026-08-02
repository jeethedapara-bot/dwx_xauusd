from flask import Flask, request, jsonify
import json
import os
import traceback
import threading

app = Flask(__name__)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
TV_SIGNAL_PATH = os.path.join(REPORTS_DIR, "tv_signal.json")

os.makedirs(REPORTS_DIR, exist_ok=True)

@app.route("/", methods=["GET"])
def index():
    return (
        "<html><body><h2>Webhook server is running</h2>"
        "<p>POST JSON to <code>/alert</code></p></body></html>"
    ), 200

@app.route("/alert", methods=["POST"])
def alert():
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"status": "bad request", "error": "invalid json"}), 400

    # Save the received alert
    try:
        with open(TV_SIGNAL_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as ex:
        return jsonify({"status": "error", "error": str(ex)}), 500

    # Call live_bot.get_signal() in a background thread so the webhook returns quickly.
    # This expects your project to have a function live_bot.get_signal() that reads
    # reports/tv_signal.json (existing design in your repo).
    def call_live_bot():
        try:
            import live_bot
            if hasattr(live_bot, "get_signal"):
                live_bot.get_signal()
        except Exception:
            # Log exception to a file for diagnostics
            with open(os.path.join(REPORTS_DIR, "tv_webhook_error.log"), "a", encoding="utf-8") as log:
                log.write("Error calling live_bot.get_signal():\n")
                traceback.print_exc(file=log)
                log.write("\n---\n")

    thread = threading.Thread(target=call_live_bot, daemon=True)
    thread.start()

    return jsonify({"status": "ok", "received": data}), 200

if __name__ == "__main__":
    # Listen on all interfaces so ngrok or LAN hosts can reach it
    app.run(host="0.0.0.0", port=5000, debug=False)