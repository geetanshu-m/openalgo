"""
Test script to check if BANKNIFTY WebSocket data is coming through
the OpenAlgo WebSocket proxy with Upstox broker.

Usage:
    uv run python test_banknifty_ws.py

Requires: OpenAlgo app running (uv run app.py) and a valid API key.
"""

import json
import signal
import sys
import time

import websocket

# ─── Configuration ───────────────────────────────────────────────
API_KEY = "8d495d2676c10f5ac779fcf2b2c7556a391fdf1a2c1fe14c06f9d72c0f5336bb"  # Replace with your actual API key from /apikey
WS_URL = "ws://127.0.0.1:8765"
TIMEOUT = 30  # seconds to wait for data before declaring failure
# ─────────────────────────────────────────────────────────────────

data_received = False
message_count = 0
start_time = None


def on_open(ws):
    global start_time
    start_time = time.time()
    print(f"[+] Connected to {WS_URL}")
    print("[*] Sending authentication...")

    # Step 1: Authenticate
    auth_msg = json.dumps({"action": "authenticate", "api_key": API_KEY})
    ws.send(auth_msg)


def on_message(ws, message):
    global data_received, message_count

    try:
        data = json.loads(message)
    except json.JSONDecodeError:
        print(f"[!] Non-JSON message: {message[:200]}")
        return

    msg_type = data.get("type", data.get("status", "unknown"))

    # Handle auth response
    if msg_type in ("authenticated", "auth") or (data.get("status") in ("authenticated", "success") and data.get("type") == "auth"):
        broker = data.get("broker", "unknown")
        print(f"[+] Authenticated successfully (broker: {broker})")
        print("[*] Waiting 3s for broker adapter to connect...")
        time.sleep(3)
        print("[*] Subscribing to BANKNIFTY index (NSE_INDEX)...")

        # Step 2: Subscribe to BANKNIFTY
        # OpenAlgo symbol: BANKNIFTY, exchange: NSE_INDEX
        # (mapped from Upstox "NIFTY BANK" in master_contract_db.py)
        sub_msg = json.dumps({
            "action": "subscribe",
            "symbols": [{"symbol": "BANKNIFTY", "exchange": "NSE_INDEX"}],
            "mode": "Quote",
        })
        ws.send(sub_msg)
        return

    # Handle subscribe response
    if msg_type == "subscribe":
        status = data.get("status", "unknown")
        subs = data.get("subscriptions", [])
        print(f"[+] Subscribe response: {status}")
        print(f"    Full response: {json.dumps(data, indent=2)}")
        for s in subs:
            print(f"    {s.get('exchange')}:{s.get('symbol')} -> {s.get('status')} (mode: {s.get('mode')}) msg: {s.get('message', '')}")
        if status == "error" or all(s.get("status") == "error" for s in subs):
            print("[!] Subscription failed.")
            ws.close()
        else:
            print(f"[*] Waiting for market data (up to {TIMEOUT}s)...")
        return

    # Handle error
    if msg_type == "error" or data.get("status") == "error":
        code = data.get("code", "")
        err_msg = data.get("message", str(data))
        print(f"[!] ERROR [{code}]: {err_msg}")
        ws.close()
        return

    # Handle market data
    if msg_type == "market_data" or "ltp" in data or "last_price" in data or "symbol" in data:
        data_received = True
        message_count += 1
        elapsed = time.time() - start_time

        if message_count <= 5:
            print(f"\n[DATA #{message_count}] ({elapsed:.1f}s)")
            # Pretty print the data
            for key, value in data.items():
                if key == "type":
                    continue
                print(f"    {key}: {value}")

        if message_count == 5:
            print(f"\n{'='*50}")
            print(f"[OK] BANKNIFTY WebSocket data is WORKING!")
            print(f"     Received {message_count} messages in {elapsed:.1f}s")
            print(f"{'='*50}")
            ws.close()
        return

    # Unknown message type - print for debugging
    if message_count == 0:
        print(f"[?] Message (type={msg_type}): {json.dumps(data, indent=2)[:500]}")


def on_error(ws, error):
    print(f"[!] WebSocket error: {error}")


def on_close(ws, close_status, close_msg):
    elapsed = time.time() - start_time if start_time else 0
    print(f"\n[*] Connection closed (after {elapsed:.1f}s)")

    if not data_received and message_count == 0:
        print(f"\n{'='*50}")
        print(f"[FAIL] No BANKNIFTY data received in {elapsed:.1f}s")
        print(f"{'='*50}")
        print("\nTroubleshooting:")
        print("  1. Is OpenAlgo running? (uv run app.py)")
        print("  2. Is the API key valid? (check /apikey page)")
        print("  3. Are you logged in to Upstox? (check broker login)")
        print("  4. Is the market open? (Mon-Fri 9:15-15:30 IST)")
        print("  5. Check app logs for WebSocket/adapter errors")


def timeout_handler(signum, frame):
    print(f"\n[TIMEOUT] No data received after {TIMEOUT}s")
    sys.exit(1)


if __name__ == "__main__":
    if API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: Set your API key in the script first.")
        print("       Get it from http://127.0.0.1:5000/apikey")
        sys.exit(1)

    print(f"BANKNIFTY WebSocket Test")
    print(f"{'='*50}")
    print(f"Server:  {WS_URL}")
    print(f"Symbol:  NSE_INDEX:BANKNIFTY")
    print(f"Timeout: {TIMEOUT}s")
    print(f"{'='*50}\n")

    # Set timeout (Unix only)
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT)

    ws = websocket.WebSocketApp(
        WS_URL,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )

    try:
        ws.run_forever(ping_interval=10, ping_timeout=5)
    except KeyboardInterrupt:
        print("\n[*] Interrupted by user")
