# ============================================================
#  SCRIPT 11: Real-Time Alerts Dispatcher (Telegram & Discord)
#  forex_bot / 11_notifier.py
#
#  WHY PUSH NOTIFICATIONS:
#    When your bot runs 24/7 on your PC or VPS, you don't want
#    to sit staring at terminal logs.
#    This module pushes instant alerts to your phone via:
#      • Telegram Bot (Bot Token + Chat ID)
#      • Discord Webhook (Webhook URL)
# ============================================================

import os
import json
import urllib.request
import urllib.error
import datetime

def _load_local_env(env_path=".env"):
    """Load simple KEY=VALUE pairs from .env if present (without overwriting OS env)."""
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_local_env()

# ----------------------------------------------------------
# CONFIGURATION — Set in .env file or OS environment variables
# ----------------------------------------------------------
# To get Telegram Token: message @BotFather on Telegram -> /newbot
# To get Chat ID: message @userinfobot on Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

# To get Discord Webhook: Discord Server Settings -> Integrations -> Webhooks -> New Webhook
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")


class NotificationDispatcher:
    def __init__(self, telegram_token=None, telegram_chat_id=None, discord_url=None):
        self.telegram_token = telegram_token if telegram_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN)
        self.telegram_chat_id = telegram_chat_id if telegram_chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID)
        self.discord_url = discord_url if discord_url is not None else os.getenv("DISCORD_WEBHOOK_URL", DISCORD_WEBHOOK_URL)

    def send_telegram(self, text):
        """Sends a markdown-formatted message via Telegram Bot API."""
        if not self.telegram_token or not self.telegram_chat_id:
            return False, "Telegram credentials not set (Running in local preview mode)."

        url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
        payload = {
            "chat_id": self.telegram_chat_id,
            "text": text,
            "parse_mode": "Markdown"
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})

        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return True, "Telegram message sent successfully."
        except urllib.error.URLError as e:
            return False, f"Telegram delivery error: {e}"

    def send_discord(self, title, description, color=0x2563eb, fields=None):
        """Sends a rich embed message via Discord Webhook."""
        if not self.discord_url:
            return False, "Discord webhook URL not set (Running in local preview mode)."

        embed = {
            "title": title,
            "description": description,
            "color": color,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "footer": {"text": "Forex Algorithmic Bot • Live Monitor"}
        }
        if fields:
            embed["fields"] = fields

        payload = {"embeds": [embed]}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.discord_url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return True, "Discord embed delivered successfully."
        except urllib.error.URLError as e:
            return False, f"Discord delivery error: {e}"

    def dispatch_trade_alert(self, action_type, symbol, side, price, sl, tp, units, pnl=0.0, balance=10000.0):
        """
        Unified alert function called by the bot when:
          - A new order opens (OPEN_LONG, OPEN_SHORT)
          - Take Profit is hit (TAKE_PROFIT)
          - Stop Loss is hit (STOP_LOSS)
        """
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if action_type.startswith("OPEN"):
            emoji = "🟢" if side == "LONG" else "🔴"
            title = f"{emoji} NEW TRADE OPENED: {symbol} ({side})"
            color = 0x10b981 if side == "LONG" else 0xef4444
            desc  = f"Strategy executed a **{side}** position at the current market price."
        elif "TAKE_PROFIT" in action_type:
            title = f"🎯 TAKE-PROFIT HIT: {symbol} (+${pnl:.2f})"
            color = 0x22c55e
            desc  = f"Trade closed with profit! **+${pnl:.2f}** added to balance."
        elif "STOP_LOSS" in action_type:
            title = f"🛑 STOP-LOSS TRIGGERED: {symbol} (-${abs(pnl):.2f})"
            color = 0xdc2626
            desc  = f"Risk management stop executed. Max risk preserved."
        elif "MANUAL" in action_type:
            title = f"✋ MANUAL CLOSE: {symbol} (${pnl:+.2f})"
            color = 0x22c55e if pnl >= 0 else 0xf59e0b
            desc  = f"Position closed manually on terminal (**${pnl:+.2f}**)."
        else:
            title = f"ℹ️ BOT EVENT: {symbol} - {action_type}"
            color = 0x3b82f6
            desc  = "Status update from algorithmic trading engine."

        fields = [
            {"name": "Execution Price", "value": f"`{price:.5f}`", "inline": True},
            {"name": "Stop-Loss", "value": f"`{sl:.5f}`", "inline": True},
            {"name": "Take-Profit", "value": f"`{tp:.5f}`", "inline": True},
            {"name": "Position Units", "value": f"{units:,}", "inline": True},
            {"name": "Portfolio Balance", "value": f"${balance:,.2f}", "inline": True},
            {"name": "Timestamp", "value": now, "inline": True}
        ]

        # Plain text for Telegram
        telegram_msg = (
            f"*{title}*\n"
            f"{desc}\n\n"
            f"• *Price*: `{price:.5f}`\n"
            f"• *Stop-Loss*: `{sl:.5f}`\n"
            f"• *Take-Profit*: `{tp:.5f}`\n"
            f"• *Units*: `{units:,}`\n"
            f"• *Balance*: `${balance:,.2f}`\n"
            f"• *Time*: `{now}`"
        )

        print("\n" + "—" * 60)
        print(f"📲 [PHONE ALERT PREVIEW]")
        print(telegram_msg.replace("*", "").replace("`", ""))
        print("—" * 60)

        # Dispatch
        tg_ok, tg_status = self.send_telegram(telegram_msg)
        dc_ok, dc_status = self.send_discord(title, desc, color=color, fields=fields)

        return {"telegram": tg_status, "discord": dc_status}

    def dispatch_error_alert(self, symbol, error_msg, context="Live Loop"):
        """Send an alert to Telegram/Discord when a pair check fails or a risk cap trips."""
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        title = f"⚠️ BOT ALERT: {symbol}"
        desc  = f"**{context}**: {error_msg}"

        fields = [
            {"name": "Target", "value": symbol, "inline": True},
            {"name": "Context", "value": context, "inline": True},
            {"name": "Time", "value": now, "inline": True},
            {"name": "Details", "value": str(error_msg)[:1000], "inline": False},
        ]

        telegram_msg = (
            f"*{title}*\n"
            f"• *Context*: `{context}`\n"
            f"• *Details*: `{error_msg}`\n"
            f"• *Time*: `{now}`"
        )

        print("\n" + "—" * 60)
        print("📲 [SYSTEM ALERT PREVIEW]")
        print(telegram_msg.replace("*", "").replace("`", ""))
        print("—" * 60)

        try:
            tg_ok, tg_status = self.send_telegram(telegram_msg)
        except Exception as exc:
            tg_status = f"Telegram alert failed: {exc}"

        try:
            dc_ok, dc_status = self.send_discord(title, desc, color=0xf59e0b, fields=fields)
        except Exception as exc:
            dc_status = f"Discord alert failed: {exc}"

        return {"telegram": tg_status, "discord": dc_status}


if __name__ == "__main__":
    print("=" * 65)
    print("   📲 TESTING NOTIFICATION DISPATCHER (DISCORD & TELEGRAM)")
    print("=" * 65)

    notifier = NotificationDispatcher()

    # Simulate an automated trade signal alert
    print("\nSimulating live BUY alert...")
    notifier.dispatch_trade_alert(
        action_type="OPEN_LONG",
        symbol="EUR/USD",
        side="LONG",
        price=1.09649,
        sl=1.08977,
        tp=1.11665,
        units=14881,
        balance=10000.0
    )

    print("\nSimulating live TAKE-PROFIT alert...")
    notifier.dispatch_trade_alert(
        action_type="CLOSE_TAKE_PROFIT",
        symbol="EUR/USD",
        side="LONG",
        price=1.11665,
        sl=0.0,
        tp=0.0,
        units=14881,
        pnl=300.00,
        balance=10300.0
    )

    print("\n✅ Notification dispatcher test completed.")
    print("💡 To receive notifications on your phone:")
    print("   1. Paste your Telegram Bot Token & Chat ID in 11_notifier.py, or")
    print("   2. Paste your Discord Webhook URL.")
    print("=" * 65)
