"""Telegram bot intake (spec Layer 1; D9: long polling, no public server needed).

People message the bot. Each text goes through the live pipeline (``Session.add_message``)
and the bot replies with the request number. A location pin ("📎 → Location") sent within
an hour of the sender's latest request becomes that request's place, replacing a place
guessed from the text (D47); otherwise it arrives as its own message with the pin as its
point. Pins outside the session's city (its road graph) are refused with a reply.

Setup: create a bot with @BotFather, put ``TELEGRAM_BOT_TOKEN=...`` in ``.env``, then
``python -m crisislink serve --live``. The token is read from settings and never logged.
Chat ids are kept in memory only (to reply and to attach a location); message text is not
logged here.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

API = "https://api.telegram.org/bot{token}/{method}"

# (English, Kannada) per reply; the Kannada line is added when the city's language is
# Kannada. Other cities get English only for now (D49: no reviewed Tamil or Assamese text).
REPLIES = {
    "request": (
        "Received: help request #{incident} is on the rescue dashboard. "
        "If you can, send your location pin (📎 → Location).",
        "ನಿಮ್ಮ ಸಂದೇಶ ತಲುಪಿದೆ: ಸಹಾಯ ವಿನಂತಿ #{incident}. ಸಾಧ್ಯವಾದರೆ ನಿಮ್ಮ ಲೊಕೇಶನ್ ಕಳುಹಿಸಿ.",
    ),
    "review": (
        "Received. A person will read your message now. If you need rescue, say how many "
        "people and where, and send your location pin.",
        "ನಿಮ್ಮ ಸಂದೇಶ ತಲುಪಿದೆ. ರಕ್ಷಣೆ ಬೇಕಿದ್ದರೆ ಎಷ್ಟು ಜನ, ಎಲ್ಲಿ ಎಂದು ತಿಳಿಸಿ, ಲೊಕೇಶನ್ ಕಳುಹಿಸಿ.",
    ),
    "location": ("Location added to request #{incident}.", "ಲೊಕೇಶನ್ ಸೇರಿಸಲಾಗಿದೆ (#{incident})."),
    "no_place": (
        "We could not find the place in your message. Please send your location pin "
        "(📎 → Location) or the nearest landmark.",
        "ನಿಮ್ಮ ಸ್ಥಳ ಸಿಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಲೊಕೇಶನ್ ಅಥವಾ ಹತ್ತಿರದ ಗುರುತು ಕಳುಹಿಸಿ.",
    ),
    "unsupported": (
        "Please send your request as text, and your location pin. Voice notes and photos "
        "are not read yet.",
        "ದಯವಿಟ್ಟು ಸಂದೇಶವನ್ನು ಟೈಪ್ ಮಾಡಿ ಕಳುಹಿಸಿ ಮತ್ತು ಲೊಕೇಶನ್ ಕಳುಹಿಸಿ.",
    ),
    "welcome": (
        "CrisisLink flood help ({city}). Type what is happening, how many people, and "
        "where; then send your location pin (📎 → Location).",
        "ಏನಾಗುತ್ತಿದೆ, ಎಷ್ಟು ಜನ, ಎಲ್ಲಿ ಎಂದು ಟೈಪ್ ಮಾಡಿ; ನಂತರ ಲೊಕೇಶನ್ ಕಳುಹಿಸಿ.",
    ),
    "outside": (
        "This location is outside the area CrisisLink covers ({city}). Please call 112.",
        "ಈ ಸ್ಥಳ ನಮ್ಮ ವ್ಯಾಪ್ತಿಯ ಹೊರಗಿದೆ. ದಯವಿಟ್ಟು 112 ಗೆ ಕರೆ ಮಾಡಿ.",
    ),
}
PIN_WINDOW_MINUTES = 60  # a pin this soon after a request is that request's place


def is_command(text: str) -> bool:
    t = text.strip()
    return t.startswith("/") or (t.startswith("@") and " " not in t)


Http = Callable[[str, dict[str, Any]], dict[str, Any]]


def http_call(url: str, params: dict[str, Any]) -> dict[str, Any]:
    data = urllib.parse.urlencode(params).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=40) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TelegramBot:
    def __init__(self, session, token: str, http: Http = http_call):
        """``session``: an ``api.app.Session``, or a ``Hub`` of cities (messages then go
        to the city the dashboard shows, D51)."""
        self.source = session
        self._pinned = None  # the session one update is handled in
        self.token = token
        self.http = http
        self.offset = 0
        # chat id -> (latest incident id, minute it was sent, city name)
        self.last_incident: dict[int, tuple[int, float, str]] = {}
        self.stop = threading.Event()

    @property
    def session(self):
        if self._pinned is not None:
            return self._pinned
        return self.source.current if hasattr(self.source, "current") else self.source

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        return self.http(API.format(token=self.token, method=method), params)

    def say(self, key: str, **kw: Any) -> str:
        city = self.session.city
        en, kn = REPLIES[key]
        text = en.format(city=city.name, **kw)
        return text + "\n" + kn.format(**kw) if city.language == "kn" else text

    def reply(self, chat: int, text: str) -> None:
        try:
            self.call("sendMessage", chat_id=chat, text=text)
        except Exception as exc:  # noqa: BLE001 - a failed reply must not stop intake
            log.warning("telegram reply failed: %s", type(exc).__name__)

    def handle(self, update: dict[str, Any]) -> None:
        msg = update.get("message") or update.get("edited_message")
        if not msg:
            return
        chat = msg["chat"]["id"]
        loc = msg.get("location")
        self._pinned = self.session  # a city switch mid-update must not split it
        try:
            text = self._handle(msg, chat, loc)
        finally:
            self._pinned = None
        self.reply(chat, text)

    def _handle(self, msg: dict[str, Any], chat: int, loc: dict[str, Any] | None) -> str:
        with self.session.lock:
            if loc:
                text = self._location(chat, loc["latitude"], loc["longitude"])
            elif is_command(msg.get("text", "")):
                text = self.say("welcome")  # /start, /help or a bare @mention: not a help request
            elif msg.get("text"):
                text = self._text(chat, msg["text"])
            else:
                text = self.say("unsupported")
        return text

    def _text(self, chat: int, body: str) -> str:
        res = self.session.add_message(body, source="telegram")
        if res["incident"] is None:
            return self.say("review")
        self.last_incident[chat] = (res["incident"], self.session.sim.now, self.session.city.name)
        reply = self.say("request", incident=res["incident"])
        inc = self.session.sim.incidents[res["incident"]]
        return reply if inc.point is not None else reply + "\n\n" + self.say("no_place")

    def _location(self, chat: int, lat: float, lon: float) -> str:
        if not self.session.city.contains(lat, lon):
            return self.say("outside")  # no road graph there: a point would snap to the wrong place
        sim = self.session.sim
        last = self.last_incident.get(chat)
        same_city = last is not None and last[2] == self.session.city.name
        if same_city and sim.now - last[1] <= PIN_WINDOW_MINUTES:
            # The sender's own GPS pin beats a place guessed from the text (D47); the
            # operator still sees and can edit it before verifying.
            iid = last[0]
            sim.set_place(sim.incidents[iid], lat, lon, self.session.tt)
            self.session.replan_now()
            return self.say("location", incident=iid)
        res = self.session.add_message("(location shared)", source="telegram", lat=lat, lon=lon)
        if res["incident"] is not None:
            self.last_incident[chat] = (res["incident"], sim.now, self.session.city.name)
            return self.say("location", incident=res["incident"])
        return self.say("review")

    def poll_once(self, timeout: int = 30) -> int:
        res = self.call("getUpdates", offset=self.offset, timeout=timeout)
        updates = res.get("result", [])
        for u in updates:
            self.offset = max(self.offset, u["update_id"] + 1)
            try:
                self.handle(u)
            except Exception:  # noqa: BLE001 - one bad update must not stop intake
                log.exception("telegram update %s failed", u.get("update_id"))
        return len(updates)

    def run(self) -> None:
        log.info("telegram intake started")
        wait = 1.0
        while not self.stop.is_set():
            try:
                self.poll_once()
                wait = 1.0
            except Exception as exc:  # noqa: BLE001 - network errors: back off, keep going
                log.warning("telegram poll failed (%s); retry in %.0fs", type(exc).__name__, wait)
                time.sleep(wait)
                wait = min(wait * 2, 60)

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, name="telegram", daemon=True)
        t.start()
        return t
