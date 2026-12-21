"""2-Layer Macro News & Economic Calendar Engine (MT5 native calendar + public calendar fallback + RSS headline sentiment)."""

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
import json
import math
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib

from mero_trade.config import MT5_BRIDGE_DIR
from mero_trade.data.mt5_client import get_mt5_common_files_dir


SYMBOL_CURRENCIES: Dict[str, Tuple[str, ...]] = {
    "EURUSD": ("USD", "EUR"),
    "XAUUSD": ("USD",),
    "US100": ("USD",),
    "USDJPY": ("USD", "JPY"),
    "GBPUSD": ("GBP", "USD"),
    "EURJPY": ("EUR", "JPY"),
    "GBPJPY": ("GBP", "JPY"),
}

WATCHED_CALENDAR_CURRENCIES = {"USD", "EUR", "GBP", "JPY"}
WATCHED_IMPACTS = {"HIGH", "MEDIUM"}

WEB_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
RSS_FEED_URLS: Tuple[Tuple[str, str], ...] = (
    ("FXStreet", "https://www.fxstreet.com/rss/news"),
    ("ForexLive", "https://www.forexlive.com/feed/news"),
    ("Investing", "https://www.investing.com/rss/news_1.rss"),
)

_USD_HAWKISH_TERMS = (
    "hawkish",
    "rate hike",
    "higher for longer",
    "hot cpi",
    "inflation rises",
    "inflation surges",
    "inflation beats",
    "strong payrolls",
    "nfp beats",
    "jobs surge",
    "yields surge",
    "dollar rallies",
    "usd rallies",
    "usd gains",
    "fed holds",
    "powell hawkish",
    "gdp beats",
    "retail sales beat",
)
_USD_DOVISH_TERMS = (
    "dovish",
    "rate cut",
    "cuts rates",
    "cooling inflation",
    "cpi misses",
    "inflation cools",
    "disinflation",
    "weak payrolls",
    "nfp misses",
    "unemployment rises",
    "dollar falls",
    "usd falls",
    "usd slides",
    "recession fears",
    "fed pivots",
    "yields tumble",
    "yields drop",
)
_EUR_BULLISH_TERMS = ("ecb hawkish", "euro rallies", "eur gains", "eurozone beats")
_EUR_BEARISH_TERMS = ("ecb cuts", "ecb dovish", "euro falls", "eur slides", "germany recession", "eurozone contracts")
_GBP_BULLISH_TERMS = (
    "boe hawkish",
    "boe hikes",
    "uk inflation rises",
    "uk inflation beats",
    "pound rallies",
    "sterling rallies",
    "gbp gains",
    "uk gdp beats",
)
_GBP_BEARISH_TERMS = (
    "boe cuts",
    "boe dovish",
    "uk inflation cools",
    "pound falls",
    "sterling falls",
    "gbp slides",
    "uk recession",
    "uk gdp misses",
)
_JPY_BULLISH_TERMS = (
    "boj hawkish",
    "boj hikes",
    "boj rate hike",
    "yen rallies",
    "jpy gains",
    "yen surges",
    "yen intervention",
    "japan inflation rises",
)
_JPY_BEARISH_TERMS = (
    "boj dovish",
    "boj holds",
    "yen falls",
    "yen slides",
    "jpy tumbles",
    "yen weakens",
    "japan recession",
)
_GOLD_BULLISH_TERMS = (
    "gold surges",
    "gold rallies",
    "gold hits record",
    "xau surges",
    "safe-haven",
    "geopolitical",
    "war escalates",
    "missile",
    "central bank gold",
    "middle east tension",
)
_GOLD_BEARISH_TERMS = ("gold tumbles", "gold drops", "gold slides", "xau falls", "risk-on rally")
_RISK_ON_TERMS = ("nasdaq surges", "tech rally", "ai rally", "stocks rally", "earnings beat", "risk-on")
_RISK_OFF_TERMS = ("nasdaq tumbles", "tech selloff", "stocks plunge", "tariff threat", "risk-off", "market crash")


@dataclass(frozen=True)
class EconomicEvent:
    """Scheduled macroeconomic release affecting FX, Gold, or US Equities."""

    event_id: str
    epoch: int
    currency: str
    impact: str  # "HIGH", "MEDIUM", "LOW"
    title: str
    forecast: str = ""
    previous: str = ""
    actual: str = ""
    source: str = "mt5_calendar"


@dataclass(frozen=True)
class NewsHeadline:
    """Financial news headline with deterministic macro directional sentiment scores."""

    title: str
    source: str
    published_epoch: int
    usd_score: float = 0.0
    eur_score: float = 0.0
    gbp_score: float = 0.0
    jpy_score: float = 0.0
    gold_score: float = 0.0
    risk_score: float = 0.0


@dataclass
class SymbolNewsAssessment:
    """Point-in-time macro calendar & news evaluation for a single tradable instrument."""

    symbol: str
    in_blackout: bool = False
    blackout_reason: str = ""
    next_event: Optional[EconomicEvent] = None
    minutes_to_next_event: Optional[float] = None
    asset_sentiment: float = 0.0
    sentiment_label: str = "NEUTRAL"
    top_headlines: List[str] = field(default_factory=list)
    calendar_source: str = "mt5_calendar"


def _normalize_impact(raw: str) -> str:
    val = (raw or "").strip().upper()
    if val in ("HIGH", "3"):
        return "HIGH"
    if val in ("MEDIUM", "MODERATE", "2"):
        return "MEDIUM"
    if val in ("LOW", "1"):
        return "LOW"
    return val or "LOW"


def _parse_iso_epoch(date_str: str) -> Optional[int]:
    txt = (date_str or "").strip()
    if not txt:
        return None
    try:
        if txt.endswith("Z"):
            txt = txt[:-1] + "+00:00"
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        pass
    try:
        dt_mail = parsedate_to_datetime(txt)
        if dt_mail.tzinfo is None:
            dt_mail = dt_mail.replace(tzinfo=timezone.utc)
        return int(dt_mail.timestamp())
    except (ValueError, TypeError, OverflowError):
        return None


def _score_phrase_balance(text_low: str, pos_terms: Sequence[str], neg_terms: Sequence[str]) -> float:
    pos_hits = sum(1 for term in pos_terms if re.search(rf"\b{re.escape(term)}\b", text_low))
    neg_hits = sum(1 for term in neg_terms if re.search(rf"\b{re.escape(term)}\b", text_low))
    score = (pos_hits - neg_hits) * 0.50
    return round(max(-1.0, min(1.0, float(score))), 3)


def _format_minutes_eta(minutes_val: float) -> str:
    mins = max(0, int(round(minutes_val)))
    if mins < 60:
        return f"{mins}m"
    hours, rem = divmod(mins, 60)
    return f"{hours}h{rem:02d}m" if rem else f"{hours}h"


class MacroNewsEngine:
    """Combines MT5 Economic Calendar blackouts with live Forex/Gold RSS headline sentiment."""

    def __init__(
        self,
        bridge_dir: Optional[Path] = None,
        blackout_before_min: int = 45,
        blackout_after_min: int = 30,
        allow_network: bool = True,
    ) -> None:
        self.bridge_dir = bridge_dir
        self.blackout_before_min = int(blackout_before_min)
        self.blackout_after_min = int(blackout_after_min)
        self.allow_network = bool(allow_network)

        self._calendar_cache: List[EconomicEvent] = []
        self._calendar_source: str = "none"
        self._calendar_file_sig: Optional[Tuple[str, int, int]] = None
        self._calendar_web_fetched_at: float = 0.0

        self._headlines_cache: List[NewsHeadline] = []
        self._headlines_fetched_at: float = 0.0

    def _candidate_dirs(self) -> List[Path]:
        if self.bridge_dir is not None:
            common = get_mt5_common_files_dir()
            common_mero = (common / "mero_trade") if common is not None else None
            if self.bridge_dir != MT5_BRIDGE_DIR and (common_mero is None or self.bridge_dir != common_mero):
                return [self.bridge_dir]
        dirs: List[Path] = []
        if self.bridge_dir is not None:
            dirs.append(self.bridge_dir)
        common = get_mt5_common_files_dir()
        if common is not None:
            common_mero = common / "mero_trade"
            if common_mero not in dirs:
                dirs.append(common_mero)
        if MT5_BRIDGE_DIR not in dirs:
            dirs.append(MT5_BRIDGE_DIR)
        return dirs

    def _read_mt5_calendar_csv(self) -> Tuple[List[EconomicEvent], Optional[Tuple[str, int, int]]]:
        for d in self._candidate_dirs():
            p = d / "economic_calendar.csv"
            try:
                if not p.exists():
                    continue
                st = p.stat()
                sig = (str(p), int(st.st_mtime_ns), int(st.st_size))
                events: List[EconomicEvent] = []
                with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if not row:
                            continue
                        ep_raw = str(row.get("epoch", "")).strip()
                        if not ep_raw:
                            continue
                        try:
                            epoch = int(float(ep_raw))
                        except ValueError:
                            continue
                        currency = str(row.get("currency", "")).strip().upper()
                        impact = _normalize_impact(str(row.get("impact", "")))
                        if currency not in WATCHED_CALENDAR_CURRENCIES or impact not in WATCHED_IMPACTS:
                            continue
                        title = str(row.get("title", "")).strip()
                        if not title:
                            continue
                        ev_id = str(row.get("event_id", "")).strip() or (
                            f"mt5_{currency}_{epoch}_{zlib.crc32(title.encode('utf-8')) & 0xFFFFF}"
                        )
                        events.append(
                            EconomicEvent(
                                event_id=ev_id,
                                epoch=epoch,
                                currency=currency,
                                impact=impact,
                                title=title,
                                forecast=str(row.get("forecast", "")).strip(),
                                previous=str(row.get("previous", "")).strip(),
                                actual=str(row.get("actual", "")).strip(),
                                source="mt5_calendar",
                            )
                        )
                return events, sig
            except (OSError, ValueError):
                continue
        return [], None

    def _parse_web_calendar_items(self, raw_items: object) -> List[EconomicEvent]:
        if not isinstance(raw_items, list):
            return []
        events: List[EconomicEvent] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            currency = str(item.get("country", "")).strip().upper()
            impact = _normalize_impact(str(item.get("impact", "")))
            if currency not in WATCHED_CALENDAR_CURRENCIES or impact not in WATCHED_IMPACTS:
                continue
            title = str(item.get("title", "")).strip()
            epoch = _parse_iso_epoch(str(item.get("date", "")))
            if not title or epoch is None:
                continue
            ev_id = f"ff_{currency}_{epoch}_{zlib.crc32(title.encode('utf-8')) & 0xFFFFF}"
            events.append(
                EconomicEvent(
                    event_id=ev_id,
                    epoch=epoch,
                    currency=currency,
                    impact=impact,
                    title=title,
                    forecast=str(item.get("forecast", "")).strip(),
                    previous=str(item.get("previous", "")).strip(),
                    actual=str(item.get("actual", "")).strip(),
                    source="web_calendar",
                )
            )
        return sorted(events, key=lambda e: e.epoch)

    def load_economic_calendar(self, force_refresh: bool = False) -> List[EconomicEvent]:
        """Load High/Medium macroeconomic events from MT5 export or public JSON calendar fallback."""
        mt5_events, sig = self._read_mt5_calendar_csv()
        if sig is not None and not force_refresh and sig == self._calendar_file_sig and self._calendar_cache:
            return self._calendar_cache
        if mt5_events:
            self._calendar_cache = sorted(mt5_events, key=lambda e: e.epoch)
            self._calendar_source = "mt5_calendar"
            self._calendar_file_sig = sig
            return self._calendar_cache

        if not self.allow_network:
            self._calendar_cache = []
            self._calendar_source = "offline_empty"
            return []

        now = time.time()
        cache_dir = self.bridge_dir or MT5_BRIDGE_DIR
        cache_path = cache_dir / "economic_calendar_web_cache.json"
        if not force_refresh and cache_path.exists():
            try:
                if (now - cache_path.stat().st_mtime) < 1800.0:
                    raw_cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    parsed = self._parse_web_calendar_items(raw_cached)
                    self._calendar_cache = parsed
                    self._calendar_source = "web_calendar_cache"
                    self._calendar_web_fetched_at = now
                    return self._calendar_cache
            except (OSError, ValueError):
                pass

        if not force_refresh and self._calendar_web_fetched_at > 0 and (now - self._calendar_web_fetched_at) < 1800.0:
            return self._calendar_cache

        try:
            req = urllib.request.Request(
                WEB_CALENDAR_URL,
                headers={"User-Agent": "MeroTrade/3.10 (+https://github.com/me-rodev/Mero_trade)"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw_text = resp.read().decode("utf-8", errors="ignore")
            raw_json = json.loads(raw_text)
            parsed = self._parse_web_calendar_items(raw_json)
            self._calendar_cache = parsed
            self._calendar_source = "web_calendar"
            self._calendar_web_fetched_at = now
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(raw_text, encoding="utf-8")
            except OSError:
                pass
            return self._calendar_cache
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            self._calendar_web_fetched_at = now
            if self._calendar_cache:
                return self._calendar_cache
            self._calendar_source = "unavailable"
            return []

    @staticmethod
    def score_headline(title: str, source: str = "", published_epoch: int = 0) -> NewsHeadline:
        """Score a macro headline into deterministic directional bias across USD, EUR, Gold, and Equities."""
        clean_title = re.sub(r"\s+", " ", (title or "").strip())
        low = clean_title.lower()
        return NewsHeadline(
            title=clean_title,
            source=source.strip() or "feed",
            published_epoch=int(published_epoch),
            usd_score=_score_phrase_balance(low, _USD_HAWKISH_TERMS, _USD_DOVISH_TERMS),
            eur_score=_score_phrase_balance(low, _EUR_BULLISH_TERMS, _EUR_BEARISH_TERMS),
            gbp_score=_score_phrase_balance(low, _GBP_BULLISH_TERMS, _GBP_BEARISH_TERMS),
            jpy_score=_score_phrase_balance(low, _JPY_BULLISH_TERMS, _JPY_BEARISH_TERMS),
            gold_score=_score_phrase_balance(low, _GOLD_BULLISH_TERMS, _GOLD_BEARISH_TERMS),
            risk_score=_score_phrase_balance(low, _RISK_ON_TERMS, _RISK_OFF_TERMS),
        )

    def inject_headlines(self, headlines: Sequence[NewsHeadline]) -> None:
        """Inject pre-parsed or scored headlines (primarily for deterministic offline testing)."""
        self._headlines_cache = list(headlines)
        self._headlines_fetched_at = time.time()

    def _parse_rss_xml(self, xml_bytes: bytes, source_name: str, cutoff_epoch: int) -> List[NewsHeadline]:
        items: List[NewsHeadline] = []
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError:
            return items

        # Standard RSS <item> nodes
        for node in root.findall(".//item"):
            title_el = node.find("title")
            title_txt = (title_el.text or "").strip() if title_el is not None else ""
            if not title_txt:
                continue
            pub_el = node.find("pubDate")
            pub_ep = _parse_iso_epoch(pub_el.text or "") if pub_el is not None and pub_el.text else None
            if pub_ep is None:
                pub_ep = int(time.time())
            if pub_ep < cutoff_epoch:
                continue
            items.append(self.score_headline(title_txt, source=source_name, published_epoch=pub_ep))

        # Atom <entry> nodes fallback if no RSS <item> elements found
        if not items:
            for node in root.findall(".//{http://www.w3.org/2005/Atom}entry"):
                title_el = node.find("{http://www.w3.org/2005/Atom}title")
                title_txt = (title_el.text or "").strip() if title_el is not None else ""
                if not title_txt:
                    continue
                pub_el = node.find("{http://www.w3.org/2005/Atom}updated") or node.find(
                    "{http://www.w3.org/2005/Atom}published"
                )
                pub_ep = _parse_iso_epoch(pub_el.text or "") if pub_el is not None and pub_el.text else None
                if pub_ep is None:
                    pub_ep = int(time.time())
                if pub_ep < cutoff_epoch:
                    continue
                items.append(self.score_headline(title_txt, source=source_name, published_epoch=pub_ep))
        return items

    def fetch_live_headlines(self, force_refresh: bool = False) -> List[NewsHeadline]:
        """Fetch recent Forex/Gold/US macro RSS headlines (cached 15 minutes; offline-safe)."""
        if not self.allow_network:
            return list(self._headlines_cache)

        now = time.time()
        if not force_refresh and self._headlines_fetched_at > 0 and (now - self._headlines_fetched_at) < 900.0:
            return list(self._headlines_cache)

        cutoff_epoch = int(now) - 12 * 3600
        collected: List[NewsHeadline] = []
        for source_name, url in RSS_FEED_URLS:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "MeroTrade/3.10 (+https://github.com/me-rodev/Mero_trade)"},
                )
                with urllib.request.urlopen(req, timeout=6) as resp:
                    raw_xml = resp.read()
                collected.extend(self._parse_rss_xml(raw_xml, source_name=source_name, cutoff_epoch=cutoff_epoch))
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                continue

        seen_keys = set()
        deduped: List[NewsHeadline] = []
        for hl in sorted(collected, key=lambda h: h.published_epoch, reverse=True):
            key = re.sub(r"[^a-z0-9]+", "", hl.title.lower())
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(hl)

        self._headlines_fetched_at = now
        if deduped:
            self._headlines_cache = deduped
        return list(self._headlines_cache)

    @staticmethod
    def _compute_asset_sentiment(
        symbol: str,
        headlines: Sequence[NewsHeadline],
        now_epoch: int,
    ) -> Tuple[float, str, List[str]]:
        if not headlines:
            return 0.0, "NEUTRAL", []

        recent: List[Tuple[float, NewsHeadline]] = []
        for hl in headlines:
            if hl.published_epoch <= 0:
                age_hours = 2.0
            else:
                if hl.published_epoch > now_epoch + 300:
                    continue
                age_hours = max(0.0, (now_epoch - hl.published_epoch) / 3600.0)
                if age_hours > 6.0:
                    continue
            weight = max(0.25, min(1.0, math.exp(-age_hours / 3.0)))
            recent.append((weight, hl))

        if not recent:
            return 0.0, "NEUTRAL", []

        total_w = sum(w for w, _ in recent)
        usd_avg = sum(w * h.usd_score for w, h in recent) / total_w
        eur_avg = sum(w * h.eur_score for w, h in recent) / total_w
        gbp_avg = sum(w * h.gbp_score for w, h in recent) / total_w
        jpy_avg = sum(w * h.jpy_score for w, h in recent) / total_w
        gold_avg = sum(w * h.gold_score for w, h in recent) / total_w
        risk_avg = sum(w * h.risk_score for w, h in recent) / total_w

        if symbol == "EURUSD":
            raw_sent = eur_avg - usd_avg
        elif symbol == "GBPUSD":
            raw_sent = gbp_avg - usd_avg
        elif symbol == "USDJPY":
            raw_sent = usd_avg - jpy_avg
        elif symbol == "EURJPY":
            raw_sent = eur_avg - jpy_avg
        elif symbol == "GBPJPY":
            raw_sent = gbp_avg - jpy_avg
        elif symbol == "XAUUSD":
            raw_sent = gold_avg - 0.70 * usd_avg
        elif symbol == "US100":
            raw_sent = risk_avg - 0.60 * usd_avg
        else:
            raw_sent = 0.0

        asset_sentiment = round(max(-1.0, min(1.0, float(raw_sent))), 3)
        if asset_sentiment >= 0.25:
            label = "BULLISH"
        elif asset_sentiment <= -0.25:
            label = "BEARISH"
        else:
            label = "NEUTRAL"

        ranked = sorted(
            [h for _, h in recent],
            key=lambda h: (
                abs(h.usd_score) + abs(h.eur_score) + abs(h.gbp_score) + abs(h.jpy_score) + abs(h.gold_score) + abs(h.risk_score),
                h.published_epoch,
            ),
            reverse=True,
        )
        top_titles = [f"[{h.source}] {h.title}" for h in ranked[:3]]
        return asset_sentiment, label, top_titles

    def evaluate_symbol_news(self, symbol: str, now_epoch: Optional[int] = None) -> SymbolNewsAssessment:
        """Evaluate scheduled high-impact blackouts and macro headline sentiment for a symbol."""
        currencies = SYMBOL_CURRENCIES.get(symbol)
        if not currencies:
            return SymbolNewsAssessment(
                symbol=symbol,
                in_blackout=False,
                blackout_reason="",
                next_event=None,
                minutes_to_next_event=None,
                asset_sentiment=0.0,
                sentiment_label="NEUTRAL",
                top_headlines=[],
                calendar_source="synthetic_exempt",
            )

        now = int(now_epoch if now_epoch is not None else time.time())
        events = self.load_economic_calendar()
        before_sec = self.blackout_before_min * 60
        after_sec = self.blackout_after_min * 60

        in_blackout = False
        blackout_reason = ""
        closest_abs_delta = 10**9

        next_event: Optional[EconomicEvent] = None
        minutes_to_next: Optional[float] = None

        for ev in events:
            if ev.currency not in currencies:
                continue
            delta_sec = ev.epoch - now
            if ev.impact == "HIGH" and (-after_sec <= delta_sec <= before_sec):
                if abs(delta_sec) < closest_abs_delta:
                    closest_abs_delta = abs(delta_sec)
                    in_blackout = True
                    if delta_sec >= 0:
                        blackout_reason = f"HIGH {ev.currency} event '{ev.title}' in {max(0, round(delta_sec / 60.0))}m"
                    else:
                        blackout_reason = (
                            f"HIGH {ev.currency} event '{ev.title}' ({round(abs(delta_sec) / 60.0)}m post-release)"
                        )
            if 0 <= delta_sec <= 48 * 3600 and ev.impact in WATCHED_IMPACTS:
                if next_event is None or ev.epoch < next_event.epoch:
                    next_event = ev
                    minutes_to_next = round(delta_sec / 60.0, 1)

        headlines = self.fetch_live_headlines()
        asset_sent, sent_label, top_titles = self._compute_asset_sentiment(symbol, headlines, now)

        return SymbolNewsAssessment(
            symbol=symbol,
            in_blackout=in_blackout,
            blackout_reason=blackout_reason,
            next_event=next_event,
            minutes_to_next_event=minutes_to_next,
            asset_sentiment=asset_sent,
            sentiment_label=sent_label,
            top_headlines=top_titles,
            calendar_source=self._calendar_source,
        )

    def get_imminent_high_impact_events(
        self,
        open_symbols: Sequence[str],
        within_minutes: int = 15,
        now_epoch: Optional[int] = None,
    ) -> List[Tuple[EconomicEvent, List[str]]]:
        """Return High-Impact calendar releases occurring within N minutes that affect open financial trades."""
        fin_open = [s for s in open_symbols if s in SYMBOL_CURRENCIES]
        if not fin_open:
            return []
        now = int(now_epoch if now_epoch is not None else time.time())
        max_sec = int(within_minutes) * 60
        events = self.load_economic_calendar()
        alerts: List[Tuple[EconomicEvent, List[str]]] = []
        for ev in events:
            if ev.impact != "HIGH":
                continue
            delta_sec = ev.epoch - now
            if 0 < delta_sec <= max_sec:
                affected = [sym for sym in fin_open if ev.currency in SYMBOL_CURRENCIES[sym]]
                if affected:
                    alerts.append((ev, affected))
        return alerts

    def format_news_briefing_html(self, now_epoch: Optional[int] = None) -> str:
        """Render a Telegram HTML summary of upcoming macro releases and live Forex/Gold news tone."""
        now = int(now_epoch if now_epoch is not None else time.time())
        events = self.load_economic_calendar(force_refresh=True)
        headlines = self.fetch_live_headlines(force_refresh=True)

        upcoming = [
            ev for ev in events if ev.currency in WATCHED_CALENDAR_CURRENCIES and 0 <= (ev.epoch - now) <= 24 * 3600
        ][:8]

        lines = [
            "<b>📰 MERO TRADE MACRO NEWS &amp; CALENDAR BRIEFING</b>",
            "━━━━━━━━━━━━━━━━━━━━",
            f"<b>Calendar Source:</b> <code>{html.escape(self._calendar_source)}</code> "
            f"(Blackout: <code>-{self.blackout_before_min}m / +{self.blackout_after_min}m</code> on HIGH)",
            "",
            "<b>📅 Next 24h USD/EUR/GBP/JPY Releases:</b>",
        ]
        if upcoming:
            for ev in upcoming:
                ts_utc = time.strftime("%H:%M UTC", time.gmtime(ev.epoch))
                eta = _format_minutes_eta((ev.epoch - now) / 60.0)
                badge = "🔴 HIGH" if ev.impact == "HIGH" else "🟠 MED"
                lines.append(
                    f"• {badge} <b>{ev.currency}</b> <code>{ts_utc}</code> (in <code>{eta}</code>): "
                    f"{html.escape(ev.title, quote=False)}"
                )
        else:
            lines.append("• <i>No upcoming High/Medium USD/EUR/GBP/JPY releases in the next 24h.</i>")

        lines.append("")
        lines.append("<b>🧭 Financial Asset Macro Bias:</b>")
        for sym in ("XAUUSD", "EURUSD", "US100", "USDJPY", "GBPUSD", "EURJPY", "GBPJPY"):
            assess = self.evaluate_symbol_news(sym, now_epoch=now)
            icon = "🟢" if assess.sentiment_label == "BULLISH" else ("🔴" if assess.sentiment_label == "BEARISH" else "⚪")
            blk = " | <b>BLACKOUT ACTIVE</b>" if assess.in_blackout else ""
            next_str = (
                f" | Next: <code>{html.escape(assess.next_event.currency)} {_format_minutes_eta(assess.minutes_to_next_event or 0)}</code>"
                if assess.next_event is not None
                else ""
            )
            lines.append(
                f"• <b>{sym}</b> {icon} <code>{assess.sentiment_label} ({assess.asset_sentiment:+.2f})</code>{next_str}{blk}"
            )

        lines.append("")
        lines.append("<b>🗞️ Latest Scored Headlines:</b>")
        if headlines:
            for hl in headlines[:4]:
                lines.append(
                    f"• <code>[{html.escape(hl.source)}]</code> {html.escape(hl.title, quote=False)} "
                    f"(<i>USD {hl.usd_score:+.2f} | EUR {hl.eur_score:+.2f} | GBP {hl.gbp_score:+.2f} | JPY {hl.jpy_score:+.2f}</i>)"
                )
        else:
            lines.append("• <i>No recent live macro RSS headlines loaded yet.</i>")

        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("<i>Note: News filters govern XAUUSD, EURUSD, US100, USDJPY, GBPUSD, EURJPY &amp; GBPJPY only (Synthetics are RNG-exempt).</i>")
        return "\n".join(lines)
