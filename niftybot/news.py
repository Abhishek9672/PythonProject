"""News headlines and global market snapshot."""
from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import IST
from .data import DataFeed

# ---- news headlines (live context; cannot be back-tested, so never inside the %) ----
NEWS_FEEDS = [
    ("Google News - India markets",
     "https://news.google.com/rss/search?q=Nifty+OR+Sensex+OR+%22Indian+stock+market%22+OR+RBI"
     "&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Google News - global & macro",
     "https://news.google.com/rss/search?q=%22crude+oil%22+OR+Fed+OR+%22Wall+Street%22+OR+tariff+OR+war"
     "+OR+OPEC&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Economic Times - Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Moneycontrol - Markets", "https://www.moneycontrol.com/rss/marketreports.xml"),
    ("Mint - Markets", "https://www.livemint.com/rss/markets"),
    ("Business Standard - Markets", "https://www.business-standard.com/rss/markets-106.rss"),
]
NEWS_POS = ["rally", "rallies", "surge", "soar", "jump", "gain", "record high", "all-time high", "upgrade",
            "rate cut", "cuts rate", "eases", "easing", "ceasefire", "truce", "deal", "beats", "inflow",
            "buying", "boost", "rebound", "recover", "stimulus", "cools", "upbeat", "optimism", "bull"]
NEWS_NEG = ["crash", "plunge", "slump", "tumble", "sink", "sell-off", "selloff", "falls", "fall ", "drops",
            "slide", "war", "attack", "missile", "strike on", "sanction", "tariff", "rate hike", "hikes rate",
            "downgrade", "recession", "default", "outflow", "ban", "probe", "raid", "fraud", "resign",
            "crisis", "tension", "escalat", "conflict", "terror", "curfew", "slowdown", "misses", "weak",
            "loss", "fear", "panic", "bear", "volatile", "spike in crude", "oil spikes", "inflation rises"]
NEWS_HIGH_IMPACT = {
    "central bank": ["rbi", "repo rate", "monetary policy", "fed ", "fomc", "powell", "ecb", "boj"],
    "government / politics": ["budget", "election", "exit poll", "parliament", "cabinet", "gst", "modi",
                              "government", "minister", "trump", "white house", "coalition"],
    "geopolitics": ["war", "missile", "attack", "border", "ceasefire", "sanction", "terror", "military",
                    "iran", "israel", "china", "pakistan", "russia", "ukraine"],
    "trade": ["tariff", "trade deal", "export ban", "import duty"],
    "oil & currency": ["crude", "brent", "opec", "oil price", "rupee", "dollar index"],
    "data": ["inflation", "cpi", "gdp", "jobs report", "jobs data", "payroll", "iip", "pmi"],
    "regulator / flows": ["sebi", "fii", "fpi", "dii"],
}


NEWS_MARKET_ANCHORS = (
    "nifty", "sensex", "nse", "bse", "dalal street", "indian stock", "indian market",
    "rbi", "sebi", "rupee", "inr", "fii", "fpi", "dii", "gift nifty", "bank nifty",
    "market", "stocks", "shares", "equit", "index", "indices", "futures", "options",
    "yield", "bond", "treasury", "crude", "brent", "opec", "oil price", "oil supply",
    "oil flows", "hormuz", "gold", "fed ", "fomc", "powell", "ecb", "boj",
    "repo rate", "rate cut", "rate hike", "cuts rate", "hikes rate", "monetary policy",
    "inflation", "cpi", "gdp", "jobs data", "jobs report", "payroll", "pmi", "iip",
    "tariff", "trade deal", "import duty", "export ban", "sanctions on", "oil sanctions",
    "earnings", "profit", "revenue", "ipo", "wall street", "nasdaq", "s&p", "dow",
    "nikkei", "hang seng", "kospi", "it stocks", "banking stocks", "psu", "budget", "gst",
)
NEWS_NON_MARKET_NOISE = (
    "family seeks rescue", "worker allegedly", "forced into", "fda", "peptide",
    "celebrity", "bollywood", "cricket", "ipl ", "murder", "kidnap", "horoscope",
    "recipe", "dating", "swimming the", "environmental toll", "fashion", "movie review",
)
NEWS_DIRECT_TRANSMISSION = (
    "nifty", "sensex", "stocks", "shares", "market", "equit", "rbi", "sebi", "fed ",
    "fomc", "rate", "crude", "brent", "oil", "opec", "tariff", "fii", "fpi", "rupee",
    "inflation", "cpi", "gdp", "jobs", "yield", "rally", "rallies", "tumble", "plunge",
    "crash", "sell-off", "selloff", "surge", "soar", "slump",
)


def is_market_relevant_headline(title: str) -> bool:
    """True only when a headline has a genuine India/global macro or financial-market link,
    filtering out human-interest, medical, entertainment, or non-market wire noise."""
    t = " " + title.lower() + " "
    has_anchor = any(a in t for a in NEWS_MARKET_ANCHORS)
    if not has_anchor:
        return False
    if any(noise in t for noise in NEWS_NON_MARKET_NOISE):
        # Reject human-interest / medical noise unless explicitly tied to Nifty/Sensex/crude/RBI/stocks
        hard_fin = ("nifty", "sensex", "stocks", "shares", "rbi", "sebi", "crude price", "brent")
        if not any(hf in t for hf in hard_fin):
            return False
    return True


def news_score(title: str) -> tuple[int, list[str]]:
    """Conservative market mood (+1 CALL / 0 Neutral / -1 PUT) and high-impact topics.
    Returns 0 (Neutral) unless the headline is market-relevant AND shows confident directional transmission."""
    t = " " + title.lower() + " "
    topics = [k for k, words in NEWS_HIGH_IMPACT.items() if any(w in t for w in words)]
    if not is_market_relevant_headline(title):
        return 0, []
    pos = sum(w in t for w in NEWS_POS)
    neg = sum(w in t for w in NEWS_NEG)
    diff = pos - neg
    if diff == 0:
        return 0, topics
    has_direct = any(d in t for d in NEWS_DIRECT_TRANSMISSION)
    if abs(diff) >= 2 or (abs(diff) >= 1 and has_direct):
        return (1 if diff > 0 else -1), topics
    return 0, topics


def parse_rss(xml_text: str, source: str) -> list[dict]:
    """RSS 2.0 or Atom -> [{title, time (IST), source, link}]. Bad items are skipped."""
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime
    out: list[dict] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    ns_atom = "{http://www.w3.org/2005/Atom}"
    items = root.findall(".//item") or root.findall(f".//{ns_atom}entry")
    for it in items:
        title = (it.findtext("title") or it.findtext(f"{ns_atom}title") or "").strip()
        when = it.findtext("pubDate") or it.findtext(f"{ns_atom}updated") or it.findtext(f"{ns_atom}published")
        link = it.findtext("link") or ""
        if not link:
            el = it.find(f"{ns_atom}link")
            link = el.get("href", "") if el is not None else ""
        src = it.findtext("source") or source
        try:
            ts = parsedate_to_datetime(when) if when and "," in when else pd.Timestamp(when).to_pydatetime()
            ts = (ts if ts.tzinfo else ts.replace(tzinfo=ZoneInfo("UTC"))).astimezone(IST)
        except Exception:
            continue
        if title:
            out.append({"title": title, "time": ts, "source": src.strip(), "link": link.strip()})
    return out


_NEWS_CACHE: dict = {}


def fetch_news(feeds: list = NEWS_FEEDS, max_age_h: float = 6.0, now: datetime | None = None,
               getter=None) -> tuple[list[dict], list[str]]:
    """Recent headlines from all feeds (cached 5 min). Returns (items, failed feed names)."""
    import requests
    now = now or datetime.now(IST)
    items, failed = [], []
    for name, url in feeds:
        hit = _NEWS_CACHE.get(url)
        if hit and time.time() - hit[0] < 300 and getter is None:
            got = hit[1]
        else:
            try:
                if getter:
                    text = getter(url)
                else:
                    resp = requests.get(url, timeout=8, headers={"User-Agent": DataFeed.UA,
                                                                 "Accept": "application/rss+xml, application/xml, text/xml"})
                    if resp.status_code != 200:
                        failed.append(f"{name} (HTTP {resp.status_code})")
                        continue
                    text = resp.text
                got = parse_rss(text, name)
                if getter is None and got:
                    _NEWS_CACHE[url] = (time.time(), got)
            except Exception:
                failed.append(f"{name} (no response)")
                continue
        if not got:
            failed.append(f"{name} (empty or blocked)")
        items += got
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["time"], reverse=True):
        words = "".join(ch if ch.isalnum() else " " for ch in it["title"].lower()).split()
        key = " ".join(sorted(set(words)))            # same story reworded by two feeds -> once
        age_h = (now - it["time"]).total_seconds() / 3600
        if key in seen or age_h > max_age_h or age_h < -0.5:
            continue
        if not is_market_relevant_headline(it["title"]):
            continue
        seen.add(key)
        it["mood"], it["topics"] = news_score(it["title"])
        it["age_min"] = max(0, int(age_h * 60))
        out.append(it)
    return out, failed


def news_summary(items: list[dict], breaking_min: int = 30) -> dict:
    hi = [i for i in items if i["topics"]]
    recent_hi = [i for i in hi if i["age_min"] <= breaking_min]
    moods = [i["mood"] for i in items]
    mood = float(np.mean(moods)) if moods else 0.0
    return {"n": len(items), "mood": mood, "pos": moods.count(1), "neg": moods.count(-1), "all": items,
            "high_impact": hi, "breaking": recent_hi,
            "breaking_neg": [i for i in recent_hi if i["mood"] < 0],
            "breaking_pos": [i for i in recent_hi if i["mood"] > 0]}


def news_lines(ns: dict, failed: list[str], top: int = 6) -> list[str]:
    lines = []
    if not ns["n"]:
        lines.append("  NEWS: no headlines available" + (f" ({', '.join(failed)} failed)" if failed else ""))
        return lines
    tone = "negative" if ns["mood"] <= -0.15 else "positive" if ns["mood"] >= 0.15 else "mixed"
    lines.append(f"  NEWS (last 6 h, {ns['n']} headlines): mood {tone} - {ns['pos']} positive, {ns['neg']} negative"
                 + (f"  [unavailable: {', '.join(failed)}]" if failed else ""))
    if ns["breaking"]:
        lines.append(f"      !! {len(ns['breaking'])} HIGH-IMPACT headline(s) in the last 30 min - expect sharper moves")
    for i in ns["high_impact"][:top]:
        tag = {1: "CALL side", -1: "PUT side ", 0: "   -     "}[i["mood"]]
        lines.append(f"      {tag} {i['age_min']:>3} min ago [{', '.join(i['topics'])}] {i['title'][:110]}"
                     f" ({i['source'][:25]})")
    lines.append("      Headline mood is read from keywords, can't be back-tested, and is NOT in the %. "
                 "It can only block a CALL/PUT, never create one.")
    return lines


GLOBAL_PANEL = [("es_fut", "S&P fut"), ("nq_fut", "Nasdaq fut"), ("crude", "Brent"), ("usdinr", "USD/INR"),
                ("^N225", "Nikkei"), ("^HSI", "Hang Seng"), ("^KS11", "KOSPI"), ("^GDAXI", "DAX"),
                ("GC=F", "Gold"), ("DX-Y.NYB", "Dollar idx"), ("^TNX", "US 10y"), ("^VIX", "US VIX")]


def global_snapshot(extra: dict, ext: dict) -> list[dict]:
    """30-min and 24-h moves of the main world markets, from data already downloaded."""
    out = []
    for k, lab in GLOBAL_PANEL:
        d = extra.get(k) if k in extra else (ext or {}).get(k)
        if d is None or not len(d):
            continue
        c = d["Close"].dropna()
        if len(c) < 7:
            continue
        m30 = (c.iloc[-1] / c.iloc[-7] - 1) * 100
        prev = c[c.index <= c.index[-1] - pd.Timedelta(hours=20)]
        m24 = (c.iloc[-1] / prev.iloc[-1] - 1) * 100 if len(prev) else None
        out.append({"name": lab, "m30": round(float(m30), 2), "m24": None if m24 is None else round(float(m24), 2),
                    "last": round(float(c.iloc[-1]), 2), "at": c.index[-1].strftime("%H:%M")})
    return out


def global_lines(snap: list[dict]) -> list[str]:
    if not snap:
        return ["  GLOBAL NOW: unavailable"]
    parts = [f"{g['name']} {g['m30']:+.2f}% (30m)" + (f", {g['m24']:+.2f}% (24h)" if g["m24"] is not None else "")
             for g in snap]
    return ["  GLOBAL NOW: " + "; ".join(parts)]
