"""Italian cardinal numbers and calendar expressions in administrative provisions."""
import re


def _cardinals():
    small = "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici diciassette diciotto diciannove".split()
    words = dict(enumerate(small))
    tens = "venti trenta quaranta cinquanta sessanta settanta ottanta novanta".split()
    for n in range(20, 100):
        base, digit = tens[n // 10 - 2], n % 10
        if digit in (1, 8):
            base = base[:-1]
        words[n] = base + (small[digit] if digit else "")
    for n in range(100, 1000):
        hundreds, rem = divmod(n, 100)
        base = (small[hundreds] if hundreds > 1 else "") + "cento"
        tail = words[rem] if rem else ""
        words[n] = (base[:-1] if tail.startswith("ott") else base) + tail
    return {**{s: n for n, s in words.items()}, "un": 1, "una": 1, "primo": 1}


WORDS = _cardinals()
UNITS = {"giorno": "days", "giorni": "days", "mese": "months", "mesi": "months",
         "settimana": "weeks", "settimane": "weeks", "anno": "years", "anni": "years", "per cento": "%"}
UNIT = "|".join(UNITS)
NUMBER = r"(?:\d+(?:,\d+)?|[a-zà-ú]+)"
FORWARD = re.compile(rf"\b({NUMBER})\s+({UNIT})\b", re.I)
REVERSE = re.compile(rf"\b({UNIT})\s+({NUMBER})\b", re.I)
MONTHS = "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split()
DAY = re.compile(rf"\b(\d{{1,2}}|[a-zà-ú]+)[º°]?\s+({'|'.join(MONTHS)})\b", re.I)


def number(s):
    if s[0].isdigit():
        return float(s.replace(",", "."))
    return WORDS.get(s.lower().replace("é", "e"))


def entities(text):
    for pattern in (FORWARD, REVERSE):
        for m in pattern.finditer(text):
            value, unit = m.groups() if pattern is FORWARD else m.groups()[::-1]
            n = number(value)
            if n is not None:
                yield float(n), UNITS[unit.lower()]


def dates(text):
    for match in DAY.finditer(text):
        day = number(match[1])
        if day is not None and 1 <= day <= 31:
            yield MONTHS.index(match[2].lower()) + 1, int(day)
