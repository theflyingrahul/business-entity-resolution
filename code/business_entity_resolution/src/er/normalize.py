"""Cleaning names and addresses.

Based on what we saw in the EDA (notebooks/01_eda.ipynb):
- names: typos, legal suffix swaps, junk prefixes, domains as names, dba/aka, Indic scripts, repeated words
- addresses: null tokens, state codes vs full names (and in native script), abbreviations, house numbers
  with zeros in front / ranges / letters, "No." / "Door No" markers

Country is used only to pick the state name mapping. Unknown countries (France) just skip that step.

Main entry points:
    normalize_name(raw)            -> (name_norm, name_alt, is_domain)
    name_core(name_norm)           -> name without legal words / filler, repeated words removed
    normalize_address(raw, country)
    house_number(addr_norm)
    normalize_frame(df)            -> adds all the columns above, runs in parallel
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from anyascii import anyascii

# ---------------------------------------------------------------- shared

NULLS = re.compile(r"<\s*null\s*>|\bnull\b|\bnone\b|\bnan\b|\bn/a\b", re.I)
NON_ALNUM = re.compile(r"[^a-z0-9]+")


ELIDED = re.compile(r"\b(?:l|d|qu)'(?=[a-z])", re.I)  # french l'/d'/qu' glued to the next word


def _ascii_lower(s):
    s = s.replace("’", "'").replace("‘", "'")
    s = re.sub(r"\b[nN]\s?[°º]", " no ", s)  # N° 12 -> no 12 (anyascii would give "ndeg")
    s = ELIDED.sub("", s)
    if not s.isascii():
        s = anyascii(s)
    return s.lower()


def _squash(s):
    return " ".join(NON_ALNUM.sub(" ", s).split())


# ---------------------------------------------------------------- names

DOMAIN = re.compile(r"\b([a-z0-9][a-z0-9-]*)\.(?:co\.in|com|in|net|org|co|fr|biz|info|us)\b")
DBA = re.compile(r"\b(?:dba|aka|fka|doing business as|trading as|formerly known as|formerly)\b")

# variants -> one canonical form (applied to single tokens after cleaning)
LEGAL_CANON = {
    "incorporated": "inc", "corporation": "corp", "limited": "ltd", "private": "pvt",
    "company": "co", "corpn": "corp", "pvtltd": "pvt ltd", "compagnie": "cie",
    # what anyascii gives for the Indic spellings
    "praivet": "pvt", "limitedd": "ltd", "elelpi": "llp", "elelsi": "llc", "inkorporeted": "inc",
    # Bengali / Odia, Tamil, Malayalam, Punjabi spellings (the most common leftovers in Indic-script names)
    "praibhet": "pvt", "piraivet": "pvt", "praivrr": "pvt",
    "limitet": "ltd", "limirrd": "ltd", "limtid": "ltd",
}

# dropped when making the core name
LEGAL = set("""
inc corp ltd pvt co llc llp lp plc pllc pc pa na tbk gmbh ag bv nv pty srl spa oy ab
sarl sas sasu sa eurl sci snc selarl scop cie ei eirl sca
esq dds md od cpa phd dvm
""".split())
FILLER = set("""
the and of et services service center centre partners group groupe enterprises company holdings
sons brothers fils freres societe ste ets etablissements
de des du la le les
""".split())
HONORIFIC = set("mr mrs ms dr smt shri sri kumari mx m s".split())
STOP = LEGAL | FILLER | HONORIFIC


def normalize_name(raw):
    """Returns (name_norm, name_alt, is_domain).

    name_alt is the part after "dba" / "aka" / "fka" if there is one (usually that's the name
    S1 has), otherwise "". name_norm is the full name with the marker word removed.
    """
    s = _ascii_lower(NULLS.sub(" ", raw))
    s = s.replace("m/s", " ").replace("a/k/a", " aka ").replace("f/k/a", " fka ").replace("d/b/a", " dba ")
    s = re.sub(r"\bd\.?b\.?a\.?(?=\s|$)", " dba ", s)
    is_domain = bool(DOMAIN.search(s))
    s = DOMAIN.sub(r" \1 ", s)
    s = re.sub(r"#\s?\d+|\d{7,}", " ", s)        # store numbers, phone numbers
    s = s.replace("'", "").replace(".", "")       # alaine's -> alaines, l.l.c. -> llc
    s = s.replace("&", " and ").replace("+", " and ")
    s = _squash(s)
    s = re.sub(r"\bpra li\b", "pvt ltd", s)       # Hindi short form of Pvt Ltd
    s = " ".join(LEGAL_CANON.get(t, t) for t in s.split())

    alt = ""
    m = DBA.search(s)
    if m:
        left, right = s[:m.start()].strip(), s[m.end():].strip()
        alt = right if right else left
        s = f"{left} {right}".strip()
    return s, alt, is_domain


def name_core(name_norm):
    """Name without legal words, filler words and honorifics, repeated words removed.

    "llc crystal staffing solutions" -> "crystal staffing solutions"
    "orellana investments investments llc" -> "orellana investments"
    Falls back to the full name if nothing is left.
    """
    toks = name_norm.split()
    core = list(dict.fromkeys(t for t in toks if t not in STOP))
    return " ".join(core) if core else " ".join(dict.fromkeys(toks))


# ---------------------------------------------------------------- addresses

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "district of columbia": "dc",
    "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id", "illinois": "il",
    "indiana": "in", "iowa": "ia", "kansas": "ks", "kentucky": "ky", "louisiana": "la",
    "maine": "me", "maryland": "md", "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny",
    "north carolina": "nc", "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or",
    "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc", "south dakota": "sd",
    "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt", "virginia": "va",
    "washington": "wa", "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy",
    "puerto rico": "pr",
}

# India: codes / native script / other spellings -> the name S1 uses.
# Taken from the train data (which S1 state each variant shows up next to in true pairs).
IN_STATES = {
    "mh": "maharashtra", "महाराष्ट्र": "maharashtra",
    "dl": "delhi", "दिल्ली": "delhi",
    "up": "uttar pradesh", "उत्तर प्रदेश": "uttar pradesh",
    "ka": "karnataka", "ಕರ್ನಾಟಕ": "karnataka",
    "tn": "tamil nadu", "தமிழ்நாடு": "tamil nadu",
    "gj": "gujarat", "ગુજરાત": "gujarat",
    "wb": "west bengal", "পশ্চিমবঙ্গ": "west bengal",
    "tg": "telangana", "ts": "telangana", "తెలంగాణ": "telangana",
    "hr": "haryana", "हरियाणा": "haryana",
    "rj": "rajasthan", "राजस्थान": "rajasthan",
    "kl": "kerala", "keralam": "kerala", "കേരളം": "kerala",
    "mp": "madhya pradesh", "मध्य प्रदेश": "madhya pradesh",
    "br": "bihar", "बिहार": "bihar",
    "ap": "andhra pradesh", "ఆంధ్రప్రదేశ్": "andhra pradesh",
    "pb": "punjab", "ਪੰਜਾਬ": "punjab",
    "od": "orissa", "or": "orissa", "odisha": "orissa", "ଓଡ଼ିଶା": "orissa",
}
# France: S1 writes the region, S2/S3 often the department. Only these show up in the data.
FR_REGIONS = {
    "nord": "hauts-de-france", "pas-de-calais": "hauts-de-france",
    "gironde": "nouvelle-aquitaine", "loire-atlantique": "pays de la loire",
}
STATE_MAPS = {"US": US_STATES, "India": IN_STATES, "France": FR_REGIONS}

CITY_ALIAS = {
    "bombay": "mumbai", "bengaluru": "bangalore", "calcutta": "kolkata", "gurugram": "gurgaon",
    "poona": "pune", "trivandrum": "thiruvananthapuram", "baroda": "vadodara", "madras": "chennai",
    "hyd": "hyderabad", "ahmadabad": "ahmedabad",
}

ADDR_CANON = {
    # street types
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave",
    "drive": "dr", "lane": "ln", "boulevard": "blvd", "bd": "blvd", "bld": "blvd", "court": "ct",
    "circle": "cir", "place": "pl", "terrace": "ter", "trail": "trl", "highway": "hwy",
    "parkway": "pkwy", "square": "sq", "suite": "ste", "apartment": "apt", "floor": "fl",
    "building": "bldg", "sector": "sec", "nagar": "ngr",
    # french
    "r": "rue", "imp": "impasse", "ch": "chemin", "all": "allee", "rte": "route", "fbg": "faubourg",
    # directions
    "north": "n", "south": "s", "east": "e", "west": "w",
    "northeast": "ne", "northwest": "nw", "southeast": "se", "southwest": "sw",
    # typos we saw a lot
    "ciyt": "city", "townshiip": "township",
    **CITY_ALIAS,
}
ORDINAL_WORDS = {
    w: f"{i}th" for i, w in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
        "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)
}
ORDINAL_NUM = re.compile(r"^(\d+)(?:st|nd|rd|th)$")
HNUM_TOKEN = re.compile(r"^0*(\d+)(?:[a-z]|bis|ter)?$")
NO_MARKER = re.compile(r"\b(?:h|d|door|house|flat|plot|shop|khasra)?\s?no\b|\bhno\b|\bdno\b|\bc/o\b")


def normalize_address(raw, country=""):
    """Cleaned address. Comma parts that are a state name / code get mapped to one form."""
    if not raw:
        return ""
    s = NULLS.sub(" ", raw)
    states = STATE_MAPS.get(country, {})
    if states:
        parts = [p.strip() for p in s.split(",")]
        s = ", ".join(states.get(p.lower(), p) for p in parts)
    s = _ascii_lower(s)
    s = s.replace("'", "").replace("#", " ").replace(".", " ")
    s = NO_MARKER.sub(" ", s)
    toks = []
    for t in _squash(s).split():
        t = ADDR_CANON.get(t, t)
        t = ORDINAL_WORDS.get(t, t)
        m = ORDINAL_NUM.match(t)
        if m:
            t = f"{int(m.group(1))}th"
        elif t.isdigit():
            t = str(int(t))  # "0684" -> "684"
        toks.append(t)
    return " ".join(toks)


def house_number(addr_norm):
    """First number-looking token, zeros in front and letters at the end removed ("005208" -> "5208",
    "1056c" -> "1056"). Ordinals like "45th" are skipped. "" if there's none."""
    for t in addr_norm.split():
        m = HNUM_TOKEN.match(t)
        if m:
            return m.group(1)
    return ""


def address_numbers(addr_norm):
    """All numbers in the address (zeros in front removed), space separated."""
    return " ".join(dict.fromkeys(str(int(n)) for n in re.findall(r"\d+", addr_norm)))


# ---------------------------------------------------------------- whole dataframe

COLUMNS = ["name_norm", "name_alt", "name_core", "is_domain", "is_indic", "addr_norm", "hnum", "addr_nums"]
INDIC = re.compile("[ऀ-ൿ]")


def _normalize_rows(names, addrs, countries):
    out = []
    for name, addr, country in zip(names, addrs, countries):
        n, alt, dom = normalize_name(name)
        a = normalize_address(addr, country)
        out.append((n, alt, name_core(n), dom, bool(INDIC.search(name)), a, house_number(a), address_numbers(a)))
    return out


def normalize_frame(df, workers=None, chunk=200_000):
    """Adds the normalized columns (see COLUMNS) to a source dataframe. Runs in parallel."""
    names = df.business_name.tolist()
    addrs = df.business_address.tolist()
    countries = df.country.tolist()
    chunks = [(names[i:i + chunk], addrs[i:i + chunk], countries[i:i + chunk]) for i in range(0, len(df), chunk)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if len(chunks) == 1 or workers == 1:
        rows = [r for c in chunks for r in _normalize_rows(*c)]
    else:
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for res in ex.map(_normalize_rows, *zip(*chunks)) for r in res]
    return df.assign(**dict(zip(COLUMNS, map(list, zip(*rows))))) if rows else df.assign(**{c: [] for c in COLUMNS})


# bump this when the cleaning changes, so old caches aren't used by mistake
NORM_VERSION = 3


def load_normalized(split, src, columns=None, refresh=False, **read_kw):
    """Normalized version of one source file, cached in data/cache (first call takes ~1 min per 5M rows).

    split: "train" / "test", src: "s1" / "s2" / "s3". Use columns=[...] to save memory.
    """
    from .config import CACHE_DIR, source_paths
    from .io import read_source

    path = CACHE_DIR / f"norm_v{NORM_VERSION}_{split}_{src}.parquet"
    if refresh or not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        normalize_frame(read_source(source_paths(split)[src])).to_parquet(path, index=False)
    return pd.read_parquet(path, columns=columns, **read_kw)
