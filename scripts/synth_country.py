"""Synthetic training data for a country the labels don't cover (France), made from its real S1 records.

For each sampled S1 record it writes source-2 and source-3 style copies with the kinds of noise the real sources
show (case, street-type and legal-form variants, region -> department, reordered parts, house-number formats,
typos, accents, extra or missing words, domain names), plus decoys that are NOT matches: the same name start at
another address, the same street with another number, other businesses. How many copies and decoys follows the
train data (per S1: 0-5 matches per source, ~26% of source records match no S1). Labels come from construction.

The synthetic S1s get new ids (all in the train split, so val and holdout stay real) and their own country tag (e.g. FRsyn), so `train --train-countries US,India,FRsyn`
uses them and the per-country val table shows them apart. Their candidates come from a char-3gram TF-IDF blocker
over the synthetic records only, scored like the rank candidates: 2 / (60 + rank).

Writes an overlay data folder: the real train data plus the synthetic rows (normalized caches, ground truth,
candidates <cands>syn_train.parquet); every other file is a link to the real one. Point ER_DATA_DIR at it.

Tested 2026-09-26 with US as the stand-in (stage 1 LightGBM, candidates_e5rr, val): trained on India only, real US
(unseen) scores 0.9713; trained on India + 100k synthetic US S1s from the test records, real US drops to 0.9531
(precision 0.990 -> 0.971) while synthetic US val reaches 0.990. The synthetic pairs teach patterns that don't hold
on real data, so this is NOT used for France as it stands.

    python scripts/synth_country.py --country France --n 100000 --tag FRsyn --cands candidates_spladee5 \
        --data-dir data --out-dir data_syn
"""
import argparse
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/business_entity_resolution/src"))

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- per-country vocab

US_STATE_NAMES = None  # filled from er.normalize.US_STATES (name -> code)

STREET = {
    "US": {"street": ["St", "Str", "St."], "avenue": ["Ave", "Av", "Ave."], "road": ["Rd", "Rd."], "drive": ["Dr", "Dr."],
           "lane": ["Ln"], "boulevard": ["Blvd"], "court": ["Ct"], "parkway": ["Pkwy"], "place": ["Pl"],
           "terrace": ["Ter"], "circle": ["Cir"], "highway": ["Hwy"], "trail": ["Trl"], "square": ["Sq"]},
    "France": {"rue": ["R", "R."], "avenue": ["AV", "Av.", "Av"], "boulevard": ["BD", "Bd"], "impasse": ["IMP.", "Imp"],
               "chemin": ["CH", "Ch."], "place": ["PL", "Pl."], "quai": ["Q.", "Q"], "allée": ["All.", "Allee"],
               "allee": ["All."], "route": ["Rte"], "faubourg": ["Fbg"], "cours": ["Crs"], "square": ["Sq"]},
    "India": {"road": ["Rd", "Rd."], "nagar": ["Ngr"], "sector": ["Sec", "Sec."], "street": ["St"], "colony": ["Col"],
              "marg": ["Mg"], "cross": ["Crs"], "main": ["Mn"]},
}
LEGAL = {
    "US": ["LLC", "Inc", "Inc.", "Corp", "Co", "PLLC", "PC", "Ltd", "LLP", "L.L.C.", "Corporation", "Incorporated", "P.C."],
    "France": ["SARL", "SAS", "SASU", "SA", "EURL", "SCI", "EI", "S.A.R.L.", "Sàrl", "S.C.I.", "S.A.S.", "Sa", "Cie"],
    "India": ["Pvt Ltd", "Private Limited", "LLP", "Ltd", "Pvt. Ltd.", "Limited", "Enterprises"],
}
ADD_WORDS = {
    "US": ["Center", "Services", "Group", "Partners", "Solutions", "Co", "Inc", "West", "Holdings", "Riverside"],
    "France": ["France", "Club", "Développement", "Fils", "Groupe", "Services", "+ Fils", "+ Associés", "Holding",
               "Participations", "Distribution", "International"],
    "India": ["Enterprises", "Traders", "Services", "Group", "Solutions", "Industries", "and Sons"],
}
# region (as S1 writes it) -> other ways sources write it; cities pick their department
FR_DEPT = {"lille": "Nord", "roubaix": "Nord", "tourcoing": "Nord", "dunkerque": "Nord", "calais": "Pas-de-Calais",
           "bordeaux": "Gironde", "pessac": "Gironde", "la teste-de-buch": "Gironde", "lège-cap-ferret": "Gironde",
           "merignac": "Gironde", "mérignac": "Gironde", "nantes": "Loire-Atlantique", "saint-nazaire": "Loire-Atlantique",
           "saint-herblain": "Loire-Atlantique", "pornic": "Loire-Atlantique", "la baule-escoublac": "Loire-Atlantique",
           "rezé": "Loire-Atlantique"}
FR_REGION_DEPT = {"hauts-de-france": "Nord", "nouvelle-aquitaine": "Gironde", "pays de la loire": "Loire-Atlantique"}
NUM_FORMATS = {
    "US": ["{n}", "{n}.", "##{n}", "#{n}", "0{n}", "00{n}"],
    "France": ["{n}", "N° {n}", "N°{n}", "NO. {n}", "No {n}", "#{n}", "({n})", "{n} -", "00{n}", "{n}."],
    "India": ["{n}", "No. {n}", "No.{n}", "#{n}", "Door No {n}", "{n}/"],
}
ACCENT = {"a": "àáâä", "e": "éèêë", "i": "íîï", "o": "óôö", "u": "úùûü", "c": "ç", "A": "ÀÁÂ", "E": "ÉÈÊ"}


class Noise:
    def __init__(self, country, rng):
        self.c, self.r = country, rng
        self.street = STREET.get(country, {})
        self.legal = LEGAL.get(country, [])
        self.legal_set = {x.lower().replace(".", "") for x in self.legal}
        self.add = ADD_WORDS.get(country, [])

    # -------- small ops
    def typo(self, w):
        r = self.r
        if len(w) < 4 or not w.isalpha():
            return w
        i = r.randrange(1, len(w) - 1)
        op = r.random()
        if op < .3:
            return w[:i] + w[i + 1:]
        if op < .55:
            return w[:i] + w[i] + w[i:]
        if op < .8:
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        return w[:i] + r.choice("aeiourstnl") + w[i + 1:]

    def accent(self, w):
        idx = [i for i, ch in enumerate(w) if ch in ACCENT]
        if not idx:
            return w
        i = self.r.choice(idx)
        return w[:i] + self.r.choice(ACCENT[w[i]]) + w[i + 1:]

    def strip_accents(self, s):
        from anyascii import anyascii
        return "".join(ch if ch.isascii() else (anyascii(ch) if len(anyascii(ch)) == 1 else ch) for ch in s)

    # -------- names
    def name(self, raw, style):
        r = self.r
        words = raw.split()
        legal = [w for w in words if w.lower().replace(".", "") in self.legal_set]
        core = [w for w in words if w not in legal]
        if not core:
            core, legal = words, []
        # legal form: keep / drop / swap / add / bracket / move to front
        x = r.random()
        if legal and x < .3:
            legal = []
        elif legal and x < .45:
            legal = [r.choice(self.legal)]
        elif not legal and x < .15 and self.legal:
            legal = [r.choice(self.legal)]
        if legal and r.random() < .12:
            legal = [f"[{legal[0]}]" if r.random() < .5 else f"({legal[0]})"] + legal[1:]
        n_ops = r.choices([0, 1, 2, 3], [.25, .4, .25, .1])[0]
        for _ in range(n_ops):
            y = r.random()
            if y < .2:
                i = r.randrange(len(core))
                core[i] = self.typo(core[i])
            elif y < .32 and len(core) > 1:
                del core[r.randrange(1, len(core))]
            elif y < .47 and self.add:
                core.append(r.choice(self.add))
            elif y < .57 and len(core) > 1:
                r.shuffle(core)
            elif y < .67:
                i = r.randrange(len(core))
                core[i] = self.accent(core[i])
            elif y < .74 and len(core) > 1:
                i = r.randrange(len(core) - 1)
                core[i:i + 2] = [core[i] + r.choice(["-", "", " "]) + core[i + 1]]
            elif y < .8:
                core = [w.replace("&", "").strip() for w in core if w != "&"] or core
            elif y < .86:
                i = r.randrange(len(core))
                core.insert(i, core[i])  # repeated word
                del core[i]
        if r.random() < .05:  # domain as name
            dom = "".join(re.sub(r"[^a-z]", "", self.strip_accents(w).lower()) for w in core[:3])
            return (dom or "site") + r.choice([".com", ".fr" if self.c == "France" else ".com", ".net"])
        out = legal + core if (legal and r.random() < .12) else core + legal
        s = " ".join(out)
        if r.random() < .06:
            s = s.replace(" ", "  ", 1)
        case = r.random()
        if case < (.1 if style == 2 else .06):
            s = s.upper()
        elif case < .16:
            s = s.lower()
        return s

    # -------- addresses
    def split_addr(self, raw):
        """-> number, street, extras, city, region (best effort; S1 parts come in varying order)."""
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        num, street, extras, rest = "", "", [], []
        for p in parts:
            m = re.match(r"^(\d+[A-Za-z]?(?:\s?(?:bis|ter|[a-d]))?)\s+(.*)$", p)
            if not street and m and len(m.group(2)) > 2:
                num, street = m.group(1), m.group(2)
            elif not street and self._is_street(p):
                street = p
            else:
                rest.append(p)
        region = ""
        if rest and self._is_region(rest[-1]):
            region = rest.pop()
        elif rest and self._is_region(rest[0]):
            region = rest.pop(0)
        city = rest.pop() if rest else ""
        extras = rest
        return num, street, extras, city, region

    def _is_street(self, p):
        return any(w.lower().strip(".") in self.street for w in p.split())

    def _is_region(self, p):
        q = p.lower()
        if self.c == "US":
            return len(p) == 2 and p.isupper() or q in US_STATE_NAMES
        if self.c == "France":
            return q in FR_REGION_DEPT or q in {"nord", "gironde", "loire-atlantique", "pas-de-calais"}
        return False

    def address(self, raw, style):
        r = self.r
        num, street, extras, city, region = self.split_addr(raw)
        words = street.split()
        # street type abbreviation
        for i, w in enumerate(words):
            k = w.lower().strip(".")
            if k in self.street and r.random() < (.75 if style == 2 else .4):
                words[i] = r.choice(self.street[k])
        if words and r.random() < .15:
            i = r.randrange(len(words))
            words[i] = self.typo(words[i])
        if self.c == "France" and words and r.random() < .3:
            words = [w for w in (self.strip_accents(" ".join(words))).split()]
        street = " ".join(words)
        # house number
        if num:
            y = r.random()
            if y < .06:
                num = ""
            elif y < .12 and len(num) > 1:
                num = num[1:] if r.random() < .5 else num[:-1]  # shortened (5201 -> 201)
            elif y < .15:
                num = str(int(re.sub(r"\D", "", num) or 0) + r.choice([-2, 2, 1, 10]))
            if num and r.random() < .3:
                num = r.choice(NUM_FORMATS.get(self.c, ["{n}"])).format(n=num)
        # extras (unit, floor, building) often dropped
        extras = [e for e in extras if r.random() < .5]
        # city
        if city and r.random() < .06:
            city = self.typo(city)
        if self.c == "France" and city.lower().startswith("saint-") and r.random() < .4:
            city = "St-" + city[6:]
        if self.c == "US" and city and r.random() < .04:
            city = city + r.choice([" City", " CTY"])
        # region: keep / other form / drop
        y = r.random()
        if self.c == "US" and region:
            code = region.upper() if len(region) == 2 else US_STATE_NAMES.get(region.lower(), region)
            full = next((n.title() for n, c in US_STATE_NAMES.items() if c == code.lower()), region)
            region = (code if y < .8 else full) if style == 2 else (full if y < .85 else code)
        elif self.c == "France" and region:
            dept = FR_DEPT.get(city.lower().replace("st-", "saint-"), FR_REGION_DEPT.get(region.lower(), region))
            region = (region if y < .35 else dept if y < .65 else "") if style == 2 else \
                     (region if y < .45 else dept if y < .75 else "")
        elif region and y < .2:
            region = ""
        line = f"{num} {street}".strip()
        parts = [line] + extras + [city] + ([region] if region else [])
        parts = [p for p in parts if p]
        if r.random() < .15 and len(parts) > 2:  # rotated order, as S1/S2/S3 sometimes write it
            k = r.randrange(1, len(parts))
            parts = parts[k:] + parts[:k]
        if r.random() < .02:
            parts.insert(r.randrange(len(parts) + 1), "<NULL>")
        if style == 2:
            upper = [p.upper() for p in parts]
            if region and r.random() < .6:  # S2 keeps the region / department as written
                upper = [p.upper() if p != region else p for p in parts]
            parts = upper if r.random() < .8 else parts
        else:
            parts = [" ".join(w[:1].upper() + w[1:].lower() if w.isalpha() else w for w in p.split()) for p in parts] \
                if r.random() < .6 else parts
        return ", ".join(parts)

    def record(self, name, addr, style):
        return self.name(name, style), self.address(addr, style)


# ---------------------------------------------------------------- generation

N_MATCH = [.13, .357, .296, .152, .054, .011]  # per S1 and source, from train (same for US and India)
UNMATCHED_PER_S1 = 0.6  # ~26% of each source's records match no S1


def generate(s1, country, rng, noise):
    """s1: DataFrame entity_id (new ids), business_name, business_address. -> s2, s3 (entity_id, name, address), gt."""
    names, addrs = s1.business_name.tolist(), s1.business_address.tolist()
    n = len(s1)
    out = {2: [], 3: []}
    gt = {}
    for i in range(n):
        m = []
        for src in (2, 3):
            k = rng.choices(range(len(N_MATCH)), N_MATCH)[0]
            for _ in range(k):
                nm, ad = noise.record(names[i], addrs[i], src)
                out[src].append((nm, ad, i))
                m.append((src, len(out[src]) - 1))
            # decoys: not a match of any S1
            d = np.random.default_rng(rng.randrange(1 << 30)).poisson(UNMATCHED_PER_S1)
            for _ in range(d):
                y = rng.random()
                # j gives other name words, k the address: never both from the same S1, or the decoy would be
                # a near copy of S1 j at its own address, i.e. a true match labelled as not one
                j, k = (rng.randrange(n) for _ in range(2))
                while n > 2 and len({i, j, k}) < 3:
                    j, k = (rng.randrange(n) for _ in range(2))
                if y < .5:  # same name start, other business words, an unrelated address
                    w, wj = names[i].split(), names[j].split()
                    nm = " ".join(w[:rng.choice([1, 2])] + rng.sample(wj, min(2, len(wj))))
                    ad = addrs[k]
                elif y < .65:  # same name, same street, another number
                    nm = names[i]
                    ad = re.sub(r"\b(\d+)\b", lambda mo: str(int(mo.group(1)) + rng.randint(3, 400)), addrs[i], count=1)
                    if ad == addrs[i]:
                        ad = addrs[k]
                else:  # another business: words mixed from two S1 names, a third S1's address
                    nm = " ".join(names[j].split()[:2] + names[i].split()[-1:])
                    ad = addrs[k]
                nm, ad = noise.record(nm, ad, src)
                out[src].append((nm, ad, -1))
        gt[i] = m
    frames = {}
    for src in (2, 3):
        frames[src] = pd.DataFrame(out[src], columns=["business_name", "business_address", "owner"])
    return frames, gt


def new_ids(prefix, n, taken, rng, keep=None):
    """n new ids not in taken; keep: extra test an id must pass (S1s: only ids that land in the train split)."""
    ids = set()
    while len(ids) < n:
        for x in rng.integers(10**8, 10**9, size=n - len(ids) + 1000):
            s = f"{prefix}-{x}"
            if s not in taken and s not in ids and (keep is None or keep(s)):
                ids.add(s)
                if len(ids) == n:
                    break
    return list(ids)


def tfidf_block(s1n, cn, k):
    """Top k candidates per S1 by TF-IDF cosine over the words of 'name_core addr_norm' (words in more than 1% of
    the records dropped, so the product stays sparse)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    a = (s1n.name_core.fillna("") + " " + s1n.addr_norm.fillna("")).tolist()
    b = (cn.name_core.fillna("") + " " + cn.addr_norm.fillna("")).tolist()
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", max_df=0.01, min_df=1, dtype=np.float32, sublinear_tf=True)
    vec.fit(a + b)
    A, B = vec.transform(a), vec.transform(b).T.tocsr()
    s1_i, c_i, rank = [], [], []
    for lo in range(0, A.shape[0], 5000):
        S = (A[lo:lo + 5000] @ B).tocsr()
        for r_ in range(S.shape[0]):
            st, en = S.indptr[r_], S.indptr[r_ + 1]
            idx, val = S.indices[st:en], S.data[st:en]
            if len(idx) > k:
                top = np.argpartition(-val, k)[:k]
                idx, val = idx[top], val[top]
            o = np.argsort(-val, kind="stable")
            s1_i.append(np.full(len(o), lo + r_)); c_i.append(idx[o]); rank.append(np.arange(1, len(o) + 1))
        log(f"  blocked {min(lo + 5000, A.shape[0]):,}/{A.shape[0]:,}")
    return np.concatenate(s1_i), np.concatenate(c_i), np.concatenate(rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True, help="France / US / India (whose S1 records and noise vocab)")
    ap.add_argument("--src", default="test", help="split the S1 records come from (test for France)")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--tag", required=True, help="country name the synthetic S1s get, e.g. FRsyn")
    ap.add_argument("--cands", required=True, help="real train candidates name, e.g. candidates_spladee5")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.environ["ER_DATA_DIR"] = str(Path(args.data_dir).resolve())
    from er import normalize as N
    from er.normalize import NORM_VERSION, normalize_frame
    global US_STATE_NAMES
    US_STATE_NAMES = N.US_STATES

    data, out = Path(args.data_dir).resolve(), Path(args.out_dir).resolve()
    rng, nrng = random.Random(args.seed), np.random.default_rng(args.seed)
    src = pd.read_csv(data / args.src / f"{args.src}_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
    src = src[src.country == args.country].sample(n=min(args.n, (src.country == args.country).sum()), random_state=args.seed)
    log(f"{len(src):,} {args.country} S1 records from {args.src}")

    frames, gt = generate(src.reset_index(drop=True), args.country, rng, Noise(args.country, rng))
    taken = {}
    for s in (1, 2, 3):
        ids = pd.read_parquet(data / "cache" / f"norm_v{NORM_VERSION}_train_s{s}.parquet", columns=["entity_id"]).entity_id
        taken[s] = set(ids)
    del ids
    from er.split import split_of
    # all synthetic S1s go to the train split, so val and holdout stay real data only
    s1 = pd.DataFrame({"entity_id": new_ids("S1", len(src), taken[1], nrng, lambda i: split_of(i) == "train"), "business_name": src.business_name.values,
                       "business_address": src.business_address.values, "country": args.country})
    for s in (2, 3):
        f = frames[s]
        f.insert(0, "entity_id", new_ids(f"S{s}", len(f), taken[s], nrng))
        f["country"] = args.country
    del taken
    log(f"synthetic records: S2 {len(frames[2]):,}, S3 {len(frames[3]):,}; "
        f"matched share {np.mean([(frames[s].owner >= 0).mean() for s in (2, 3)]):.3f}")
    gt_rows = pd.DataFrame({"source1_entity_id": s1.entity_id,
                            "matched_entity_ids": [",".join(frames[s].entity_id.iat[j] for s, j in gt[i])
                                                   for i in range(len(s1))]})

    norm = {1: normalize_frame(s1)}
    for s in (2, 3):
        norm[s] = normalize_frame(frames[s].drop(columns=["owner"]))
    norm[1]["country"] = args.tag
    log("normalized")

    cand = pd.concat([norm[2][["entity_id", "name_core", "addr_norm"]], norm[3][["entity_id", "name_core", "addr_norm"]]],
                     ignore_index=True)
    s1_i, c_i, rank = tfidf_block(norm[1], cand, args.k)
    cands = pd.DataFrame({"s1_id": norm[1].entity_id.values[s1_i], "cand_id": cand.entity_id.values[c_i],
                          "block_score": (2.0 / (60 + rank)).astype(np.float32)})
    true = {(a, b) for a, bs in zip(gt_rows.source1_entity_id, gt_rows.matched_entity_ids) for b in bs.split(",") if b}
    hit = sum((a, b) in true for a, b in zip(cands.s1_id, cands.cand_id))
    log(f"synthetic candidates: {len(cands):,}, blocking recall {hit / max(len(true), 1):.4f}")

    # overlay folder: real + synthetic
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "train").mkdir(parents=True, exist_ok=True)
    for p in (data / "cache").iterdir():
        q = out / "cache" / p.name
        if not q.exists() and not p.name.startswith(f"norm_v{NORM_VERSION}_train_") and "_train" not in p.name:
            q.symlink_to(p)
    for p in data.iterdir():
        if p.name not in ("cache", "train") and not (out / p.name).exists():
            (out / p.name).symlink_to(p)
    for p in (data / "train").iterdir():
        if p.name != "train_ground_truth.tsv" and not (out / "train" / p.name).exists():
            (out / "train" / p.name).symlink_to(p)
    for s in (1, 2, 3):
        real = pd.read_parquet(data / "cache" / f"norm_v{NORM_VERSION}_train_s{s}.parquet")
        pd.concat([real, norm[s][real.columns]], ignore_index=True).to_parquet(
            out / "cache" / f"norm_v{NORM_VERSION}_train_s{s}.parquet", index=False)
        del real
    realc = pd.read_parquet(data / "cache" / f"{args.cands}_train.parquet", columns=["s1_id", "cand_id", "block_score"])
    pd.concat([realc, cands], ignore_index=True).to_parquet(out / "cache" / f"{args.cands}syn_train.parquet", index=False)
    del realc
    g = pd.read_csv(data / "train" / "train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    pd.concat([g, gt_rows], ignore_index=True).to_csv(out / "train" / "train_ground_truth.tsv", sep="\t", index=False)
    pd.concat([s1, frames[2].drop(columns="owner"), frames[3].drop(columns="owner")]).to_csv(
        out / f"synthetic_{args.tag}.tsv", sep="\t", index=False)
    log(f"done: ER_DATA_DIR={out}, candidates {args.cands}syn, country {args.tag}")


if __name__ == "__main__":
    main()
