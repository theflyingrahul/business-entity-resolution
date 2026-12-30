# How normalization, the temporary blocker and the split work

Read this before touching `er/normalize.py`, `er/split.py` or building on the candidates.
All examples below are real outputs of the code.

```mermaid
flowchart LR
    A[raw tsv files] --> B[normalize<br/>er/normalize.py]
    B --> C[(data/cache/norm_v2_*.parquet)]
    C --> D[blocking<br/>temp blocker for now]
    D --> E[(data/cache/candidates_*.parquet)]
    E --> F[matcher<br/>next step]
    S[split<br/>er/split.py] -. which S1s are train / val / holdout .-> F
```

---

## 1. Normalization (`er/normalize.py`)

Turns every record into clean text + a few extra fields. Blocking and the matcher both use this,
so nobody should clean text in their own way.

### Usage

```python
from er.normalize import load_normalized
s2 = load_normalized("train", "s2", columns=["entity_id", "country", "name_core", "addr_norm", "hnum"])
```

First call normalizes the whole file and saves it to `data/cache/norm_v2_train_s2.parquet`
(about 1 min per 5M rows, runs on all CPU cores). After that it just loads the parquet.
If you change the cleaning rules, bump `NORM_VERSION` in `normalize.py` so old caches get ignored.

### Columns it adds

| column | what it is |
|---|---|
| `name_norm` | cleaned full name (lowercase, ascii, legal words in one form) |
| `name_alt` | the name after "dba / aka / fka" if there is one, else empty |
| `name_core` | `name_norm` without legal words, filler words and honorifics, repeated words removed |
| `is_domain` | the name was a website like `zanderblue.com` |
| `is_indic` | the raw name is in an Indian script |
| `addr_norm` | cleaned address |
| `hnum` | house number (see below), empty if none |
| `addr_nums` | all numbers in the address, space separated |

### Names, step by step

1. Remove null tokens (`null`, `<NULL>`, `none`, `n/a`)
2. `N°` becomes `no`, French `l'` / `d'` / `qu'` removed (`l'Hippodrome` to `Hippodrome`), then Indian scripts
   and accents to plain ascii with `anyascii`, then lowercase
3. `m/s` removed, `a/k/a`, `f/k/a`, `d/b/a`, `D.B.A.` turned into `aka` / `fka` / `dba`
4. Website names: `zanderblue.com` becomes `zanderblue` and `is_domain` is set
5. Store numbers (`#80430`) and phone numbers (7+ digits) removed
6. Apostrophes and dots removed (`Alaine's` to `alaines`, `L.L.C.` to `llc`), `&` and `+` become `and`
7. Everything that isn't a letter or digit becomes a space
8. Legal words to one form: incorporated to inc, corporation to corp, limited to ltd, private to pvt,
   company to co. Also the transliterated ones: `praivet` to pvt, `elelpi` to llp, `pra li` to pvt ltd
9. If there's a dba / aka / fka, the part after it goes to `name_alt` and the marker word is dropped

`name_core` then drops these words and keeps each word only once:
- legal: inc corp ltd pvt co llc llp lp plc pllc pc pa sarl sas sasu sa eurl sci snc ei eirl ... esq dds md od cpa
- filler (the noise adds or drops these a lot): services center partners group enterprises company holdings sons brothers
  the and of, French: groupe fils freres societe ets etablissements de des du la le les et
- honorifics: mr mrs ms dr smt shri sri kumari

| raw | name_norm | name_core | name_alt | is_domain |
|---|---|---|---|---|
| `LLC Crystal Sttfrifng Solutions` | `llc crystal sttfrifng solutions` | `crystal sttfrifng solutions` | | False |
| `CRYSTAL STAFFING SOLUTIONS-L.L.C.` | `crystal staffing solutions llc` | `crystal staffing solutions` | | False |
| `zanderblue.com` | `zanderblue` | `zanderblue` | | True |
| `Korbrixx D.B.A. Obsidian, LLC` | `korbrixx obsidian llc` | `korbrixx obsidian` | `obsidian llc` | False |
| `AP INC SERVICE #80430` | `ap inc service` | `ap` | | False |
| `Chordia + Pagnters - 7306204978` | `chordia and pagnters` | `chordia pagnters` | | False |
| `एसएस फूड प्राइवेट लिमिटेड` | `eses phud pvt ltd` | `eses phud` | | False |
| `M/s Anushree Sangh` | `anushree sangh` | `anushree sangh` | | False |
| `AP AP Hospitality Incorporated` | `ap ap hospitality inc` | `ap hospitality` | | False |
| `Pornic Maison Groupe S.A.` | `pornic maison groupe sa` | `pornic maison` | | False |

### Addresses, step by step

1. Remove null tokens
2. State names to one form, **only if the country has a mapping** (France and any other country skip this):
   the address is split on commas and each part that is exactly a state name/code is replaced.
   - US: full names to codes (`Missouri` to `mo`)
   - India: codes and native script to the name S1 uses (`UP` and `उत्तर प्रदेश` to `uttar pradesh`,
     `OD` / `Odisha` to `orissa`). This list was taken from the train data (which S1 state each variant appears
     next to in true pairs). It's per country because `TN` is Tamil Nadu in India but Tennessee in the US
   - France: S1 writes the region, S2/S3 often the department, so departments go to their region
     (`Gironde` to nouvelle-aquitaine, `Nord` / `Pas-de-Calais` to hauts-de-france, `Loire-Atlantique` to pays de la loire).
     Those 4 are the only ones in the test data
3. To ascii + lowercase, `#` and `.` become spaces
4. House number markers removed: `No`, `H No`, `HNO`, `Door No`, `Flat No`, `Plot No`, `C/O` ...
5. Word by word:
   - street types to short form: street/str/saint to st, road to rd, avenue/av to ave, drive to dr, lane to ln,
     boulevard/bd to blvd, court to ct, circle to cir, terrace to ter, trail to trl, sector to sec, nagar to ngr ...
     (`saint` to `st` because the noise writes "FREMONT SAINT" for "Fremont St")
   - French: `r` to rue, `imp` to impasse, `ch` to chemin, `all` to allee, `rte` to route, `fbg` to faubourg
   - directions: north to n, south to s ...
   - city aliases: bombay to mumbai, bengaluru to bangalore, calcutta to kolkata, gurugram to gurgaon ...
   - ordinals: `fourth` to `4th`, `45nd` / `45th` to `45th`
   - numbers lose leading zeros: `0684` to `684`

**House number** (`hnum`) = the first token that is digits, optionally with one letter or bis/ter after
(`1056c`, `187c`, `32bis`), with zeros in front and the ending removed. Ordinals like `4th` are skipped,
so "Fourth Street" has no house number. For ranges (`1056-1060`) it's the first one.

| raw | country | addr_norm | hnum | addr_nums |
|---|---|---|---|---|
| `KANSAS CITY, MO, 630 45ND TERRACE, null` | US | `kansas city mo 630 45th ter` | 630 | 630 45 |
| `Missouri, 630 45th Terrace, Kansas City` | US | `mo 630 45th ter kansas city` | 630 | 630 45 |
| `AF-0684, GHAZIABAD, उत्तर प्रदेश` | India | `af 684 ghaziabad uttar pradesh` | 684 | 684 |
| `Af-684, Ghaziabad, UP` | India | `af 684 ghaziabad uttar pradesh` | 684 | 684 |
| `H.NO 1038 SECTOR 9, FARIABAD, Haryana` | India | `1038 sec 9 fariabad haryana` | 1038 | 1038 9 |
| `3315 FREMONT SAINT, PEORIA, IL` | US | `3315 fremont st peoria il` | 3315 | 3315 |
| `005208 Beacon Falls Drive, Fl 1, Columbia, Missouri` | US | `5208 beacon falls dr fl 1 columbia mo` | 5208 | 5208 1 |
| `1056-1060 BELDEN AVE, PO BOX 8807, AKRON, OH` | US | `1056 1060 belden ave po box 8807 akron oh` | 1056 | 1056 1060 8807 |
| `36 Bis R. De Saint-amand, Roubaix` | France | `36 bis rue de st amand roubaix` | 36 | 36 |
| `Fourth Saint, Watseka, Illinois` | US | `4th st watseka il` | (none) | 4 |

### What it does NOT do (yet)

- Word order in addresses isn't fixed (`kansas city mo 630 ...` vs `mo 630 ... kansas city`). Use
  order-independent similarity (token set) when comparing
- Typos are left alone (`fariabad`, `sttfrifng`), that's the matcher's job
- Transliterated Indian names are only roughly right (`eses phud` for "Ss Food"). A proper Indian-to-English
  word table learned from the train pairs could fix a lot of this later
- France has no labels, so the French rules were only checked by looking at test records
- The house number for some Indian addresses is the wrong number (addresses with several numbers)

---

## 2. Temporary blocker (`scratch/temp_blocking.py`, only on Vaibhav's laptop)

Only exists so the matcher can be built before the real blocking is done. It gets replaced, so don't
build on its details, only on its output format.

### How it works

For every record it makes a few keys. A candidate pair is any (S1, S2/S3) that share at least one key,
**always inside the same country**.

| key | what | weight |
|---|---|---|
| `c` | core name, words sorted (so word order doesn't matter) | 3 |
| `a` | house number + first real word after it (not st/rd/n/...) | 3 |
| `j` | core name with no spaces, only if 6+ letters (catches websites as names) | 2 |
| `p` | first two words of the core name | 1 |

`c`, `j` and `p` are also made from `name_alt` (the dba/aka name).

Example, one S1 and some of its true matches:

| record | keys |
|---|---|
| S1 `Crystal Staffing Solutions LLC`, `8706 Kentucky Derby Drive, Waxhaw, NC` | c: `crystal solutions staffing`, p: `crystal staffing`, j: `crystalstaffingsolutions`, a: `8706 kentucky` |
| S2 `LLC Crystal Sttfrifng Solutions`, `8706 KENTUCKY DERBY DRIVE, ...` | c: `crystal solutions sttfrifng`, p: `crystal sttfrifng`, j: ..., a: `8706 kentucky` (the typo kills the name keys, the address key still hits) |
| S3 `Crystal`, `8706 Kentucky Derby Drive, ...` | c: `crystal`, j: `crystal`, a: `8706 kentucky` |

| record | keys |
|---|---|
| S1 `Zander Blue Co`, `9236 Meadowmont View Drive, Charlotte, NC` | c: `blue zander`, p: `zander blue`, j: `zanderblue`, a: `9236 meadowmont` |
| S3 `zanderblue.com`, `Charlotte, 9236 Meadowmont View Dr, ...` | c: `zanderblue`, j: `zanderblue`, a: `9236 meadowmont` |

Then:
1. Keys shared by more than 30 S1 records are dropped (generic names like "family", "primary care"), and keys
   shared by more than 300 S2/S3 records too
2. For each pair, add up the weights of the keys they share, that's `block_score`
3. Keep the top 50 candidates per S1 by `block_score`

### Output

`data/cache/candidates_temp_{train,test}.parquet` with columns `s1_id, cand_id, block_score`.
The real blocking should write the same columns (extra score columns are welcome) so the matcher
doesn't care which blocker made them.

### Results

| | train | test |
|---|---|---|
| candidate pairs | 35.6M | 30.3M |
| candidates per S1 | 16.1 | 17.5 (France 22.3) |
| S1s with at least one candidate | US 98.4%, India 90.3% | US 98.8%, India 90.7%, France 95.2% |
| blocking recall | 81.3% (US 89.4%, India 69.2%) | no labels |

India is the weak part: Indian-script names break the name keys, and addresses with several numbers
break the address key. That's where the real blocking has the most to gain.

---

## 3. Train / validation / holdout split (`er/split.py`)

### How it works

Each train S1 id goes into one of 100 buckets using a hash of the id (`crc32("amlc2026:" + s1_id) % 100`).
Buckets 0-79 are train, 80-89 val, 90-99 holdout. It's not random, so it's the same on every machine and
doesn't depend on file order. A test pins the result for 10 ids so it can't change by accident.

| split | S1 | India | no match | true pairs | use it for |
|---|---|---|---|---|---|
| train | 1,766,246 (80%) | 40.0% | 5.59% | 6,113,248 | fitting models |
| val | 220,428 (10%) | 40.2% | 5.54% | 763,267 | comparing ideas, tuning thresholds |
| holdout | 220,147 (10%) | 40.0% | 5.62% | 761,850 | only a final check before a leaderboard submission |

### Usage

```bash
python scripts/make_split.py   # prints the table above, saves data/cache/split.parquet
```

```python
from er.split import split_of, load_split
split_of("S1-925783039")   # 'train' / 'val' / 'holdout'
```

### Rules

- An S1's true matches go with it. Every S2/S3 record belongs to at most one S1, so nothing leaks between splits
- Candidates for val / holdout S1s still come from the **full** S2/S3 pool (decoys included), same as on test
- Anything learned (learned blocking, matcher, thresholds) trains only on `train` S1s
- Score on **all** S1s of the split, including the no-match ones, with `er.metrics.macro_f_beta`
- Don't tune on holdout. If we keep checking it, it stops being honest
- Write val scores in `docs/EXPERIMENTS.md` so we can compare
