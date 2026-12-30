import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.normalize import house_number, name_core, normalize_address, normalize_frame, normalize_name  # noqa: E402
import pandas as pd  # noqa: E402


def core(raw):
    return name_core(normalize_name(raw)[0])


def test_legal_words_and_order():
    assert core("LLC Crystal Staffing Solutions") == core("Crystal Staffing Solutions, L.L.C.")
    assert core("Orellana Investments Investments Llc") == "orellana investments"
    assert core("M/s Anushree Sangh") == "anushree sangh"


def test_domain_and_dba():
    n, alt, dom = normalize_name("maurewilliamscolombier.com")
    assert n == "maurewilliamscolombier" and dom
    n, alt, dom = normalize_name("Korbrixx D.B.A. Obsidian, LLC")
    assert alt == "obsidian llc"


def test_indic_legal_words():
    assert normalize_name("एसएस फूड प्राइवेट लिमिटेड")[0].endswith("pvt ltd")
    # Tamil, Bengali, Malayalam spellings of Private Limited
    assert core("பிளாக் இன்ஜினியரிங் பிரைவேட் லிமிடெட்") == core("பிளாக் இன்ஜினியரிங்")
    assert core("সান এক্সপোর্টস প্রাইভেট লিমিটেড") == core("সান এক্সপোর্টস")
    assert core("സൗത്ത് ഫിനാൻസ് പ്രൈവറ്റ് ലിമിറ്റഡ്") == core("സൗത്ത് ഫിനാൻസ്")


def test_states():
    assert normalize_address("Af-684, Ghaziabad, UP", "India") == normalize_address("AF-0684, GHAZIABAD, उत्तर प्रदेश", "India")
    assert normalize_address("3315 Fremont Street, Peoria, Illinois", "US") == normalize_address("3315 FREMONT ST, PEORIA, IL", "US")
    # TN is Tamil Nadu in India but Tennessee in the US
    assert "tamil" in normalize_address("Chennai, TN", "India") and "tamil" not in normalize_address("Nashville, TN", "US")


def test_house_number():
    assert house_number(normalize_address("005208 Beacon Falls Drive", "US")) == "5208"
    assert house_number(normalize_address("1056-1060 BELDEN AVE", "US")) == "1056"
    assert house_number(normalize_address("Fourth Saint, Watseka", "US")) == ""
    assert house_number(normalize_address("<NULL>", "US")) == ""


def test_unknown_country_still_works():
    a = normalize_address("36 Bis R. De Saint-amand, Roubaix", "France")
    assert a.startswith("36 bis rue") and house_number(a) == "36"


def test_normalize_frame():
    df = pd.DataFrame({"entity_id": ["S2-1"], "business_name": ["Payne Énterprises"],
                       "business_address": ["3315 FREMONT ST, PEORIA, IL"], "country": ["US"]})
    out = normalize_frame(df, workers=1)
    assert out.loc[0, "name_core"] == "payne" and out.loc[0, "hnum"] == "3315"


def test_french():
    assert normalize_address("144 Rue de l'Hippodrome, Tourcoing", "France") == "144 rue de hippodrome tourcoing"
    assert house_number(normalize_address("32bis rue de l'Epine, Tourcoing", "France")) == "32"
    assert normalize_address("N° 12 R. Quintin, BORDEAUX, Gironde", "France") == normalize_address("12 Rue Quintin, Bordeaux, Nouvelle-Aquitaine", "France")
    assert core("Pangolin & Frères SAS") == core("PANGOLIN SARL")
    assert core("Ets Martin et Fils") == "martin"


def test_sons_brothers_dropped():
    assert core("Prem & Sons Pvt Ltd") == core("Prem & Pvt Ltd Services")
