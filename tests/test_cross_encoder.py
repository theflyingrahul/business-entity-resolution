import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er import cross_encoder as CE  # noqa: E402


def test_record_text_keeps_indian_script():
    df = pd.DataFrame({
        "business_name": ["राम मार्केटिंग प्राइवेट लिमिटेड", "Crystal Staffing LLC"],
        "is_indic": [True, False],
        "name_norm": ["ram marketing pvt ltd", "crystal staffing llc"],
        "addr_norm": ["kh 570 new delhi", "8706 kentucky derby dr"],
        "hnum": ["570", "8706"],
    })
    assert CE.record_text(df) == [
        "राम मार्केटिंग प्राइवेट लिमिटेड ; ram marketing pvt ltd | kh 570 new delhi",
        "crystal staffing llc | 8706 kentucky derby dr",
    ]


def test_augment_keeps_raw_script_and_structure():
    text = "राम मार्केटिंग ; ram marketing pvt ltd | kh 570 new delhi"
    rng = random.Random(0)
    for _ in range(50):
        out = CE.augment(text, rng)
        assert out.startswith("राम मार्केटिंग ; ")
        assert out.count(" | ") == 1


def test_augment_changes_are_label_preserving():
    rng = random.Random(3)
    outs = {CE.augment("crystal staffing solutions llc | 8706 kentucky derby dr", rng) for _ in range(200)}
    assert "crystalstaffingsolutionsllc | 8706 kentucky derby dr" in outs  # spaces removed
    assert "crystal staffing solutions | 8706 kentucky derby dr" in outs  # legal word dropped
    assert "crystal staffing solutions llc | 870 kentucky derby dr" in outs  # house number cut short


def test_char_model_learns_and_round_trips(tmp_path):
    pytest.importorskip("torch")
    a = ["zander blue co | 9236 meadowmont dr", "crystal staffing | 8706 kentucky dr"] * 64
    b = ["zanderblue | 9236 meadowmont dr", "alpha foods | 12 main st"] * 64
    y = np.array([1, 0] * 64)
    ce = CE.make("char", dim=32, layers=1, heads=2).fit(a, b, y, epochs=8, batch=32, lr=3e-3)
    s = ce.score(a[:2], b[:2])
    assert s[0] > s[1]
    ce.save(tmp_path)
    assert np.allclose(CE.load(tmp_path).score(a[:2], b[:2]), s, atol=1e-5)


def test_fit_resumes_from_checkpoint(tmp_path):
    pytest.importorskip("torch")
    a = ["zander blue co | 9236 meadowmont dr", "crystal staffing | 8706 kentucky dr"] * 16
    b = ["zanderblue | 9236 meadowmont dr", "alpha foods | 12 main st"] * 16
    y = np.array([1, 0] * 16)
    ckpt = tmp_path / "ckpt.pt"
    done = CE.make("char", dim=32, layers=1, heads=2).fit(a, b, y, epochs=2, batch=8, ckpt=ckpt, ckpt_every=3)
    # a fresh model with the finished checkpoint skips all training and ends up with the same weights
    again = CE.make("char", dim=32, layers=1, heads=2).fit(a, b, y, epochs=2, batch=8, ckpt=ckpt, ckpt_every=3)
    assert np.allclose(done.score(a[:2], b[:2]), again.score(a[:2], b[:2]), atol=1e-5)


def test_word_embeddings_stored_as_underscore_weight_get_loaded(tmp_path):
    # microsoft/mdeberta-v3-base stores '...word_embeddings._weight', which transformers skips (NaN loss on GPU)
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from safetensors.torch import load_file, save_file
    cfg = tf.DebertaV2Config(vocab_size=300, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=64, num_labels=1)
    tf.DebertaV2ForSequenceClassification(cfg).save_pretrained(tmp_path)
    sd = load_file(tmp_path / "model.safetensors")
    ref = sd.pop("deberta.embeddings.word_embeddings.weight")
    sd["deberta.embeddings.word_embeddings._weight"] = ref
    save_file(sd, tmp_path / "model.safetensors")
    model = tf.AutoModelForSequenceClassification.from_pretrained(tmp_path, num_labels=1)
    assert CE._fix_word_embeddings(model, str(tmp_path))
    assert torch.equal(model.deberta.embeddings.word_embeddings.weight, ref)
