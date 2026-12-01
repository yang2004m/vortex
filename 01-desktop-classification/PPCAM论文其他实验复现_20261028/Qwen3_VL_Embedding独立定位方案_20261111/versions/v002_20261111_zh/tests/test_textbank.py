"""L0：描述库规范 v2（方案 V1 §5；按 revise/003 修订）。"""

import json
from pathlib import Path

import pytest

from src.textbank import TextBankError, load_text_bank

BANK_PATH = Path(__file__).resolve().parents[1] / "bank" / "text_bank.json"


def _write(tmp_path, data) -> Path:
    p = tmp_path / "bank.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


def _data() -> dict:
    return json.loads(BANK_PATH.read_text(encoding="utf-8"))


def test_default_bank_loads_with_expected_shape():
    bank = load_text_bank(BANK_PATH)
    assert len(bank.groups) == 12
    for g in bank.groups:
        assert len(g.main) == 4
        assert len(g.heldout_paraphrase) == 2
        assert len(g.attribute_variation) == 2
        assert g.definition_zh


def test_no_duplicate_text_across_bank():
    bank = load_text_bank(BANK_PATH)
    texts = [t.strip().lower() for t in bank.all_texts()]
    assert len(texts) == 12 * 8
    assert len(texts) == len(set(texts))


def test_roles_unconfirmed_blocks_ad():
    bank = load_text_bank(BANK_PATH)
    assert set(bank.roles().values()) == {None}
    with pytest.raises(TextBankError):
        bank.assert_roles_confirmed()


def test_z3_uses_paraphrase_not_attribute_variation():
    bank = load_text_bank(BANK_PATH)
    z3 = bank.texts_for_z3()
    paraphrase = bank.texts_by_purpose("paraphrase")
    attribute = bank.texts_by_purpose("attribute")
    assert z3 == paraphrase
    assert all(v not in attribute.values() for v in z3.values())


def test_allowed_set_includes_self_and_compatible():
    bank = load_text_bank(BANK_PATH)
    allowed = bank.allowed_set("fold")
    assert "fold" in allowed
    assert set(bank.compatible_map()["fold"]).issubset(set(allowed))


def test_compatible_groups_must_exist(workdir):
    data = _data()
    data["groups"][0]["compatible_groups"] = ["does_not_exist"]
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_compatible_groups_must_not_include_self(workdir):
    data = _data()
    data["groups"][0]["compatible_groups"] = ["spiral"]
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_absolute_brightness_rejected(workdir):
    data = _data()
    data["groups"][0]["main"][0] = "A brighter band coils once around a local center."
    with pytest.raises(TextBankError) as exc:
        load_text_bank(_write(workdir, data))
    assert "absolute_brightness" in str(exc.value)


def test_relative_darkness_rejected_outside_dark_groups(workdir):
    data = _data()
    # curl 不是 dark_ 类别，不允许出现 dark
    data["groups"][1]["main"][0] = "A darker curved band bends once."
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_relative_darkness_allowed_inside_dark_groups():
    bank = load_text_bank(BANK_PATH)
    dark = next(g for g in bank.groups if g.semantic_group_id == "dark_aurora_curl")
    assert any("darker" in t for t in dark.main)


def test_digits_rejected(workdir):
    data = _data()
    data["groups"][2]["main"][0] = "A band makes 2 opposing bends."
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_motion_words_rejected(workdir):
    data = _data()
    data["groups"][3]["main"][0] = "A band rotating gently across its extent."
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_missing_paraphrase_rejected(workdir):
    data = _data()
    data["groups"][4]["heldout_paraphrase"] = data["groups"][4]["heldout_paraphrase"][:1]
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_missing_attribute_variation_rejected(workdir):
    data = _data()
    data["groups"][5]["attribute_variation"] = []
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


def test_duplicate_across_groups_rejected(workdir):
    data = _data()
    data["groups"][1]["main"][0] = data["groups"][0]["main"][0]
    with pytest.raises(TextBankError):
        load_text_bank(_write(workdir, data))


# ---------- 中文对照 ----------
ZH_PATH = Path(__file__).resolve().parents[1] / "bank" / "text_bank_zh.json"


def test_zh_translations_align_with_english_bank():
    from src.textbank import load_zh_translations, validate_zh_alignment

    bank = load_text_bank(BANK_PATH)
    zh = load_zh_translations(ZH_PATH)
    validate_zh_alignment(bank, zh)
    assert set(zh.groups) == set(bank.group_ids())
    for gid, g in zh.groups.items():
        assert len(g["main"]) == 4
        assert len(g["heldout_paraphrase"]) == 2
        assert len(g["attribute_variation"]) == 2


def test_zh_missing_group_is_rejected():
    from src.textbank import TextBankError, load_zh_translations, validate_zh_alignment

    bank = load_text_bank(BANK_PATH)
    data = json.loads(ZH_PATH.read_text(encoding="utf-8"))
    data["groups"] = data["groups"][:-1]
    p = Path(__file__).resolve().parent / "_zh_tmp.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    try:
        zh = load_zh_translations(p)
        with pytest.raises(TextBankError):
            validate_zh_alignment(bank, zh)
    finally:
        p.unlink(missing_ok=True)


def test_zh_count_mismatch_is_rejected():
    from src.textbank import TextBankError, load_zh_translations, validate_zh_alignment

    bank = load_text_bank(BANK_PATH)
    data = json.loads(ZH_PATH.read_text(encoding="utf-8"))
    data["groups"][0]["main"] = data["groups"][0]["main"][:3]
    p = Path(__file__).resolve().parent / "_zh_tmp2.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    try:
        zh = load_zh_translations(p)
        with pytest.raises(TextBankError):
            validate_zh_alignment(bank, zh)
    finally:
        p.unlink(missing_ok=True)
