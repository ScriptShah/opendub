import pytest

from opendub.translate import FLORES, flores_code


def test_iso_maps_to_flores():
    assert flores_code("es") == "spa_Latn"
    assert flores_code("ZH") == "zho_Hans"


def test_raw_flores_passes_through():
    assert flores_code("spa_Latn") == "spa_Latn"


def test_unknown_lang_raises():
    with pytest.raises(ValueError, match="Unknown language"):
        flores_code("xx")


def test_all_codes_look_like_flores():
    assert all(len(c) == 8 and c[3] == "_" for c in FLORES.values())
