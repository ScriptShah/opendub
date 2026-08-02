import pytest

from opendub.separate import separate


def test_error_message_when_demucs_absent(tmp_path):
    try:
        import demucs  # noqa: F401

        pytest.skip("demucs installed")
    except ImportError:
        pass
    with pytest.raises(RuntimeError, match="pip install opendub"):
        separate(tmp_path / "x.wav", tmp_path)
