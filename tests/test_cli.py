import pytest

from opendub.cli import build_parser, main


def test_parser_defaults():
    args = build_parser().parse_args(["in.mp4", "--to", "es"])
    assert args.tgt == "es" and args.src is None and args.model == "small"


def test_missing_input_returns_1(tmp_path):
    assert main([str(tmp_path / "nope.mp4"), "--to", "es"]) == 1


def test_to_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["in.mp4"])
