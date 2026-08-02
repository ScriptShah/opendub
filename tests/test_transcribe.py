from itertools import pairwise

from opendub.transcribe import Segment, normalize


def test_normalize_sorts_and_clamps_overlap():
    segs = [
        Segment(2.0, 4.0, "b"),
        Segment(0.0, 2.5, "a"),  # overlaps b after sorting
    ]
    out = normalize(segs)
    assert [s.text for s in out] == ["a", "b"]
    assert out[0].end == out[1].start == 2.0


def test_normalize_drops_empty_after_clamp():
    segs = [Segment(0.0, 5.0, "a"), Segment(6.0, 6.0, "zero-width")]
    out = normalize(segs)
    assert [s.text for s in out] == ["a"]
    for prev, cur in pairwise(out):
        assert cur.start >= prev.end
