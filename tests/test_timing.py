from opendub.timing import MAX_STRETCH, plan
from opendub.transcribe import Segment


def segs():
    return [Segment(0.0, 2.0, "a"), Segment(3.0, 5.0, "b"), Segment(6.0, 8.0, "c")]


def test_fits_unstretched():
    p = plan(segs(), [2.5, 2.0, 1.0], total=10.0)
    assert all(x.stretch == 1.0 and not x.overflow for x in p)


def test_overrun_gets_stretched_within_cap():
    # clip 0 is 3.6s, gap to next segment is 3.0s -> needs 1.2x
    p = plan(segs(), [3.6, 1.0, 1.0], total=10.0)
    assert abs(p[0].stretch - 1.2) < 1e-9
    assert not p[0].overflow


def test_stretch_never_exceeds_cap():
    # clip 0 is 6s into a 3s gap -> 2x needed, capped and flagged
    p = plan(segs(), [6.0, 1.0, 1.0], total=10.0)
    assert p[0].stretch == MAX_STRETCH
    assert p[0].overflow


def test_placement_starts_never_drift():
    # regardless of stretching, every clip starts exactly at its segment start
    p = plan(segs(), [9.0, 9.0, 9.0], total=10.0)
    assert [x.start for x in p] == [0.0, 3.0, 6.0]


def test_last_segment_bounded_by_total():
    # last clip: 5s available (6.0 -> 11.0), clip is 5.5s -> 1.1x
    p = plan(segs(), [1.0, 1.0, 5.5], total=11.0)
    assert abs(p[2].stretch - 1.1) < 1e-9
