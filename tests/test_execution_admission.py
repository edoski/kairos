import pytest

from experiments.math_exp.control_exp.execution_audit.admission import check, minimum


@pytest.mark.parametrize(
    "tip,fee,resident,expected",
    [
        (110, 200, True, ("pass", "fail", "fail")),
        (100, 220, True, ("fail", "pass", "fail")),
        (110, 220, True, ("pass", "pass", "pass")),
        (109, 220, True, ("fail", "pass", "fail")),
        (110, 219, True, ("pass", "fail", "fail")),
        (110, 220, False, ("unknown", "unknown", "unknown")),
        (110, 220, None, ("unknown", "unknown", "unknown")),
        (110, None, True, ("pass", "unknown", "unknown")),
    ],
)
def test_resident_price_gate(tip, fee, resident, expected):
    assert check(100, tip, 200, fee, resident=resident) == expected


def test_strict_increase_floor_and_no_float():
    assert minimum(0) == 1 and minimum(9) == 10
    assert check(9, 9, 101, 111, resident=True) == ("fail", "pass", "fail")
    assert minimum(20_752_041) == 22_827_245
    assert minimum(2**90 + 1) == (2**90 + 1) * 11 // 10
    with pytest.raises(ValueError):
        minimum(-1)
