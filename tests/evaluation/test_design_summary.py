from src.evaluation.design_summary import _order


def test_order_joins_equal_values_with_equals():
    assert _order({"CTM": 2.0, "PQ": 3.0, "SQ": 3.0, "LTM": 3.0 + 1e-12, "PW": 1.0}) == "PW < CTM < PQ = SQ = LTM"
    assert _order({"CTM": 2.0, "PQ": 1.0}) == "PQ < CTM"
