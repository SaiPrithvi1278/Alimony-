from maintenance_ml.extraction import detect_monthly_and_lump_sum_amounts


def test_detect_monthly_amount():
    text = (
        "The respondent is directed to pay maintenance of Rs. 25000 per month "
        "to the wife and child."
    )
    monthly, lump_sum, excerpt = detect_monthly_and_lump_sum_amounts(text)
    assert monthly == 25000.0
    assert lump_sum is None
    assert "per month" in excerpt.lower()

