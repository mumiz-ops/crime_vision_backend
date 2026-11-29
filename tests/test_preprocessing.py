"""Unit tests: dataset preprocessing (app/services/dataset.py)"""
import pytest
from app.services.dataset import preprocess_csv, _find_column


def csv(text: str) -> bytes:
    return text.strip().encode()


def test_find_column_is_case_insensitive():
    assert _find_column(["Date", "Type"], ["date"]) == "Date"


def test_find_column_returns_none_when_missing():
    assert _find_column(["a", "b"], ["date"]) is None


def test_valid_csv_is_cleaned_and_city_added():
    df, meta = preprocess_csv(csv("date,crime_type,count\n2026-01-01,theft,5\n2026-01-02,robbery,3"), "Lahore")
    assert list(df["crime_type"]) == ["Theft", "Robbery"]
    assert (df["city"] == "Lahore").all()
    assert meta["cleaned_rows"] == 2 and meta["dropped_rows"] == 0
    assert meta["date_range"] == {"start": "2026-01-01", "end": "2026-01-02"}


def test_alternative_column_names_are_mapped():
    df, _ = preprocess_csv(csv("Timestamp,Category,Incidents\n2026-02-01,fraud,2"), "Karachi")
    assert {"date", "crime_type", "count"} <= set(df.columns)


def test_missing_count_column_defaults_to_one():
    df, _ = preprocess_csv(csv("date,crime_type\n2026-01-01,theft\n2026-01-02,theft"), "Lahore")
    assert (df["count"] == 1).all()


def test_rows_with_invalid_dates_are_dropped():
    df, meta = preprocess_csv(csv("date,crime_type,count\nnot-a-date,theft,1\n2026-01-01,theft,1"), "Lahore")
    assert meta["cleaned_rows"] == 1 and meta["dropped_rows"] == 1


def test_zero_and_negative_counts_are_dropped():
    df, _ = preprocess_csv(csv("date,crime_type,count\n2026-01-01,theft,0\n2026-01-02,theft,-4\n2026-01-03,theft,2"), "Lahore")
    assert list(df["count"]) == [2]


def test_duplicate_rows_are_removed():
    df, _ = preprocess_csv(csv("date,crime_type,count\n2026-01-01,theft,2\n2026-01-01,theft,2"), "Lahore")
    assert len(df) == 1


def test_crime_type_is_stripped_and_title_cased():
    df, _ = preprocess_csv(csv("date,crime_type,count\n2026-01-01,  vehicle THEFT ,1"), "Lahore")
    assert df["crime_type"].iloc[0] == "Vehicle Theft"


def test_empty_csv_raises():
    with pytest.raises(ValueError):
        preprocess_csv(b"date,crime_type,count\n", "Lahore")


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="Required column"):
        preprocess_csv(csv("foo,bar\n1,2"), "Lahore")
