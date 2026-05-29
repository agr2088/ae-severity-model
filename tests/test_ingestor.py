from pipeline.ingestor import FAERSIngestor


def test_parse_case_extracts_features():
    report = {
        "primaryid": "1",
        "receivedate": "20240101",
        "primarysourcecountry": "US",
        "seriousnesshospitalization": "1",
        "patient": {
            "patientonsetage": "24",
            "patientonsetageunit": "802",
            "patientsex": "2",
            "drug": [{"medicinalproduct": "TestDrug"}],
            "reaction": [{"reactionmeddrapt": "Nausea"}],
        },
    }
    row = FAERSIngestor()._parse_case(report, "TestDrug")
    assert row["outcome_code"] == "HO"
    assert row["age_years"] == 2.0
    assert row["sex"] == 2
    assert row["drug_count"] == 1


def test_fetch_cases_empty_response():
    from unittest.mock import MagicMock, patch

    from config import settings

    mock_response = MagicMock()
    mock_response.json.return_value = {"results": []}
    mock_response.raise_for_status = lambda: None
    with patch("pipeline.ingestor.requests.Session.get", return_value=mock_response):
        df = FAERSIngestor().fetch_cases("nonexistent_drug_xyz")
    assert df.empty
    assert list(df.columns) == settings.RAW_COLUMNS


def test_parse_case_missing_patient_fields():
    row = FAERSIngestor()._parse_case({}, "TestDrug")
    assert row["drug_count"] == 0
    assert row["reaction_count"] == 0
    assert row["outcome_code"] == "OT"


def test_age_unit_conversion_months():
    report = {"patient": {"patientonsetage": "24", "patientonsetageunit": "802"}}
    row = FAERSIngestor()._parse_case(report, "X")
    assert abs(row["age_years"] - 2.0) < 0.01
