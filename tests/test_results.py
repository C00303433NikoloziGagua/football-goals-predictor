"""
Nikolozi Gagua - C00303433

Tests for reading the Football-Data.co.uk files.
"""
import pandas as pd
import pytest
import requests

from football_xg import results


def test_implied_probabilities_take_out_the_margin():
    odds = pd.DataFrame({"odds_home": [2.0], "odds_draw": [3.5], "odds_away": [3.8]})
    assert (1 / odds).sum(axis=1).iloc[0] > 1
    probabilities = results.implied_probabilities(odds)
    assert probabilities.sum(axis=1).iloc[0] == pytest.approx(1)
    assert probabilities["odds_home"].iloc[0] > probabilities["odds_away"].iloc[0]


def test_csv_reader_drops_the_byte_order_mark_and_empty_rows():
    content = b"\xef\xbb\xbfDiv,Date,HomeTeam,AwayTeam\nE0,21/08/2026,Leeds,Hull\n,,,\n"
    table = results.read_football_data_csv(content)
    assert list(table.columns) == ["Div", "Date", "HomeTeam", "AwayTeam"]
    assert len(table) == 1


def test_dates_with_long_and_short_years():
    assert results.parse_dates(pd.Series(["08/08/2015"])).iloc[0] == pd.Timestamp("2015-08-08")
    assert results.parse_dates(pd.Series(["21/08/15"])).iloc[0] == pd.Timestamp("2015-08-21")


@pytest.mark.parametrize("prefix", ["BbAv", "Avg"])
def test_average_odds_under_both_column_names(prefix):
    raw = pd.DataFrame({
        f"{prefix}H": [2.0], f"{prefix}D": [3.5], f"{prefix}A": [3.8], f"{prefix}>2.5": [1.9], f"{prefix}<2.5": [1.95],
    })
    odds = results.average_odds(raw).iloc[0].to_dict()
    assert odds == {"odds_home": 2.0, "odds_draw": 3.5, "odds_away": 3.8, "odds_over": 1.9, "odds_under": 1.95}


def no_connection(*args, **kwargs):
    raise requests.ConnectionError("offline")


def test_download_uses_the_cache_when_offline(tmp_path, monkeypatch):
    cache = tmp_path / "E0.csv"
    cache.write_bytes(b"saved earlier")
    monkeypatch.setattr(requests, "get", no_connection)
    assert results.download("https://example.com/E0.csv", cache, refresh=True) == b"saved earlier"


def test_download_fails_when_offline_with_no_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", no_connection)
    with pytest.raises(requests.ConnectionError):
        results.download("https://example.com/E0.csv", tmp_path / "E0.csv")
