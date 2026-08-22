"""Tests for the synthetic data generator."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.graphvishingnet.data.generate_data import generate_data


@pytest.fixture
def sample_output():
    """Generate a small dataset in a temp directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        datasets = generate_data(output_dir=tmpdir, seed=42)
        yield tmpdir, datasets


class TestGenerateData:
    """Tests for generate_data()."""

    def test_returns_all_entity_types(self, sample_output):
        """Should return DataFrames for all entity types."""
        _, datasets = sample_output
        expected_keys = {
            "subscribers", "phones", "devices", "ips", "urls", "calls",
            "phone_device_links", "phone_ip_links", "phone_url_links",
        }
        assert set(datasets.keys()) == expected_keys

    def test_subscribers_have_required_columns(self, sample_output):
        """Subscriber records should have ID, name, age, account info."""
        _, datasets = sample_output
        df = datasets["subscribers"]
        required = {"subscriber_id", "name", "age", "account_age_months", "is_phishing"}
        assert required.issubset(df.columns)

    def test_phones_have_required_columns(self, sample_output):
        """Phone records should have ID, MSISDN, subscriber reference."""
        _, datasets = sample_output
        df = datasets["phones"]
        required = {"phone_id", "msisdn", "subscriber_id", "is_phishing"}
        assert required.issubset(df.columns)

    def test_calls_have_required_columns(self, sample_output):
        """Call records should reference source/target phones and have timing."""
        _, datasets = sample_output
        df = datasets["calls"]
        required = {
            "call_id", "source_phone", "target_phone",
            "day", "hour", "duration_sec", "is_phishing",
        }
        assert required.issubset(df.columns)

    def test_phishing_campaigns_exist(self, sample_output):
        """Should generate phishing calls marked as such."""
        _, datasets = sample_output
        calls = datasets["calls"]
        assert calls["is_phishing"].any(), "No phishing calls generated"
        assert calls["is_phishing"].sum() > 100, "Too few phishing calls"

    def test_reproducibility(self):
        """Same seed should produce identical output."""
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            ds1 = generate_data(output_dir=d1, seed=123)
            ds2 = generate_data(output_dir=d2, seed=123)

            for key in ds1:
                pd.testing.assert_frame_equal(ds1[key], ds2[key])

    def test_csv_files_written(self, sample_output):
        """Should write CSV files to the output directory."""
        tmpdir, _ = sample_output
        csv_files = list(Path(tmpdir).glob("*.csv"))
        assert len(csv_files) >= 6, f"Expected at least 6 CSV files, got {len(csv_files)}"

    def test_parquet_files_written(self, sample_output):
        """Should write Parquet files to the output directory."""
        tmpdir, _ = sample_output
        pq_files = list(Path(tmpdir).glob("*.parquet"))
        assert len(pq_files) >= 6, f"Expected at least 6 Parquet files, got {len(pq_files)}"

    def test_phone_device_links_non_empty(self, sample_output):
        """Should generate device assignments for phones."""
        _, datasets = sample_output
        assert len(datasets["phone_device_links"]) > 0

    def test_duration_positive(self, sample_output):
        """All call durations should be positive."""
        _, datasets = sample_output
        assert (datasets["calls"]["duration_sec"] > 0).all()

    def test_phishing_ratio_sensible(self, sample_output):
        """Phishing calls should be a small minority (between 1% and 20%)."""
        _, datasets = sample_output
        calls = datasets["calls"]
        ratio = calls["is_phishing"].mean()
        assert 0.01 < ratio < 0.20, f"Phishing ratio {ratio:.2%} outside expected range"
