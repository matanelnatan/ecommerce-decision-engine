"""Auto-classify tests into portable unit tests vs. data/network-dependent suites."""

from __future__ import annotations

import pytest

_DATA_TEST_FILES = {
    "test_step0_2_data.py",
    "test_step0_3_parquet.py",
    "test_step0_4_split.py",
    "test_step1_1_features.py",
    "test_step1_2_model.py",
    "test_step2_2_sensitivity.py",
    "test_step3_1_api.py",
}

_DATA_TEST_NAMES = {
    "test_backtest_report_shows_clear_economic_lift",
    "test_hardening_audit_report_proves_real_price_and_cold_start_lift",
    "test_dashboard_figures_and_reports_build_cleanly",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        filename = item.path.name
        if item.name == "test_data_endpoints_reachable":
            item.add_marker(pytest.mark.network)
        elif filename in _DATA_TEST_FILES or item.name in _DATA_TEST_NAMES:
            item.add_marker(pytest.mark.data)
