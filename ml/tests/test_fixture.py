"""The committed parity fixture must match what the current code produces."""

import filecmp

from make_fixture import FIXTURE_DIR, write_fixture


def test_committed_fixture_is_up_to_date(tmp_path):
    write_fixture(tmp_path)
    for name in ("feature_fixture_bars.csv", "feature_fixture_expected.csv"):
        assert filecmp.cmp(tmp_path / name, FIXTURE_DIR / name, shallow=False), \
            f"{name} is stale: run `python make_fixture.py`"
