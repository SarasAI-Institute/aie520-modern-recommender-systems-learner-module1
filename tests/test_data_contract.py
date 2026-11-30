"""Every column of every learner table is written once, in src/recsys/data_columns.yaml. The data contract
(docs/data_contract.md) is made from that file, and the shipped data must agree with it."""
import csv

import pytest

from recsys.config import load_config, variant_dir
from recsys.data import LEARNER_FILES, RATINGS_COLUMNS, data_columns, data_dictionary

CFG = load_config()
COLUMNS = data_columns()


def test_columns_file_lists_exactly_the_learner_tables():
    assert sorted(COLUMNS) == sorted(LEARNER_FILES)
    for name in LEARNER_FILES:
        assert COLUMNS[name] and len(set(COLUMNS[name])) == len(COLUMNS[name]), "%s: no column twice" % name


def test_every_column_has_a_name_a_type_and_a_meaning():
    for table, columns in data_dictionary().items():
        for column in columns:
            assert {"name", "type", "meaning"} <= set(column) <= {"name", "type", "meaning", "use"}, (table, column)
            for value in column.values():                 # each goes into one table cell as it is
                assert isinstance(value, str) and value and value == value.strip() and "\n" not in value, (table, column)


def test_ratings_types_name_the_columns_of_the_columns_file():
    assert list(RATINGS_COLUMNS) == COLUMNS["ratings"]


@pytest.mark.parametrize("variant", list(CFG["data"]["variants"]))
@pytest.mark.parametrize("name", LEARNER_FILES)
def test_shipped_columns_match_the_columns_file(variant, name):
    path = variant_dir(variant, CFG) / CFG["data"][name]
    if not path.exists():
        pytest.skip("no %s data here" % variant)
    with path.open(newline="") as handle:
        header = next(csv.reader(handle))
    assert header == COLUMNS[name], "update src/recsys/data_columns.yaml or the data so they agree"
