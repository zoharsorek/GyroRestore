"""Transfer selection cannot include excluded components/gyro starts or relax on failure."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s42_record_transfer import select_records  # noqa: E402


def test_transfer_selection_enforces_all_exclusions_and_is_repeatable():
    class Dataset:
        stream = (list(range(20)), None)

        def __len__(self):
            return 20

        def record(self, i):
            return {"case": i + 1, "perturbation": {"ois": 2 if i == 3 else 1}}

    ds = Dataset()
    ds.stream[0][2] = ds.stream[0][0]
    scenes = {str(i + 1): i for i in range(20)}
    scenes["2"] = scenes["1"]
    selected = select_records(ds, scenes, [1])
    assert selected == select_records(ds, scenes, [1])
    assert len(selected) == len(set(selected)) == 8
    assert not set(selected) & {0, 1, 2, 3}
    with pytest.raises(ValueError, match="no relaxed fallback"):
        select_records(ds, scenes, list(range(1, 20)))
