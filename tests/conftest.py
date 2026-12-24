"""Most leakage checks read the challenge data, which cannot be redistributed. Without it they skip, with the missing
file as the reason. With the data in place nothing is skipped here: a missing artefact is still a failure."""
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_DATA = os.path.exists(os.path.join(ROOT, "dataset", "train", "train_ground_truth.tsv"))


def _skip_without_data():
    try:
        return (yield)
    except FileNotFoundError as e:
        if HAVE_DATA:
            raise
        pytest.skip(f"challenge data not available: {str(e).splitlines()[0]}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    return (yield from _skip_without_data())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _skip_without_data())
