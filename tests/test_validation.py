import sys
from unittest.mock import Mock, patch

import pytest


# These grading tests do not construct runtimes or invoke log parsers.
with patch.dict(
    sys.modules,
    {
        "launch.core.runtime": Mock(),
        "launch.scripts.parser": Mock(),
        "fire": Mock(),
    },
):
    from evaluation.validation import compare


@pytest.mark.parametrize("before", ["pass", "fail", "skip", None])
def test_fail_to_pass_requires_an_observed_failure(before):
    pre_status = {} if before is None else {"test_patch": before}
    result = compare(
        {
            "instance_id": "example",
            "pre_patch_status": pre_status,
            "post_patch_status": {"test_patch": "pass"},
        }
    )
    assert result["FAIL_TO_PASS"] == (["test_patch"] if before == "fail" else [])
    assert result["PASS_TO_PASS"] == (["test_patch"] if before == "pass" else [])


@pytest.mark.parametrize("after", ["fail", "skip"])
def test_failure_without_a_later_pass_is_not_fail_to_pass(after):
    result = compare(
        {
            "instance_id": "example",
            "pre_patch_status": {"test_patch": "fail"},
            "post_patch_status": {"test_patch": after},
        }
    )
    assert result["FAIL_TO_PASS"] == []
    assert result["PASS_TO_PASS"] == []
