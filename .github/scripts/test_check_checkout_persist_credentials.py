import unittest

import yaml
from check_checkout_persist_credentials import check_workflow


def failures(text: str) -> list[str]:
    return check_workflow("wf.yml", yaml.safe_load(text))


class CheckWorkflowTest(unittest.TestCase):
    def test_disabled_credentials_pass(self):
        self.assertEqual(
            failures(
                """
jobs:
  a:
    steps:
    - uses: actions/checkout@abc # v4
      with:
        fetch-depth: 0
        persist-credentials: false
"""
            ),
            [],
        )

    def test_missing_with_fails(self):
        self.assertEqual(
            len(failures("jobs: {a: {steps: [{uses: actions/checkout@abc}]}}")), 1
        )

    def test_quoted_string_and_case_variant_fail(self):
        self.assertEqual(
            len(
                failures(
                    """
jobs:
  a:
    steps:
    - uses: "Actions/checkout@abc"
      with:
        persist-credentials: "false"
"""
                )
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
