import unittest

import yaml
from check_setup_uv_pins import check_workflow

SHA = "0bfe1e1319fcf977189b2cae1e39de6525f9412714a580b5c6d209d03e7dceab"


def failures(text: str) -> list[str]:
    return check_workflow("wf.yml", yaml.safe_load(text))[0]


class CheckWorkflowTest(unittest.TestCase):
    def test_pinned_step_passes(self):
        self.assertEqual(
            failures(
                f"""
jobs:
  a:
    steps:
    - uses: astral-sh/setup-uv@abc # v4
      with:
        version: "0.13.15"
        checksum: "{SHA}"
"""
            ),
            [],
        )

    def test_with_before_uses_passes(self):
        self.assertEqual(
            failures(
                f"""
jobs:
  a:
    steps:
    - with: {{version: 0.13.15, checksum: {SHA}}}
      name: Install uv
      uses: astral-sh/setup-uv@abc
"""
            ),
            [],
        )

    def test_missing_with_fails(self):
        self.assertEqual(
            len(failures("jobs: {a: {steps: [{uses: astral-sh/setup-uv@abc}]}}")), 2
        )

    def test_quoted_and_case_variant_ref_fails(self):
        self.assertEqual(
            len(
                failures(
                    """
jobs:
  a:
    steps:
    - uses: "Astral-sh/setup-uv@abc"
      with:
        version: "latest"
"""
                )
            ),
            2,
        )

    def test_pins_under_env_do_not_count(self):
        self.assertEqual(
            len(
                failures(
                    f"""
jobs:
  a:
    steps:
    - uses: 'astral-sh/setup-uv@abc'
      env:
        version: "0.13.15"
        checksum: "{SHA}"
"""
                )
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
