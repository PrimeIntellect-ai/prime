import unittest

from check_dockerfiles_no_pipe_sh import check

MATRIX = {"PYTHON_VERSION": {"3.11", "3.12"}}
BASES = (
    "ARG PYTHON_VERSION=3.11\n"
    "FROM python:3.11-slim@sha256:aa AS base-3.11\n"
    "FROM python:3.12-slim@sha256:bb AS base-3.12\n"
)


def problems(text, matrix=MATRIX):
    return [problem for _, problem in check(text, matrix)]


class CheckDockerfileTest(unittest.TestCase):
    def test_pinned_dockerfile_passes(self):
        text = BASES + (
            "FROM base-${PYTHON_VERSION} AS runtime\n"
            "RUN pip install --require-hashes --no-deps --only-binary :all: -r a.txt \\\n"
            "    && pip install --require-hashes --no-build-isolation \\\n"
            "        --no-binary pkg -r b.txt \\\n"
            "    && pip install --no-deps --only-binary :all: x.whl -r sdks.txt\n"
            "RUN pip install --no-deps --only-binary=:all: x.whl\n"
        )
        self.assertEqual(problems(text), [])

    def test_undigested_from_fails(self):
        self.assertTrue(problems("FROM python:3.11-slim\n"))

    def test_build_arg_from_checks_every_release_value(self):
        text = BASES + "FROM base-${PYTHON_VERSION}\n"
        self.assertTrue(problems(text, {"PYTHON_VERSION": {"3.13"}}))

    def test_bare_build_arg_from_fails(self):
        self.assertTrue(problems(BASES + "ARG BASE=python:3\nFROM ${BASE}\n"))
        self.assertTrue(problems(BASES + "FROM ${UNDECLARED}\n"))

    def test_unhashed_pip_install_fails(self):
        for command in (
            "pip install requests",
            "pip install --no-deps requests",
            "pip install --only-binary :all: requests",
            "pip install --require-hashes --no-binary pkg -r a.txt",
            "pip install --require-hashes --no-deps -r a.txt",
            "pip install --require-hashes --only-binary :all: --no-binary pkg -r a.txt",
            "/usr/local/bin/pip install x",
            "pip3.12 install x",
            "pip install --require-hashes --only-binary=:all: --no-binary=pkg -r a.txt",
            "pip install --no-deps --only-binary=:all: --no-binary=pkg x",
            "true && python -m pip install x",
        ):
            with self.subTest(command=command):
                self.assertTrue(problems(f"FROM scratch\nRUN {command}\n"))

    def test_flags_in_other_commands_or_comments_do_not_count(self):
        text = (
            "FROM scratch\n"
            "# pip install --require-hashes\n"
            "RUN echo --require-hashes && pip install x\n"
        )
        self.assertTrue(problems(text))

    def test_trailing_shell_comment_flags_do_not_count(self):
        text = "FROM scratch\nRUN pip install --no-deps x  # --only-binary :all:\n"
        self.assertTrue(problems(text))

    def test_pipe_to_shell_fails(self):
        self.assertTrue(problems("FROM scratch\nRUN curl -sSf https://x | sh\n"))


if __name__ == "__main__":
    unittest.main()
