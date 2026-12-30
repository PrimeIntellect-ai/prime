"""`prime eval run owner/name[@RELEASE] --hosted`, when the name is a stored taskset's."""

import pytest
from prime_cli.client import APIError
from prime_cli.core import APITimeoutError
from prime_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()


class Platform:
    """The platform's answers, by path. Anything else is a 404."""

    def __init__(self):
        self.answers = {
            "/environmentshub/acme/gsm8k/@latest": {"data": {"id": "env-1"}},
            "/environmentshub/acme/wordle/@latest": {"data": {"id": "env-2"}},
            "/hub/tasksets/acme/terminal": {"latest_release": 4},
            "/hub/tasksets/acme/swe": {"latest_release": 1},
            "/hub/tasksets/acme/empty": {"latest_release": None},
        }
        self.asked = []
        self.started = []

    def request(self, method, endpoint, params=None, json=None, timeout=None):
        if method == "POST":
            assert endpoint == "/hosted-evaluations"
            self.started.append(json)
            first = len(self.started)
            ids = [f"eval-{first}-{n}" for n in range(len(json["environment_ids"]) or 1)]
            return {"evaluation_id": ids[0], "evaluation_ids": ids}
        self.asked.append(endpoint)
        answer = self.answers.get(endpoint)
        if answer is None:
            answer = APIError("HTTP 404: Not Found", status_code=404)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def subjects(self):
        return [(call["environment_ids"], call.get("taskset")) for call in self.started]


@pytest.fixture
def platform(monkeypatch):
    platform = Platform()
    monkeypatch.setenv("PRIME_API_KEY", "test-key")
    monkeypatch.setattr(
        "prime_cli.commands.evals.APIClient.request",
        lambda self, *args, **kwargs: platform.request(*args, **kwargs),
    )
    monkeypatch.setattr(
        "prime_cli.commands.evals.APIClient.get",
        lambda self, endpoint, params=None: platform.request("GET", endpoint),
    )
    return platform


def run(*args):
    result = runner.invoke(
        app,
        ["eval", "run", *args, "--hosted"],
        env={"PRIME_DISABLE_VERSION_CHECK": "1", "COLUMNS": "200"},
    )
    return result.exit_code, result.output


@pytest.mark.parametrize(
    ("given", "sent"),
    [
        ("acme/terminal@3", "acme/terminal@3"),
        # The release is fixed before the evaluation starts, so what is shown is what runs.
        ("acme/terminal", "acme/terminal@4"),
        ("acme/terminal@latest", "acme/terminal@4"),
    ],
)
def test_runs_a_release(platform, given, sent):
    code, output = run(given, "-m", "some/model", "-n", "7", "-a", '{"taskset": {"tasks": ["a"]}}')

    assert code == 0, output
    assert platform.subjects() == [([], sent)]
    assert platform.started[0]["inference_model"] == "some/model"
    assert platform.started[0]["eval_config"]["num_examples"] == 7
    assert platform.started[0]["eval_config"]["env_args"] == {"taskset": {"tasks": ["a"]}}
    assert f"Taskset: {sent}" in output
    assert "prime eval logs eval-1-0 -f" in output


def test_an_environment_is_never_looked_up_as_a_taskset(platform):
    code, output = run("acme/gsm8k@3")

    assert code == 0, output
    assert platform.asked == ["/environmentshub/acme/gsm8k/@latest"]
    assert platform.subjects() == [(["env-1"], None)]
    assert "taskset" not in platform.started[0]
    assert "Environment: acme/gsm8k" in output


def test_a_taskset_without_releases(platform):
    code, output = run("acme/empty")

    assert code == 1
    assert "taskset acme/empty has no releases yet" in output
    assert "prime tasksets release acme/empty" in output
    assert not platform.started


def test_neither_an_environment_nor_a_readable_taskset(platform):
    code, output = run("acme/nothing@2")

    assert code == 1
    assert "require an environment that is published" in output
    assert "If it is a stored taskset, check its name" in output
    assert not platform.started


def test_a_failed_taskset_lookup_is_not_reported_as_missing(platform):
    platform.answers["/hub/tasksets/acme/terminal"] = APIError(
        "HTTP 403: This key can't read environments", status_code=403
    )

    code, output = run("acme/terminal@3")

    assert code == 1
    assert "This key can't read environments" in output
    assert "prime env push" not in output
    assert not platform.started


def test_the_platforms_refusal_is_shown(platform, monkeypatch):
    refuse = APIError(
        "HTTP 400: Hosted evaluations of stored tasksets aren't available yet", status_code=400
    )

    def request(method, endpoint, **kwargs):
        if method == "POST":
            raise refuse
        return Platform.request(platform, method, endpoint)

    monkeypatch.setattr(platform, "request", request)

    code, output = run("acme/terminal@3")

    assert code == 1
    assert "aren't available yet" in output
    assert "already started" not in output
    assert "may have started" not in output


@pytest.mark.parametrize(
    "failure",
    [
        APITimeoutError("The request timed out; try again."),
        APIError("Couldn't reach Prime Intellect; check your connection and try again."),
        APIError("HTTP 502: Bad Gateway", status_code=502),
    ],
)
def test_an_unclear_failure_says_it_may_have_started(platform, monkeypatch, failure):
    def request(method, endpoint, **kwargs):
        if method == "POST":
            raise failure
        return Platform.request(platform, method, endpoint)

    monkeypatch.setattr(platform, "request", request)

    code, output = run("acme/gsm8k")

    assert code == 1
    assert str(failure) in output
    assert "It may have started anyway. Check `prime eval list`" in output


@pytest.mark.parametrize(
    "second",
    [
        'env_id = "acme/terminal"',
        # Environments with different settings are sent as separate requests too.
        'env_id = "acme/wordle"\nnum_examples = 9',
    ],
)
def test_a_later_refusal_shows_what_already_started(platform, monkeypatch, tmp_path, second):
    def request(method, endpoint, **kwargs):
        if method == "POST" and platform.started:
            raise APIError("HTTP 400: refused", status_code=400)
        return Platform.request(platform, method, endpoint, **kwargs)

    monkeypatch.setattr(platform, "request", request)
    config = tmp_path / "evals.toml"
    config.write_text(
        f'model = "some/model"\n[[eval]]\nenv_id = "acme/gsm8k"\n[[eval]]\n{second}\n'
    )

    code, output = run(str(config))

    assert code == 1
    assert platform.subjects() == [(["env-1"], None)]
    assert "HTTP 400: refused" in output
    assert "Environments: acme/gsm8k\n" in output
    assert "Evaluation IDs: eval-1-0\n" in output
    assert "stop them with `prime eval stop EVAL_ID`" in output
    assert "may have started" not in output


def test_a_config_mixes_environments_and_tasksets(platform, tmp_path):
    config = tmp_path / "evals.toml"
    config.write_text(
        'model = "some/model"\n'
        + "".join(
            f'[[eval]]\nenv_id = "acme/{name}"\n'
            for name in ("terminal@3", "gsm8k", "swe", "wordle")
        )
    )

    code, output = run(str(config))

    assert code == 0, output
    # Environments share a request. A request takes one taskset.
    assert platform.subjects() == [
        (["env-1", "env-2"], None),
        ([], "acme/terminal@3"),
        ([], "acme/swe@1"),
    ]
    assert "Environments: acme/gsm8k, acme/wordle, acme/terminal@3, acme/swe@1" in output
    assert "Evaluation IDs: eval-1-0, eval-1-1, eval-2-0, eval-3-0" in output
