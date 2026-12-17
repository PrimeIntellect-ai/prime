import pytest


@pytest.fixture(autouse=True)
def _auto_detect_terminal(monkeypatch):
    # Rich treats FORCE_COLOR (any value) as a terminal; with TERM=dumb it then
    # fixes the width at 80 and ignores the COLUMNS the tests pass.
    monkeypatch.delenv("FORCE_COLOR", raising=False)


@pytest.fixture(autouse=True)
def _no_os_keychain():
    """Device keys go to a file under the test's HOME, never the real keychain."""
    import keyring
    from keyring.backends import fail
    from prime_cli.core import dpop

    previous = keyring.get_keyring()
    keyring.set_keyring(fail.Keyring())
    dpop.load_device_key.cache_clear()
    yield
    keyring.set_keyring(previous)
    dpop.load_device_key.cache_clear()


@pytest.fixture(autouse=True)
def _no_user_identity_agent(monkeypatch):
    """Keep the user's real ~/.ssh/config (ssh -G) out of volume ssh tests."""
    from prime_cli.commands import volumes

    monkeypatch.setattr(volumes, "_identity_agent", lambda host: None)


@pytest.fixture(autouse=True)
def _no_config_check_wait(monkeypatch):
    """Dispatch tests mock create_run only: skip polling the run after it.
    test_train_config_check.py puts the real wait back."""
    from prime_cli.commands import rl

    monkeypatch.setattr(rl, "_check_config", lambda run_id, output: {})


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A fake Hub API that every APIClient talks to, for push tests."""
    import httpx
    from fake_hub import API, FakeHub
    from prime_cli.core.client import APIClient
    from prime_cli.utils import hub as hub_module

    fake = FakeHub()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRIME_API_KEY", "test-key")
    monkeypatch.setenv("PRIME_API_BASE_URL", API)
    monkeypatch.delenv("PRIME_TEAM_ID", raising=False)

    original_init = APIClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.client = httpx.Client(
            transport=httpx.MockTransport(fake.handle), headers=self.client.headers
        )

    monkeypatch.setattr(APIClient, "__init__", init)

    def put(url, content, headers, timeout):
        fake.uploads[url.rsplit("/", 1)[-1]] = content.read()
        return httpx.Response(200, request=httpx.Request("PUT", url))

    monkeypatch.setattr(hub_module.httpx, "put", put)
    return fake
