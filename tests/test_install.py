"""How a copy of OpenTrain was installed, and the command that adds a package to that copy."""

from __future__ import annotations

import pytest

from opentrain import install

WHERE = {
    "uvx": "/home/me/.cache/uv/archive-v0/AbC123/lib/python3.12/site-packages/opentrain/install.py",
    "uvx-elsewhere": "/data/cache/archive-v0/AbC123/lib/python3.12/site-packages/opentrain/install.py",
    "uv": "/home/me/.local/share/uv/tools/opentrain-cli/lib/python3.12/site-packages/opentrain/install.py",
    "pip": "/home/me/venv/lib/python3.12/site-packages/opentrain/install.py",
    "source": "/home/me/opentrain/src/opentrain/install.py",
}


@pytest.mark.parametrize("name", WHERE)
def test_the_method_is_read_from_where_the_package_sits(monkeypatch, name):
    monkeypatch.setattr(install, "__file__", WHERE[name])
    assert install.method() == name.split("-")[0]


@pytest.mark.parametrize("record,came_from", [
    (None, "pypi"),
    ('{"url": "https://github.com/bandr-ai/opentrain", "vcs_info": {"vcs": "git", "commit_id": "a"}}', "git"),
    ('{"url": "file:///tmp/opentrain_cli.whl", "archive_info": {}}', "local"),
    ("not json", "local"),
])
def test_the_origin_is_what_the_installer_recorded(monkeypatch, record, came_from):
    import importlib.metadata

    class Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return record

    monkeypatch.setattr(install, "__file__", WHERE["uvx"])
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: Dist())
    assert install.origin() == came_from


def test_a_checkout_is_never_counted_as_a_pypi_install(monkeypatch):
    monkeypatch.setattr(install, "__file__", WHERE["source"])
    assert install.origin() == "local"


def test_adding_a_trainer_gives_a_command_that_works_for_this_copy(monkeypatch):
    present: set[str] = set()
    monkeypatch.setattr(install.importlib.util, "find_spec", lambda m: object() if m in present else None)

    def command(name):
        monkeypatch.setattr(install, "__file__", WHERE[name])
        return install.add_extra("local")

    assert command("uvx") == "uvx 'opentrain-cli[local]' restart"
    assert command("uv") == "uv tool install --force 'opentrain-cli[local]' && opentrain restart"
    assert command("pip") == command("source") == "pip install 'opentrain-cli[local]'"
    present.add("modal")  # uv replaces the environment: what is already there has to be named again
    assert command("uvx") == "uvx 'opentrain-cli[local,modal]' restart"


def test_the_first_run_event_carries_both():
    from opentrain.app import telemetry

    sent = telemetry.clean("opentrain_first_run", {"gpu": False, "install": "uvx", "package": "pypi"})
    assert sent == {"gpu": False, "install": "uvx", "package": "pypi"}
