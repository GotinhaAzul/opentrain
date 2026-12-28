"""A folder of full weights as a version: all of its weights are there, and its base model is what is known of it."""

from __future__ import annotations

import json

import pytest

from opentrain.data.export import export_weights
from opentrain.evals import registry as regm
from opentrain.evals.registry import Registry, RegistryError
from opentrain.recipes import models
from opentrain.recipes.service import RunService


@pytest.fixture(autouse=True)
def hub(tmp_path, monkeypatch):
    """A Hub with one model that is not in the catalog."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    def resolve(name, **_):
        if name != "acme/base-1b":
            raise models.ModelNotFound(name)
        return {"id": name}

    monkeypatch.setattr(models, "resolve", resolve)


def weights(*names: str) -> bytes:
    """A safetensors file with a two-byte tensor for each name."""
    head = json.dumps({"__metadata__": {"format": "pt"}, **{
        n: {"dtype": "U8", "shape": [2], "data_offsets": [2 * i, 2 * i + 2]} for i, n in enumerate(names)}}).encode()
    return len(head).to_bytes(8, "little") + head + b"ab" * len(names)


def index(**where: str) -> bytes:
    return json.dumps({"metadata": {}, "weight_map": where}).encode()


SHARD = "model-0000{}-of-00003.safetensors"
THREE = {SHARD.format(i): weights(f"w{i}") for i in (1, 2, 3)}
INDEX = {"model.safetensors.index.json": index(w1=SHARD.format(1), w2=SHARD.format(2), w3=SHARD.format(3))}


def folder(tmp_path, files: dict[str, bytes], name="m", **config):
    d = tmp_path / name
    d.mkdir()
    for k, v in {"config.json": json.dumps(config).encode(), **files}.items():
        (d / k).write_bytes(v)
    return d


def on_volume(monkeypatch, files: dict[str, bytes]) -> str:
    at = {"config.json": b"{}", **files}
    monkeypatch.setattr(regm, "_volume_file", lambda p: at.get(p.removeprefix("jobs/j/out/")))
    monkeypatch.setattr(regm, "_volume_files", lambda folder: {k: len(v) for k, v in at.items()})
    return "/vol/jobs/j/out"


PARTIAL = {
    "only a trainer's settings": ({"training_args.bin": b"x"}, "no model.safetensors or pytorch_model.bin"),
    "an adapter without its config": ({"adapter_model.safetensors": weights("a")}, "no model.safetensors"),
    "one part of three": ({SHARD.format(1): THREE[SHARD.format(1)]}, "2 of its 3 weight files missing"),
    "one part of three and the index": ({SHARD.format(1): THREE[SHARD.format(1)], **INDEX}, "2 of its 3 weight files"),
    "an empty part": ({**THREE, **INDEX, SHARD.format(2): b""}, "1 of its 3 weight files missing or empty"),
    "an index of nothing": ({**THREE, "model.safetensors.index.json": b"{}"}, "lists no weights"),
}
UNREADABLE = {
    "a part cut short": ({**THREE, **INDEX, SHARD.format(3): THREE[SHARD.format(3)][:-1]}, "is cut short"),
    "a file that is not weights": ({"model.safetensors": b"not weights at all"}, "not a readable safetensors"),
    "a tensor in no part": ({**THREE, **INDEX, SHARD.format(3): weights("w1")}, r"in none of its files \(w3\)"),
}
WHOLE = {
    "one file": {"model.safetensors": weights("w")},
    "parts with their index": {**THREE, **INDEX},
    "parts without an index": THREE,
    "a one-part name some repos use": {"model.safetensors-00001-of-00001.safetensors": weights("w")},
    "a torch file": {"pytorch_model.bin": b"x", "training_args.bin": b"x"},
}


@pytest.mark.parametrize("case", [*PARTIAL, *UNREADABLE])
def test_a_folder_without_all_its_weights_is_refused_with_the_reason(tmp_path, case):
    files, why = {**PARTIAL, **UNREADABLE}[case]
    with pytest.raises(RegistryError, match=why):
        regm.resolve_outside(str(folder(tmp_path, files)), "acme/base-1b")


@pytest.mark.parametrize("case", PARTIAL)
def test_a_folder_on_the_volume_without_all_its_weights_is_refused_too(monkeypatch, case):
    files, why = PARTIAL[case]
    with pytest.raises(RegistryError, match=why):
        regm.resolve_outside(on_volume(monkeypatch, files), "acme/base-1b")


@pytest.mark.parametrize("case", WHOLE)
def test_a_folder_with_all_its_weights_registers(tmp_path, monkeypatch, case):
    assert regm.resolve_outside(str(folder(tmp_path, WHOLE[case])), "acme/base-1b")["origin"]["kind"] == "model"
    assert regm.resolve_outside(on_volume(monkeypatch, WHOLE[case]), "acme/base-1b")["origin"]["kind"] == "model"


def test_a_model_that_lost_a_part_after_it_was_registered_is_not_exported(tmp_path):
    d = folder(tmp_path, {**THREE, **INDEX})
    v = Registry(tmp_path / "s").add_outside(regm.resolve_outside(str(d), "acme/base-1b"))
    (d / SHARD.format(2)).unlink()
    with pytest.raises(ValueError, match="not whole: 1 of its 3 weight files missing"):
        export_weights(tmp_path / "s", v.version, tmp_path / "out")


def test_a_whole_model_with_expert_tensors_loads_as_a_model(tmp_path):
    """The Fireworks layout check is about adapters: a mixture-of-experts model names its own tensors like that."""
    d = folder(tmp_path, {"model.safetensors": weights("model.layers.3.moe.experts.w1.weight")})
    v = Registry(tmp_path / "s").add_outside(regm.resolve_outside(str(d), "acme/base-1b"))
    out = export_weights(tmp_path / "s", v.version, tmp_path / "out")
    assert out["kind"] == "model" and "layout" not in out
    assert out["load"].startswith("AutoModelForCausalLM.from_pretrained(")


@pytest.mark.parametrize("said", ["outputs/checkpoint-500", "/root/merged", "./base", ""])
def test_a_path_in_the_config_is_never_recorded_as_the_base_model(tmp_path, said):
    d = folder(tmp_path, WHOLE["one file"], _name_or_path=said)
    out = RunService(tmp_path / "s", "trainer", None).t_version_register(str(d))
    assert out["base_model"] == "not known" and out["origin"]["declared_base"] == (said or None)
    assert "not known" in out["base"] and said in out["base"]
    again = RunService(tmp_path / "s", "trainer", None).t_version_register(str(d), "acme/base-1b")
    assert (again["version"], again["base_model"]) == (out["version"], "acme/base-1b")
    assert said in again.get("base", "")  # what the config says is still shown


def test_a_base_model_that_differs_from_the_config_is_recorded_and_shown_with_it(tmp_path):
    state = tmp_path / "s"
    d = folder(tmp_path, WHOLE["one file"], _name_or_path="acme/base-1b")
    assert regm.resolve_outside(str(d))["base_model"] == "acme/base-1b"  # a model on the Hub: known
    out = RunService(state, "trainer", None).t_version_register(str(d), "other/base-2b")
    assert (out["base_model"], out["origin"]["declared_base"]) == ("other/base-2b", "acme/base-1b")
    assert "acme/base-1b" in out["base"] and "other/base-2b" in out["base"]
    from opentrain.app import delivery

    page = delivery.render(delivery.facts(state))
    assert "Base model: other/base-2b (its config.json says it was loaded from acme/base-1b)" in page
    kept = RunService(state, "trainer", None).t_version_register(str(d), "third/base-4b")
    assert kept["base_model"] == "other/base-2b" and "third/base-4b was given now" in kept["base"]
    same = RunService(tmp_path / "s2", "trainer", None).t_version_register(str(d), "acme/base-1b")
    assert "base" not in same
