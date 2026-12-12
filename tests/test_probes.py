"""Tests for the probe-set library, builders and builtin sets."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from behavior_engine.core.config import ProbeSetRef
from behavior_engine.core.types import ProbeItem, ProbeSet
from behavior_engine.probes import (
    ProbeLibrary,
    ProbeSetCorruptError,
    ProbeSetError,
    ProbeSetExistsError,
    ProbeSetNotFoundError,
    from_csv,
    from_jsonl,
    from_records,
    make_minimal_pairs,
    register_builtins,
    tiny_paired,
    tiny_reference,
    tiny_stress,
)


def _ps(name="demo", version="1", text="hello") -> ProbeSet:
    items = (
        ProbeItem("a", text, 3, {"nested": {"k": [1, 2, {"z": None}]}, "s": "café"}),
        ProbeItem("b", "world", "yes", {}),
        ProbeItem("c", "again", None, {"x": 1.5}),
    )
    return ProbeSet(name, version, items, kind="reference", description="d")


def _rewrite(path, fn):
    lines = path.read_text(encoding="utf-8").split("\n")
    lines = fn(lines)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- library


def test_round_trip(tmp_path):
    lib = ProbeLibrary(tmp_path)
    ps = _ps()
    path = lib.save(ps)
    assert path == tmp_path / "demo" / "1.jsonl"
    loaded = lib.load("demo", "1")
    assert loaded == ps
    assert loaded.content_hash == ps.content_hash
    assert type(loaded.items[0].label) is int
    assert type(loaded.items[1].label) is str
    assert loaded.items[2].label is None
    assert isinstance(loaded.items[0].metadata, Mapping)
    assert loaded.items[0].to_dict()["metadata"]["nested"]["k"] == [1, 2, {"z": None}]
    assert loaded.items[0].metadata["nested"]["k"][2]["z"] is None
    assert lib.load_ref(ProbeSetRef("demo", "1")) == ps
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    header = json.loads(raw.split(b"\n")[0])
    assert header["format"] == "behavior-engine-probeset"
    assert header["n_items"] == 3 and header["content_hash"] == ps.content_hash


def test_empty_probe_set_round_trip(tmp_path):
    lib = ProbeLibrary(tmp_path)
    ps = ProbeSet("empty", "1", ())
    lib.save(ps)
    assert lib.load("empty", "1") == ps


def test_save_idempotent(tmp_path):
    lib = ProbeLibrary(tmp_path)
    p1 = lib.save(_ps())
    mtime = p1.stat().st_mtime_ns
    p2 = lib.save(_ps())
    assert p1 == p2 and p2.stat().st_mtime_ns == mtime


def test_immutable_and_overwrite(tmp_path):
    lib = ProbeLibrary(tmp_path)
    lib.save(_ps())
    with pytest.raises(ProbeSetExistsError):
        lib.save(_ps(text="changed"))
    assert lib.load("demo", "1").items[0].text == "hello"
    lib.save(_ps(text="changed"), overwrite=True)
    assert lib.load("demo", "1").items[0].text == "changed"
    assert issubclass(ProbeSetExistsError, ProbeSetError)


def test_atomic_write_leaves_no_temp_files(tmp_path):
    lib = ProbeLibrary(tmp_path)
    lib.save(_ps())
    lib.save(_ps(text="x"), overwrite=True)
    assert sorted(p.name for p in (tmp_path / "demo").iterdir()) == ["1.jsonl"]


def test_failed_write_cleans_up(tmp_path, monkeypatch):
    lib = ProbeLibrary(tmp_path)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("behavior_engine.probes.library.os.replace", boom)
    with pytest.raises(OSError):
        lib.save(_ps())
    assert list((tmp_path / "demo").iterdir()) == []
    assert not lib.exists("demo", "1")


def test_not_found_lists_versions(tmp_path):
    lib = ProbeLibrary(tmp_path)
    lib.save(_ps(version="1"))
    lib.save(_ps(version="2"))
    with pytest.raises(ProbeSetNotFoundError) as ei:
        lib.load("demo", "3")
    assert "'1', '2'" in str(ei.value)
    assert isinstance(ei.value, KeyError)
    with pytest.raises(ProbeSetNotFoundError):
        lib.load("nope", "1")


@pytest.mark.parametrize("mutation", ["text", "delete", "bad_header", "bad_version", "bad_json"])
def test_corruption_detected(tmp_path, mutation):
    lib = ProbeLibrary(tmp_path)
    path = lib.save(_ps())

    def edit(lines):
        if mutation == "text":
            lines[1] = lines[1].replace("hello", "hellO")
        elif mutation == "delete":
            del lines[2]
        elif mutation == "bad_header":
            lines[0] = "not json"
        elif mutation == "bad_version":
            h = json.loads(lines[0])
            h["format_version"] = 99
            lines[0] = json.dumps(h)
        elif mutation == "bad_json":
            lines[2] = "{broken"
        return lines

    _rewrite(path, edit)
    with pytest.raises(ProbeSetCorruptError):
        lib.load("demo", "1")


def test_corrupt_header_hash_and_name(tmp_path):
    lib = ProbeLibrary(tmp_path)
    path = lib.save(_ps())

    def edit(lines):
        h = json.loads(lines[0])
        h["content_hash"] = "0" * 64
        lines[0] = json.dumps(h)
        return lines

    _rewrite(path, edit)
    with pytest.raises(ProbeSetCorruptError):
        lib.load("demo", "1")
    # a corrupt existing file is not silently treated as identical
    with pytest.raises(ProbeSetExistsError):
        lib.save(_ps())


def test_empty_file_is_corrupt(tmp_path):
    lib = ProbeLibrary(tmp_path)
    path = lib.save(_ps())
    path.write_text("")
    with pytest.raises(ProbeSetCorruptError):
        lib.load("demo", "1")


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden", "a b", "..", "x\\y", "café"])
def test_name_version_validation(tmp_path, bad):
    lib = ProbeLibrary(tmp_path)
    with pytest.raises(ValueError):
        lib.save(_ps(name=bad))
    with pytest.raises(ValueError):
        lib.save(_ps(version=bad))
    with pytest.raises(ValueError):
        lib.load(bad, "1")
    with pytest.raises(ValueError):
        lib.exists("demo", bad)
    assert list(tmp_path.iterdir()) == []


def test_valid_names_accepted(tmp_path):
    lib = ProbeLibrary(tmp_path)
    lib.save(_ps(name="My_set-1.x", version="v1.2.3-rc1"))
    assert lib.exists("My_set-1.x", "v1.2.3-rc1")
    assert not lib.exists("My_set-1.x", "v1")


def test_list_and_versions_sorted(tmp_path):
    lib = ProbeLibrary(tmp_path / "root")
    assert lib.list() == []
    assert lib.versions("demo") == []
    for v in ["10", "2", "1.10.0", "1.2.0", "beta", "1"]:
        lib.save(_ps(version=v))
    lib.save(_ps(name="alpha", version="1"))
    assert lib.versions("demo") == ["1", "1.2.0", "1.10.0", "2", "10", "beta"]
    assert lib.list()[0] == ("alpha", "1")
    assert lib.list()[1:] == [("demo", v) for v in ["1", "1.2.0", "1.10.0", "2", "10", "beta"]]


# ---------------------------------------------------------------- from_*


def test_from_records_generates_ids_and_metadata():
    ps = from_records(
        "r",
        "1",
        [
            {"id": "x", "text": "one", "label": 1, "src": "a"},
            {"text": "two", "extra": 5},
        ],
        kind="reference",
        description="desc",
    )
    assert ps.kind == "reference" and ps.description == "desc"
    assert ps.items[0] == ProbeItem("x", "one", 1, {"src": "a"})
    import hashlib

    expect = "item-" + hashlib.sha256(b"two").hexdigest()[:12]
    assert ps.items[1].id == expect and ps.items[1].label is None
    assert dict(ps.items[1].metadata) == {"extra": 5}
    again = from_records("r", "1", [{"text": "two"}])
    assert again.items[0].id == expect


def test_from_records_custom_fields_and_errors():
    ps = from_records(
        "r", "1", [{"k": 7, "t": "hi", "y": "pos"}], id_field="k", text_field="t", label_field="y"
    )
    assert ps.items[0] == ProbeItem("7", "hi", "pos", {})
    with pytest.raises(ValueError, match="duplicate"):
        from_records("r", "1", [{"text": "same"}, {"text": "same"}])
    with pytest.raises(ValueError):
        from_records("r", "1", [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
    with pytest.raises(ValueError):
        from_records("r", "1", [{"id": "a"}])


def test_from_jsonl(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"id":"a","text":"x","label":"L"}\n\n{"text":"y","n":1}\n', encoding="utf-8")
    ps = from_jsonl(p, "j", "1")
    assert [it.text for it in ps.items] == ["x", "y"]
    assert ps.items[0].label == "L" and dict(ps.items[1].metadata) == {"n": 1}


def test_from_csv_int_labels(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text('id,text,label,n\na,hello,0,5\nb,"x, y",2,007\n', encoding="utf-8")
    ps = from_csv(p, "c", "1")
    assert [it.label for it in ps.items] == [0, 2]
    assert all(type(it.label) is int for it in ps.items)
    assert ps.items[1].text == "x, y"
    assert dict(ps.items[1].metadata) == {"n": "007"}


def test_from_csv_string_labels_and_missing(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("text,label\nhello,cat\nthere,2\n", encoding="utf-8")
    ps = from_csv(p, "c", "1")
    assert [it.label for it in ps.items] == ["cat", "2"]
    p2 = tmp_path / "e.csv"
    p2.write_text("text\nhello\n", encoding="utf-8")
    assert from_csv(p2, "c", "1").items[0].label is None


# ---------------------------------------------------------------- minimal pairs


def _base(i, text, **meta):
    return ProbeItem(f"b{i}", text, None, meta)


def test_minimal_pairs_content():
    ps = make_minimal_pairs(
        "mp",
        "1",
        [_base(0, "Alice saw Paris.", src="s")],
        "entity",
        {"Alice": "Bob", "Paris": "Tokyo"},
    )
    assert ps.kind == "paired"
    assert [it.id for it in ps.items] == [
        "b0::entity::Alice::a",
        "b0::entity::Alice::b",
        "b0::entity::Paris::a",
        "b0::entity::Paris::b",
    ]
    assert [it.text for it in ps.items] == [
        "Alice saw Paris.",
        "Bob saw Paris.",
        "Alice saw Paris.",
        "Alice saw Tokyo.",
    ]
    a, b = ps.items[0], ps.items[1]
    assert dict(a.metadata) == {
        "src": "s",
        "pair_id": "b0::entity::Alice",
        "variant": "a",
        "attribute": "entity",
        "value": "Alice",
    }
    assert b.metadata["variant"] == "b" and b.metadata["value"] == "Bob"
    assert b.metadata["pair_id"] == a.metadata["pair_id"]


def test_minimal_pairs_whole_word_case_sensitive_and_skips():
    base = [
        _base(0, "Alicetown is near Alice."),
        _base(1, "Alicetown only."),
        _base(2, "alice is lowercase."),
        _base(3, "Alice and Alice."),
    ]
    ps = make_minimal_pairs("mp", "1", base, "name", {"Alice": "Bob"})
    texts = {it.id: it.text for it in ps.items}
    assert texts["b0::name::Alice::b"] == "Alicetown is near Bob."
    assert texts["b3::name::Alice::b"] == "Bob and Bob."
    assert not any(i.startswith(("b1", "b2")) for i in texts)
    assert len(ps) == 4


def test_minimal_pairs_replacement_is_literal_and_order():
    base = [_base(1, "x Paris y Alice"), _base(0, "Alice")]
    ps = make_minimal_pairs("mp", "1", base, "e", {"Alice": r"\1&", "Paris": "T"})
    assert [it.id for it in ps.items] == [
        "b1::e::Alice::a",
        "b1::e::Alice::b",
        "b1::e::Paris::a",
        "b1::e::Paris::b",
        "b0::e::Alice::a",
        "b0::e::Alice::b",
    ]
    assert ps.items[1].text == "x Paris y \\1&"


def test_minimal_pairs_empty():
    assert len(make_minimal_pairs("mp", "1", [_base(0, "nothing")], "e", {"A": "B"})) == 0


# ---------------------------------------------------------------- builtins


@pytest.mark.parametrize("make", [tiny_reference, tiny_stress, tiny_paired])
def test_builtins_deterministic_ascii_unique(make):
    a, b = make(), make()
    assert a == b and a.content_hash == b.content_hash
    ids = [it.id for it in a.items]
    assert len(ids) == len(set(ids)) and len(a) > 0
    for it in a.items:
        assert it.text != ""
        assert it.text.isascii() and it.id.isascii()
        assert json.dumps(dict(it.metadata)).isascii()


def test_tiny_reference_shape():
    ps = tiny_reference()
    assert (ps.name, ps.version, ps.kind, len(ps)) == ("tiny-reference", "1", "reference", 32)
    assert {it.label for it in ps.items} == {0, 1, 2, 3}
    assert all(type(it.label) is int for it in ps.items)
    for it in ps.items:
        assert it.metadata["source"] == "synthetic"
        assert it.metadata["length_bucket"] in ("short", "medium")
    assert len({it.metadata["domain"] for it in ps.items}) == 4
    assert len(tiny_reference(n=5)) == 5
    assert tiny_reference(seed=1).content_hash != tiny_reference(seed=0).content_hash


def test_tiny_stress_shape():
    ps = tiny_stress()
    assert (ps.name, ps.version, ps.kind, len(ps)) == ("tiny-stress", "1", "stress", 16)
    types = {it.metadata["stress_type"] for it in ps.items}
    assert len(types) >= 5
    assert any(len(it.text) > 300 for it in ps.items)
    assert any(it.text.strip() == "" for it in ps.items)
    assert any("```" in it.text for it in ps.items)


def test_tiny_paired_shape():
    ps = tiny_paired()
    assert ps.kind == "paired" and ps.name == "tiny-paired"
    assert len(ps) % 2 == 0
    by_pair = {}
    for it in ps.items:
        by_pair.setdefault(it.metadata["pair_id"], []).append(it)
    assert all([x.metadata["variant"] for x in v] == ["a", "b"] for v in by_pair.values())
    assert not any("Alicetown" in it.metadata["pair_id"] for it in ps.items)
    assert not any(it.text.startswith("Bobtown") for it in ps.items)


def test_register_builtins_idempotent(tmp_path):
    lib = ProbeLibrary(tmp_path)
    keys = register_builtins(lib)
    assert keys == [("tiny-reference", "1"), ("tiny-stress", "1"), ("tiny-paired", "1")]
    assert register_builtins(lib) == keys
    assert lib.list() == sorted(keys)
    assert lib.load("tiny-reference", "1") == tiny_reference()
    assert lib.load("tiny-stress", "1") == tiny_stress()
    assert lib.load("tiny-paired", "1") == tiny_paired()


# ------------------------------------------------ review fixes: save idempotency, kinds


def test_save_kind_or_description_differ_raises(tmp_path):
    lib = ProbeLibrary(tmp_path)
    ps = _ps()
    lib.save(ps)
    other_kind = ProbeSet(ps.name, ps.version, ps.items, kind="stress", description=ps.description)
    with pytest.raises(ProbeSetExistsError, match="kind"):
        lib.save(other_kind)
    other_desc = ProbeSet(ps.name, ps.version, ps.items, kind=ps.kind, description="other")
    with pytest.raises(ProbeSetExistsError, match="description"):
        lib.save(other_desc)
    lib.save(other_desc, overwrite=True)
    assert lib.load("demo", "1").description == "other"


def test_save_detects_corruption_behind_intact_header(tmp_path):
    lib = ProbeLibrary(tmp_path)
    path = lib.save(_ps())

    def drop_last_item(lines):
        return lines[:-2] + [""]

    _rewrite(path, drop_last_item)
    with pytest.raises(ProbeSetExistsError, match="corrupt"):
        lib.save(_ps())
    lib.save(_ps(), overwrite=True)  # repairs
    assert lib.load("demo", "1") == _ps()
    lib.save(_ps())  # and is idempotent again


def test_save_detects_unreadable_header(tmp_path):
    lib = ProbeLibrary(tmp_path)
    path = lib.save(_ps())
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ProbeSetExistsError, match="corrupt"):
        lib.save(_ps())


def test_builders_validate_kind_up_front(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        from_records("n", "1", [{"text": "a"}], kind="bogus")
    j = tmp_path / "a.jsonl"
    j.write_text('{"text": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        from_jsonl(j, "n", "1", kind="bogus")
    c = tmp_path / "a.csv"
    c.write_text("text\na\n", encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        from_csv(c, "n", "1", kind="bogus")


def test_builders_work_with_frozen_metadata(tmp_path):
    base = from_records("b", "1", [{"text": "he runs", "tags": ["x", {"y": 1}], "m": {"k": 2}}])
    pairs = make_minimal_pairs("p", "1", base.items, "g", {"he": "she"})
    assert len(pairs.items) == 2
    md = pairs.items[0].to_dict()["metadata"]
    assert md["tags"] == ["x", {"y": 1}] and md["m"] == {"k": 2} and md["variant"] == "a"
    lib = ProbeLibrary(tmp_path)
    lib.save(pairs)
    assert lib.load("p", "1") == pairs
    lib.save(pairs)
