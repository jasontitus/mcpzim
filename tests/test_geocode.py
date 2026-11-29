import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcpzim.geocode import (
    Geocoder,
    fold,
    normalize_prefix,
    prefix_candidates,
    sub_bucket_for,
)


def test_prefix_lowercases_and_truncates():
    assert normalize_prefix("New York") == "ne"


def test_prefix_pads_short_queries():
    assert normalize_prefix("a") == "a_"
    assert normalize_prefix("") == "__"


def test_prefix_replaces_non_alphanumeric():
    assert normalize_prefix(" x") == "_x"
    assert normalize_prefix("1-foo") == "1_"
    # Keys are computed from the FOLDED name, as streetzim's writer keys it
    # (cloud/search_shards.py prefix_key): "Zürich" is filed under "zu".
    # (This pinned "z_", the key of a raw non-ASCII second character, which
    # no writer emits.) A second character that stays non-ASCII after the
    # fold still becomes "_".
    assert normalize_prefix("Zürich") == "zu"
    assert normalize_prefix("Łódź") == "u142"
    assert normalize_prefix("Ołtarzew") == "o_"


def test_prefix_keeps_digits_and_underscores():
    assert normalize_prefix("42nd Street") == "42"
    assert normalize_prefix("_private") == "_p"


def test_prefix_non_ascii_lead_buckets_by_codepoint():
    # The writer splits non-ASCII names into one chunk per leading codepoint
    # ("u" + lowercase hex) instead of a single giant "__" chunk; the old
    # Python key sent every such query to "__" and found nothing.
    assert normalize_prefix("東京") == "u6771"
    assert normalize_prefix("Подвесной мост") == "u43f"
    assert normalize_prefix("ابوظبي") == "u627"
    # The fold strips the accent, so "é1-foo" keys like "e1-foo" (was "ue9").
    assert normalize_prefix("é1-foo") == "e1"


def test_prefix_is_codepoint_based_not_grapheme_based():
    # The writer folds before keying: "İ" decomposes to "I" + U+0307 and the
    # dot goes, so "İstanbul" is "is" (was "i_"); a decomposed "é" loses its
    # accent like a precomposed one, so "e\u0301cole" is "ec" (was "ue9").
    assert normalize_prefix("İstanbul") == "is"
    assert normalize_prefix("e\u0301cole") == "ec"
    # Hangul decomposes to jamo: the writer keys "서울" by its leading jamo.
    assert normalize_prefix("서울") == "u1109"


def test_fold_ignores_case_and_diacritics():
    assert fold("Zürich") == "zurich"
    assert fold("São Paulo") == "sao paulo"
    assert fold("Montréal") == "montreal"
    assert fold("école") == "ecole"
    assert fold("Main St") == "main st"
    assert fold("東京") == "東京"


def test_prefix_candidates_are_the_writers_key_only():
    # No "literal" raw-codepoint key: no streetzim writer ever emitted one.
    assert prefix_candidates("École") == ["ec"]
    assert prefix_candidates("Zürich") == ["zu"]
    assert prefix_candidates("New York") == ["ne"]
    assert prefix_candidates("東京") == ["u6771"]


def test_sub_bucket_matches_fnv1a_32():
    # Published FNV-1a 32-bit test vectors; n_buckets=2**32 exposes the raw hash.
    assert sub_bucket_for("", 2**32) == 0x811C9DC5
    assert sub_bucket_for("a", 2**32) == 0xE40C292C
    assert sub_bucket_for("foobar", 2**32) == 0xBF9CF968
    assert 0 <= sub_bucket_for("Stanford University") < 16


# ---------------------------------------------------------------------------
# Geocoder.search against an in-memory ZIM
# ---------------------------------------------------------------------------


class _Entry:
    def __init__(self, path, payload):
        self.path = path
        self.is_redirect = False
        self._payload = payload

    def get_item(self):
        return SimpleNamespace(content=self._payload, mimetype="application/json")


class _Archive:
    def __init__(self, files):
        self.files = files
        self.reads: list[str] = []

    def get_entry_by_path(self, path):
        if path not in self.files:
            raise KeyError(path)
        self.reads.append(path)
        data = self.files[path]
        return _Entry(path, data if isinstance(data, bytes) else json.dumps(data).encode("utf-8"))


def _zim(files, name="streetzim_test.zim"):
    return SimpleNamespace(path=Path("/nonexistent") / name, lock=threading.Lock(), archive=_Archive(files))


def _rec(name, lat=1.0, lon=2.0, t="poi", **extra):
    return {"n": name, "t": t, "a": lat, "o": lon, **extra}


def test_search_non_ascii_bucket():
    zim = _zim(
        {
            "search-data/manifest.json": {"chunks": {"u6771": 1}},
            "search-data/u6771.json": [_rec("東京駅", 35.68, 139.76)],
        }
    )
    assert [p.name for p in Geocoder().search(zim, "東京")] == ["東京駅"]


def test_search_reads_hot_split_sub_chunks():
    leaves = [f"st-{b:x}" for b in range(16)]
    target = f"st-{sub_bucket_for('Stanford University'):x}"
    files = {
        "search-data/manifest.json": {
            "chunks": {leaf: 1 for leaf in leaves},
            "sub_chunks": {"st": leaves},
        }
    }
    for leaf in leaves:
        files[f"search-data/{leaf}.json"] = [_rec(f"Stone {leaf}")]
    files[f"search-data/{target}.json"] = [_rec("Stanford University", 37.43, -122.17)]
    zim = _zim(files)
    hits = Geocoder().search(zim, "Stanford University", limit=1)
    assert [(p.name, p.lat) for p in hits] == [("Stanford University", 37.43)]
    # The leaf an exact name hashes to is read first.
    assert zim.archive.reads[1] == f"search-data/{target}.json"


def test_search_prefix_absent_from_manifest_reads_nothing():
    zim = _zim({"search-data/manifest.json": {"chunks": {"ab": 1}}, "search-data/zz.json": [_rec("Zzyzx")]})
    assert Geocoder().search(zim, "Zzyzx") == []
    assert zim.archive.reads == ["search-data/manifest.json"]


def test_search_without_manifest_reads_chunk_directly():
    zim = _zim({"search-data/no.json": [_rec("North Cafe")]})
    assert [p.name for p in Geocoder().search(zim, "north")] == ["North Cafe"]


def test_search_matches_without_accents_and_finds_folded_bucket():
    # A writer that strips diacritics files "Zürich" under "zu" and "École…"
    # under "ec"; typed queries may or may not carry the accents.
    zim = _zim(
        {
            "search-data/manifest.json": {"chunks": {"zu": 1, "ec": 1, "mo": 1}},
            "search-data/zu.json": [_rec("Zürich HB")],
            "search-data/ec.json": [_rec("École Polytechnique")],
            "search-data/mo.json": [_rec("Montréal")],
        }
    )
    g = Geocoder()
    assert [p.name for p in g.search(zim, "Zurich")] == ["Zürich HB"]
    assert [p.name for p in g.search(zim, "Zürich")] == ["Zürich HB"]
    assert [p.name for p in g.search(zim, "École")] == ["École Polytechnique"]
    assert [p.name for p in g.search(zim, "montreal")] == ["Montréal"]


def test_search_skips_malformed_records():
    zim = _zim(
        {
            "search-data/manifest.json": {"chunks": {"ma": 1}},
            "search-data/ma.json": [
                "not a record",
                None,
                {"n": 42},
                {"n": "Main Street", "a": "north", "o": 1},
                {"n": "Main Square", "a": float("nan"), "o": 1},
                _rec("Main Gate", 5.0, 6.0),
            ],
        }
    )
    assert [p.name for p in Geocoder().search(zim, "main")] == ["Main Gate"]


def test_search_ranking_is_deterministic_and_respects_limit_and_kinds():
    zim = _zim(
        {
            "search-data/manifest.json": {"chunks": {"ma": 1}},
            "search-data/ma.json": [
                _rec("Main Street", 1, 1, t="street"),
                _rec("Main St", 2, 2, t="street"),
                _rec("Main St", 3, 3, t="addr"),
                _rec("Old Main St", 4, 4, t="street"),
            ],
        }
    )
    g = Geocoder()
    # streetzim's viewer reads addresses only for a query with a digit (the
    # streaming filter in 300-search.js), so the address "Main St" waits for
    # kinds=["addr"]; this used to list it second.
    assert [(p.name, p.lat) for p in g.search(zim, "main st")] == [
        ("Main St", 2.0),
        ("Main Street", 1.0),
        ("Old Main St", 4.0),
    ]
    assert [p.lat for p in g.search(zim, "main st", kinds=["addr"])] == [3.0]
    assert len(g.search(zim, "main st", kinds=[])) == 3
    assert len(g.search(zim, "main st", limit=1)) == 1
    assert g.search(zim, "main st", limit=0) == []
    assert g.search(zim, "main st", limit=-3) == []


@pytest.mark.parametrize("query", ["", "   "])
def test_search_empty_query(query):
    zim = _zim({"search-data/manifest.json": {"chunks": {}}})
    assert Geocoder().search(zim, query) == []


def test_decomposed_input_keys_like_the_precomposed_name():
    from mcpzim.geocode import normalize_prefix

    # Both spellings fold to "aeroport" / "ecole", the writer's keys (these
    # pinned "a_" and "ue9", keys of the unfolded accent).
    assert normalize_prefix("Ae\u0301roport") == normalize_prefix("Aéroport") == "ae"
    assert normalize_prefix("e\u0301cole") == normalize_prefix("école") == "ec"
