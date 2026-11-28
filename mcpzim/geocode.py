"""Streetzim geocoding: resolve place/address strings to (lat, lon).

StreetZim ZIMs ship a prefix-chunked JSON search index at
``search-data/manifest.json`` + ``search-data/{leaf}.json`` holding places,
POIs, streets, addresses and administrative areas. This module reads it the
way streetzim's own map viewer does, so a local LLM asking "where is 45 Main
St" gets the place the map's search box would show:

* names and queries are folded exactly as streetzim's writer folded them
  (``cloud/search_shards.py`` ``norm``: NFKD, drop combining marks,
  lowercase), and keyed with its ``prefix_key``;
* the leaves read for a query are the viewer's (``getPrefixes`` in
  ``resources/viewer/src/index/300-search.js``): each query word's prefix and
  the whole query's, through character paths and tiers on a split prefix
  (``char_split`` / ``char_ranges``), else every leaf of the prefix
  (``sub_chunks``, hash fan-out, recursive or tree-shaped);
* records match and rank as in the viewer (``_szFormsContain``,
  ``_szTextScore``, ``scoreResults``), without its proximity factor.

The Swift engine (``swift/Sources/MCPZimKit/StreetzimSearch.swift``) is the
same port; ``tests/test_streetzim_search_parity.py`` checks both against
tables generated from streetzim (``tests/fixtures/streetzim/search_generate.py``).
See docs/STREETZIM_CONSUMPTION.md, "Search contract".
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .library import OpenZim

log = logging.getLogger(__name__)

# Raw leaf bytes kept resident (LRU). Leaves are decoded record by record and
# only matches are kept, so no shard's object graph is ever retained.
_LEAF_CACHE_BYTES = 24 * 1024 * 1024
_LEAF_CACHE_MAX = 64
# Stop reading further leaves once this many candidates are in hand (never
# inside the place tier, which the viewer reads in full).
_ENOUGH_MATCHES = 200
# Bytes a whole-prefix re-read (the viewer's few-results fallback) may load.
_WHOLE_PREFIX_FALLBACK_BYTES = 48 * 1024 * 1024


@dataclass
class Place:
    name: str
    type: str
    lat: float
    lon: float
    subtype: str = ""
    location: str = ""

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "type": self.type,
            "lat": self.lat,
            "lon": self.lon,
        }
        if self.subtype:
            d["subtype"] = self.subtype
        if self.location:
            d["location"] = self.location
        return d


# ---------------------------------------------------------------------------
# Fold, words, keys (writer cloud/search_shards.py; viewer SEARCH_SHARDS)
# ---------------------------------------------------------------------------


def fold(text: str) -> str:
    """The writer's ``norm``: NFKD, drop characters of canonical combining
    class != 0, lowercase. "Montreal" finds "Montréal", "ΑΘΗΝΑ" "Αθήνα" and
    "ｶﾞｿﾘﾝ" "ガソリン"; "Lodz" does not find "Łódź" (ł has no decomposition),
    exactly as on the map."""
    text = text or ""
    if text.isascii():
        return text.lower()
    s = unicodedata.normalize("NFKD", text)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _is_mark(c: str) -> bool:
    return unicodedata.category(c)[0] == "M"


def words(folded: str, rule: int = 2) -> list[str]:
    """The writer's ``words(folded, rule)``, every length. Rule 1 (manifests
    without ``word_rule``): runs of alphanumerics. Rule 2: marks continue a
    word but never start one."""
    out: list[str] = []
    cur: list[str] = []
    for c in folded:
        if c.isalnum() or (rule == 2 and cur and _is_mark(c)):
            cur.append(c)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def query_words(folded: str, rule: int) -> list[str]:
    """The words the viewer keys a query by: 2+ code points (rule 2) or 2+
    UTF-16 units (rule 1, the old split byte for byte)."""
    return [w for w in words(folded, rule) if (len(w) if rule == 2 else _utf16_len(w)) >= 2]


def _ascii_key_char(c: str) -> str:
    return c if c == "_" or "0" <= c <= "9" or "a" <= c <= "z" else "_"


def key_for(folded_word: str) -> str:
    """The chunk key of an already-folded word (viewer ``keyFor``, writer
    ``prefix_key``)."""
    if not folded_word:
        return "__"
    c0 = folded_word[0]
    if ord(c0) >= 128:
        return f"u{ord(c0):x}"
    if len(folded_word) < 2:
        return _ascii_key_char(c0) + "_"
    c1 = folded_word[1]
    return _ascii_key_char(c0) + ("_" if ord(c1) >= 128 else _ascii_key_char(c1))


_JS_SPACE = "\t\n\v\f\r                  　﻿"
_JS_SPACE_RE = re.compile("[" + re.escape(_JS_SPACE) + "]")
_JS_SPACES_RE = re.compile("[" + re.escape(_JS_SPACE) + "]+")


def _underscored(folded: str) -> str:
    return _JS_SPACE_RE.sub("_", folded)


def normalize_prefix(query: str) -> str:
    """The key a name typed from its start is filed under: the writer's
    ``prefix_key(norm(name)[:2])``. "École" is ``ec``, "Zürich" ``zu``,
    "İstanbul" ``is``, "東京" ``u6771``, "서울" ``u1109`` (leading jamo)."""
    return key_for(_underscored(fold(query)))


def prefix_candidates(query: str) -> list[str]:
    """Chunk keys for a whole query: the writer's one. (Every writer keyed
    folded text, so there is no raw-codepoint key to try.)"""
    return [normalize_prefix(query)]


def sub_bucket_for(name: str, n_buckets: int = 16) -> int:
    """FNV-1a 32-bit over UTF-8 bytes, mod ``n_buckets`` — the writer's
    ``sub_bucket_for_name`` (and Swift ``Geocoder.subBucketFor``)."""
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % n_buckets


def prioritize_leaves(leaves: list[str], prefix: str, query: str, n_buckets: int = 16) -> list[str]:
    """Put the hash-split branch an exact-name match would hash into first.

    A hash split (``{parent}-{h}…``, under a key or under a character leaf)
    hashes the full record name at its first level, so an exact query
    narrows a 256-leaf prefix to one 16-leaf branch. Every leaf stays in the
    list, in original order within each group. Case variants are tried
    because the hash is case-sensitive. ``prefix`` is unused (kept for
    callers): ``-`` only ever starts a hash suffix.
    """
    del prefix
    if len(leaves) <= 1:
        return list(leaves)

    def first_bucket(leaf: str) -> str | None:
        _, dash, rest = leaf.partition("-")
        return rest.split("-", 1)[0] if dash else None

    first: list[str] = []
    seen: set[str] = set()
    variants = dict.fromkeys(v for v in (query, query.title(), query.lower(), query.upper()) if v)
    for variant in variants:
        bucket = f"{sub_bucket_for(variant, n_buckets):x}"
        for leaf in leaves:
            if leaf not in seen and first_bucket(leaf) == bucket:
                seen.add(leaf)
                first.append(leaf)
    return first + [leaf for leaf in leaves if leaf not in seen]


# ---------------------------------------------------------------------------
# Leaf paths and the manifest (viewer SEARCH_SHARDS / getPrefixes)
# ---------------------------------------------------------------------------


def _token_for(c: str) -> str:
    o = ord(c)
    if o >= 128:
        return f"u{o:x}"
    return c if c == "_" or "0" <= c <= "9" or "a" <= c <= "z" else "_"


def path_tokens(prefix: str, word: str) -> list[str]:
    """Tokens of the code points after the prefix; a prefix starting with
    "u" (any, even ASCII "un") consumed one code point, as writer and viewer
    both test the first letter."""
    return [_token_for(c) for c in word[1 if prefix.startswith("u") else 2 :]]


_RANGE_RE = re.compile(r"r([0-9a-f]+)\.([0-9a-f]+)")


def _token_cp(tok: str) -> int | None:
    if len(tok) == 1:
        return ord(tok)
    if tok.startswith("u"):
        try:
            return int(tok[1:], 16)
        except ValueError:
            return None
    return None


def _token_matches(decl: str, typed: str) -> bool:
    if decl == typed:
        return True
    m = _RANGE_RE.fullmatch(decl)
    if not m:
        return False
    c = _token_cp(typed)
    return c is not None and int(m.group(1), 16) <= c <= int(m.group(2), 16)


def _is_prefix(a: list[str], b: list[str], declared_first: bool) -> bool:
    if len(a) > len(b):
        return False
    return all(_token_matches(x, y) if declared_first else _token_matches(y, x) for x, y in zip(a, b))


def paths_for(declared: list[str], typed: list[str]) -> list[str]:
    out = []
    for d in declared:
        p = d.split("~") if d else []
        if _is_prefix(p, typed, True) or _is_prefix(typed, p, False):
            out.append(d)
    return out


def _lists(m: dict, key: str) -> dict[str, list[str]]:
    v = m.get(key)
    if not isinstance(v, dict):
        return {}
    return {k: [x for x in lst if isinstance(x, str)] for k, lst in v.items() if isinstance(lst, list)}


class SearchManifest:
    """``search-data/manifest.json`` with the viewer's leaf resolution."""

    def __init__(self, m: dict) -> None:
        chunks = m.get("chunks")
        self.chunks: dict = chunks if isinstance(chunks, dict) else {}
        self.sub_chunks = _lists(m, "sub_chunks")
        self.char_split = _lists(m, "char_split")
        self.char_ranges = _lists(m, "char_ranges")
        self.word_rule = 2 if m.get("word_rule") == 2 else 1
        # Names in code-point order: the writer's insertion order, which the
        # viewer's scans walk.
        self._chunk_names = sorted(self.chunks)
        self._sub_names = sorted(self.sub_chunks)
        self._hash_parents: set[str] | None = None

    @property
    def is_empty(self) -> bool:
        return not self.chunks and not self.sub_chunks

    @staticmethod
    def _with_prefix(prefix: str, names: list[str]) -> list[str]:
        i = bisect.bisect_left(names, prefix)
        out = []
        while i < len(names) and names[i].startswith(prefix):
            out.append(names[i])
            i += 1
        return out

    def expand(self, k: str, seen: set[str], out: list[str]) -> None:
        """The viewer's ``expandPrefix``."""
        if k in seen:
            return
        seen.add(k)
        if k in self.chunks:
            out.append(k)
            return
        direct = self.sub_chunks.get(k)
        if direct:
            for d in direct:
                self.expand(d, seen, out)
            return
        found = False
        for sep in ("-", "~"):
            for sk in self._with_prefix(k + sep, self._sub_names):
                found = True
                self.expand(sk, seen, out)
        if found:
            return
        for sep in ("-", "~"):
            for ck in self._with_prefix(k + sep, self._chunk_names):
                if ck not in seen:
                    seen.add(ck)
                    out.append(ck)

    def resolve_leaf(self, name: str) -> list[str]:
        """The viewer's ``resolveLeaf``: a leaf, or its hash children."""
        if name in self.chunks:
            return [name]
        if self._hash_parents is None:
            parents = {k[: k.rindex("-")] for k in self._chunk_names if k.rfind("-") > 0}
            parents.update(self._sub_names)
            self._hash_parents = parents
        if name not in self._hash_parents:
            return []
        out: list[str] = []
        self.expand(name, set(), out)
        return out

    def leaves_for(self, prefix: str, word: str, query: str) -> list[str] | None:
        """``SEARCH_SHARDS.leavesFor``: None when the prefix is not split by
        character, [] when no path holds the typed characters, else the
        covering leaves tier c, p, s (and a: addresses, only for a query
        with a digit and 4+ ASCII word characters)."""
        cs = self.char_split.get(prefix) or self.char_ranges.get(prefix)
        if not cs:
            return None
        typed = path_tokens(prefix, word)
        if not typed:
            return None
        paths = paths_for(cs, typed)
        if not paths:
            return []
        tiers = ["c", "p", "s"]
        if re.search(r"[0-9]", query) and len(re.sub(r"[^A-Za-z0-9_]", "", query)) >= 4:
            tiers.append("a")
        out: list[str] = []
        seen: set[str] = set()
        for t in tiers:
            for p in paths:
                for leaf in self.resolve_leaf(f"{prefix}~{p}~{t}"):
                    if leaf not in seen:
                        seen.add(leaf)
                        out.append(leaf)
        return out

    def plan(self, query: str, *, no_targeting: bool = False, whole_name_only: bool = False) -> tuple[list[str], bool]:
        """The viewer's ``getPrefixes``: (leaves to read in order, whether
        character targeting chose them)."""
        q = fold(query)
        seen: set[str] = set()
        out: list[str] = []
        targeted = False

        def add(word: str) -> None:
            nonlocal targeted
            key = key_for(word)
            leaves = None if no_targeting else self.leaves_for(key, word, q)
            if leaves is None:
                self.expand(key, seen, out)
                return
            targeted = True
            for leaf in leaves:
                if leaf not in seen:
                    seen.add(leaf)
                    out.append(leaf)

        if not whole_name_only:
            for w in query_words(q, self.word_rule):
                add(w)
        add(_underscored(q))
        return out, targeted


def _is_place_tier(leaf: str) -> bool:
    _, sep, tier = leaf.rpartition("~")
    return bool(sep) and (tier == "c" or tier.startswith("c-"))


# ---------------------------------------------------------------------------
# Matching and ranking (viewer _szFormsContain / _szTextScore / scoreResults)
# ---------------------------------------------------------------------------

_ADMIN_CONNECTORS = frozenset({"of", "de", "du", "des", "del", "di", "la", "le", "the"})
_ADMIN_LEVEL_BONUS = {2: 200, 3: 150, 4: 120, 5: 100, 6: 80, 7: 60, 8: 40, 9: 15, 10: 10}
_TYPE_BONUS = {"admin": 25, "place": 20, "airport": 15, "peak": 10, "park": 10, "water": 5, "poi": 5,
               "building": 3, "street": 0}
_PLACE_SUB_BONUS = {"city": 200, "county": 80, "region": 60, "town": 30, "suburb": 10, "village": 8,
                    "neighbourhood": 4}


class SearchQuery:
    """A query folded and split into its whitespace-separated words."""

    def __init__(self, query: str) -> None:
        self.raw = query
        self.folded = fold(query)
        self.words = [w for w in _JS_SPACES_RE.split(self.folded) if w]
        self.has_digit = re.search(r"[0-9]", self.folded) is not None


def _forms(rec: dict) -> list[tuple[str, bool]]:
    """(form, foreign) pairs a record answers to: ``n``, ``nn``, ``nl`` (an
    admin area also ``alt`` and "<name> <type>" / "<type> of <name>"), then
    its ``ln`` names, which are foreign (no exact-match bonus)."""
    admin = rec.get("t") == "admin"
    s = rec.get("s")
    label = fold(s) if admin and isinstance(s, str) and s else ""
    out: list[tuple[str, bool]] = []

    def add(name: object, foreign: bool) -> None:
        h = fold(name if isinstance(name, str) else "")
        if not h:
            return
        if foreign and any(f == h for f, _ in out):
            return
        out.append((h, foreign))
        if label:
            out.append((h + " " + label, foreign))
            out.append((label + " of " + h, foreign))

    add(rec.get("n"), False)
    for k in ("nn", "nl"):
        v = rec.get(k)
        if isinstance(v, str) and v:
            add(v, False)
    if admin and isinstance(rec.get("alt"), list):
        for a in rec["alt"]:
            add(a, False)
    ln = rec.get("ln")
    if isinstance(ln, dict):
        seen: set[str] = set()
        for v in ln.values():
            if isinstance(v, str) and v and v not in seen:
                seen.add(v)
                add(v, True)
    return out


def _words_score(name: str, q: SearchQuery, admin: bool) -> int:
    score = real = 0
    for w in q.words:
        connector = admin and w in _ADMIN_CONNECTORS
        pos = name.find(w)
        if pos < 0:
            if connector:
                continue
            return -1
        if not connector:
            real += 1
        if pos == 0 or name[pos - 1] == " ":
            score += 10
        score += 1
    return -1 if admin and not real else score


def forms_contain(rec: dict, q: SearchQuery) -> bool:
    """The viewer's streaming filter."""
    if not q.folded:
        return True
    if rec.get("t") != "admin":
        return any(q.folded in f for f, _ in _forms(rec))
    return any(_words_score(f, q, True) >= 0 for f, _ in _forms(rec))


def _int(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            return None
    return None


def text_score(rec: dict, q: SearchQuery) -> int:
    """``_szTextScore`` with no visitor languages; -1 when no match."""
    t = rec.get("t")
    admin = t == "admin"
    best = -1
    for f, foreign in _forms(rec):
        s = _words_score(f, q, admin)
        if s < 0:
            continue
        if f == q.folded and not foreign:
            s += 50
        if f.startswith(q.folded):
            s += 25
        best = max(best, s)
    if best < 0:
        return -1
    best += _TYPE_BONUS.get(t, 0) if isinstance(t, str) else 0
    sub = rec.get("s")
    if t == "place" and isinstance(sub, str) and sub:
        best += _PLACE_SUB_BONUS.get(sub, 0)
    if admin:
        best += _ADMIN_LEVEL_BONUS.get(_int(rec.get("al")), 0)
    return best


def has_exact_name(rec: dict, q: SearchQuery) -> bool:
    return any(f == q.folded and not foreign for f, foreign in _forms(rec))


def _dedup_key(rec: dict) -> tuple:
    def num(v: object) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    n = rec.get("n")
    return (n if isinstance(n, str) else "", num(rec.get("a")), num(rec.get("o")))


def rank(entries: list[dict], q: SearchQuery, limit: int) -> list[tuple[int, int]]:
    """The viewer's ``scoreResults`` without proximity: [(index, score)],
    deduplicated on name and point, a place at an admin area's point dropped
    for the area, ordered by score with ties in reading order."""
    if limit <= 0:
        return []
    admin_keys = {_dedup_key(e) for e in entries if e.get("t") == "admin"}
    seen: set[tuple] = set()
    scored: list[tuple[int, int]] = []
    for i, item in enumerate(entries):
        key = _dedup_key(item)
        if key in seen:
            continue
        if item.get("t") != "admin" and key in admin_keys:
            continue
        seen.add(key)
        s = text_score(item, q)
        if s >= 0:
            scored.append((i, s))
    scored.sort(key=lambda x: -x[1])  # stable: ties keep reading order
    return scored[:limit]


def iter_records(raw: bytes) -> Iterator[object]:
    """The elements of a JSON array, one at a time (never the whole list)."""
    text = raw.decode("utf-8")
    dec = json.JSONDecoder()
    ws = re.compile(r"[ \t\n\r]*")
    i = ws.match(text, 0).end()
    if i >= len(text) or text[i] != "[":
        raise ValueError("not a JSON array")
    i = ws.match(text, i + 1).end()
    if i < len(text) and text[i] == "]":
        return
    while True:
        obj, i = dec.raw_decode(text, i)
        yield obj
        i = ws.match(text, i).end()
        if i < len(text) and text[i] == ",":
            i = ws.match(text, i + 1).end()
            continue
        if i < len(text) and text[i] == "]":
            return
        raise ValueError("malformed JSON array")


def _place(rec: dict) -> Place | None:
    # Skip records whose coordinates aren't usable rather than failing the
    # whole geocode over one malformed index entry.
    try:
        lat = float(rec.get("a", 0.0))
        lon = float(rec.get("o", 0.0))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    return Place(
        name=rec["n"],
        type=str(rec.get("t", "") or ""),
        lat=lat,
        lon=lon,
        subtype=str(rec.get("s", "") or ""),
        location=str(rec.get("l", "") or ""),
    )


# ---------------------------------------------------------------------------
# The geocoder
# ---------------------------------------------------------------------------


def _read_bytes(zim: OpenZim, path: str) -> bytes | None:
    with zim.lock:
        try:
            entry = zim.archive.get_entry_by_path(path)
        except Exception:
            return None
        if getattr(entry, "is_redirect", False):
            entry = entry.get_redirect_entry()
        return bytes(entry.get_item().content)


class Geocoder:
    """Per-ZIM cache of search manifests and raw leaf bytes."""

    def __init__(self) -> None:
        self._leaves: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._leaf_bytes = 0
        self._manifests: dict[str, SearchManifest | None] = {}
        self._lock = threading.Lock()

    def _manifest(self, zim: OpenZim) -> SearchManifest | None:
        key = str(zim.path.resolve())
        with self._lock:
            if key in self._manifests:
                return self._manifests[key]
        raw = _read_bytes(zim, "search-data/manifest.json")
        m: SearchManifest | None = None
        if raw is not None:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                parsed = {}
            m = SearchManifest(parsed if isinstance(parsed, dict) else {})
        with self._lock:
            self._manifests.setdefault(key, m)
        return m

    def _leaf(self, zim: OpenZim, leaf: str) -> bytes | None:
        key = (str(zim.path.resolve()), leaf)
        with self._lock:
            cached = self._leaves.get(key)
            if cached is not None:
                self._leaves.move_to_end(key)
                return cached
        raw = _read_bytes(zim, f"search-data/{leaf}.json")
        if raw is None:
            return None
        with self._lock:
            if key not in self._leaves and len(raw) <= _LEAF_CACHE_BYTES:
                self._leaves[key] = raw
                self._leaf_bytes += len(raw)
                while self._leaves and (self._leaf_bytes > _LEAF_CACHE_BYTES or len(self._leaves) > _LEAF_CACHE_MAX):
                    _, old = self._leaves.popitem(last=False)
                    self._leaf_bytes -= len(old)
        return raw

    def _matching(self, zim: OpenZim, leaf: str, keep: Callable[[dict], bool]) -> tuple[list[dict], int]:
        raw = self._leaf(zim, leaf)
        if raw is None:
            return [], 0
        out: list[dict] = []
        try:
            for rec in iter_records(raw):
                if isinstance(rec, dict) and isinstance(rec.get("n"), str) and rec["n"] and keep(rec):
                    out.append(rec)
        except (ValueError, UnicodeDecodeError):
            log.debug("bad JSON at search-data/%s.json in %s", leaf, zim.path.name)
        return out, len(raw)

    def _read(
        self,
        zim: OpenZim,
        leaves: list[str],
        q: SearchQuery,
        kinds: set[str] | None,
        limit: int,
        *,
        exact_early: bool = False,
        budget: int | None = None,
    ) -> tuple[list[dict], dict | None]:
        include_addrs = q.has_digit or bool(kinds and "addr" in kinds)

        def keep(rec: dict) -> bool:
            t = rec.get("t")
            if not include_addrs and t == "addr":
                return False
            if kinds and t not in kinds:
                return False
            return forms_contain(rec, q)

        hashed = any("-" in leaf for leaf in leaves) and not any("~" in leaf for leaf in leaves)
        ordered = prioritize_leaves(leaves, "", q.raw) if exact_early and hashed else leaves
        enough = max(_ENOUGH_MATCHES, limit * 8)
        matching: list[dict] = []
        read = 0
        for leaf in ordered:
            if budget is not None and read >= budget:
                log.info("geocode: whole-prefix re-read stopped at its byte budget")
                break
            got, n = self._matching(zim, leaf, keep)
            read += n
            matching += got
            if exact_early and hashed:
                for rec in got:
                    if has_exact_name(rec, q) and _place(rec) is not None:
                        return [], rec
            if len(leaves) > 1 and len(matching) >= enough and not _is_place_tier(leaf):
                break
        return matching, None

    def search(
        self,
        zim: OpenZim,
        query: str,
        *,
        limit: int = 10,
        kinds: list[str] | None = None,
    ) -> list[Place]:
        query = (query or "").strip()
        if not query or limit <= 0:
            return []
        q = SearchQuery(query)
        if not q.folded:
            return []
        manifest = self._manifest(zim)
        if manifest is None or manifest.is_empty:
            leaves, targeted = [normalize_prefix(query)], False  # legacy: no manifest
        else:
            leaves, targeted = manifest.plan(query)
        if not leaves:
            return []
        wanted = set(kinds) if kinds else None
        matching, exact = self._read(zim, leaves, q, wanted, limit, exact_early=limit == 1)
        if exact is not None:
            return [_place(exact)]  # type: ignore[list-item]
        # The viewer reads the whole prefixes again when the targeted leaves
        # give fewer than 5 results (mid-word hits), byte-budgeted here.
        if targeted and manifest is not None and len(rank(matching, q, 5)) < 5:
            whole, _ = manifest.plan(query, no_targeting=True)
            matching, _ = self._read(zim, whole, q, wanted, limit, budget=_WHOLE_PREFIX_FALLBACK_BYTES)
        places: list[Place] = []
        for i, _score in rank(matching, q, len(matching)):
            p = _place(matching[i])
            if p is not None:
                places.append(p)
                if len(places) >= limit:
                    break
        return places


__all__ = [
    "Geocoder",
    "Place",
    "SearchManifest",
    "SearchQuery",
    "fold",
    "forms_contain",
    "key_for",
    "normalize_prefix",
    "prefix_candidates",
    "rank",
    "sub_bucket_for",
    "text_score",
    "words",
]
