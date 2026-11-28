"""End-to-end tests: build real ZIM files with libzim's writer and drive the
server's tools the way an MCP client would.

These exist because the pure-function tests can't see breakage at the seams —
a renamed libzim accessor or a FastMCP constructor quirk leaves every unit test
green while ``search`` returns nothing or LAN clients get ``421``.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("libzim.writer")

from libzim.writer import Creator, Hint, Item, StringProvider  # noqa: E402

from mcpzim import cli  # noqa: E402
from mcpzim.library import scan_paths  # noqa: E402
from mcpzim.routing import encode_graph_v2, haversine_m  # noqa: E402
from mcpzim.server import build_server  # noqa: E402


class _Item(Item):
    def __init__(self, path, title, content, mime="text/html", front=True):
        super().__init__()
        self._path, self._title, self._content, self._mime, self._front = path, title, content, mime, front

    def get_path(self):
        return self._path

    def get_title(self):
        return self._title

    def get_mimetype(self):
        return self._mime

    def get_contentprovider(self):
        return StringProvider(self._content)

    def get_hints(self):
        return {Hint.FRONT_ARTICLE: self._front}


def _metadata(creator, **values):
    base = {"Language": "eng", "Creator": "x", "Publisher": "t", "Date": "2026-01-01", "Description": "d"}
    base.update(values)
    for key, value in base.items():
        creator.add_metadata(key, value)


LONG_PARAGRAPHS = [f"Paragraph {i} " + "lorem ipsum dolor sit amet " * 20 for i in range(60)]


@pytest.fixture(scope="module")
def zim_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("zims")

    with Creator(str(root / "wikipedia_en_test.zim")).config_indexing(True, "eng") as c:
        c.set_mainpath("Main_Page")
        c.add_item(_Item("Main_Page", "Main Page", "<html><body><p>Welcome to the test wiki</p></body></html>"))
        c.add_item(
            _Item(
                "Aspirin",
                "Aspirin",
                "<html><body><div id='mw-content-text'><h1>Aspirin</h1>"
                "<p>Aspirin is a medication used to reduce pain, fever, or inflammation.</p></div></body></html>",
            )
        )
        c.add_item(_Item("Café", "Café", "<html><body><p>A café serves espresso.</p></body></html>"))
        c.add_item(_Item("New_York_City", "New York City", "<html><body><p>The most populous city.</p></body></html>"))
        c.add_item(
            _Item(
                "Long_article",
                "Long article",
                "<html><body>" + "".join(f"<p>{p}</p>" for p in LONG_PARAGRAPHS) + "</body></html>",
            )
        )
        c.add_item(_Item("data.bin", "data", "\x00\x01", mime="application/octet-stream", front=False))
        c.add_redirection("ASA", "ASA", "Aspirin", {Hint.FRONT_ARTICLE: True})
        _metadata(c, Name="wikipedia_en_test", Title="Test Wikipedia", Creator="Wikipedia", Tags="wikipedia")

    # 4-node square, ~1.1 km a side, centred near (0, 0):
    #   B(0, .01) -- C(.01, .01)      A->B->C "North Rd" @50, A->D->C "West Rd" @30
    #   A(0, 0)   -- D(.01, 0)
    nodes = [(0.0, 0.0), (0.0, 0.01), (0.01, 0.01), (0.01, 0.0)]
    side = haversine_m(0.0, 0.0, 0.0, 0.01)
    edges = [(0, 1, side, 50, 1), (1, 2, side, 50, 1), (0, 3, side, 30, 2), (3, 2, side, 30, 2)]
    graph = encode_graph_v2(nodes=nodes, edges=edges, names=["", "North Rd", "West Rd"])
    search = {
        "no": [
            {"n": "North Cafe", "t": "poi", "a": 0.0, "o": 0.0},
            {"n": "North End", "t": "place", "a": 0.01, "o": 0.01},
        ],
        "we": [{"n": "West Gate", "t": "poi", "a": 0.01, "o": 0.0}],
    }
    # The uppercase suffix is deliberate: archives copied off FAT/exFAT media
    # often arrive as ``*.ZIM`` and must still be discovered.
    with Creator(str(root / "streetzim_test.ZIM")) as c:
        c.set_mainpath("index.html")
        c.add_item(_Item("index.html", "Map", "<html><body>map</body></html>"))
        c.add_item(_Item("map-config.json", "cfg", "{}", mime="application/json", front=False))
        c.add_item(_Item("routing-data/graph.bin", "graph", graph, mime="application/octet-stream", front=False))
        c.add_item(
            _Item(
                "search-data/manifest.json",
                "manifest",
                json.dumps({"chunks": {k: len(v) for k, v in search.items()}}),
                mime="application/json",
                front=False,
            )
        )
        for prefix, records in search.items():
            c.add_item(
                _Item(f"search-data/{prefix}.json", prefix, json.dumps(records), mime="application/json", front=False)
            )
        _metadata(c, Name="streetzim_test", Title="Test streets", Tags="streetzim")

    # Not archives: must be skipped without failing the scan.
    (root / "._wikipedia_en_test.zim").write_bytes(b"\x00\x05\x16\x07")
    (root / "notes.txt").write_text("not a zim")
    return root


@pytest.fixture(scope="module")
def server(zim_dir):
    library = scan_paths([zim_dir])
    assert len(library) == 2
    return build_server(library)


def _call(server, name, **arguments):
    result = asyncio.run(server.call_tool(name, arguments))
    if isinstance(result, tuple):  # (content blocks, structured result)
        result = result[0]
    if isinstance(result, dict):
        return result
    return json.loads(result[0].text)


def _tool_names(server):
    return {t.name for t in asyncio.run(server.list_tools())}


def test_scan_finds_uppercase_suffix_and_skips_non_archives(zim_dir):
    library = scan_paths([zim_dir])
    assert sorted(z.path.name for z in library) == ["streetzim_test.ZIM", "wikipedia_en_test.zim"]
    assert {z.path.name: z.kind.value for z in library} == {
        "streetzim_test.ZIM": "streetzim",
        "wikipedia_en_test.zim": "wikipedia",
    }


def test_routing_tools_registered_only_with_routing_data(zim_dir, server):
    assert {"plan_driving_route", "geocode", "route_from_places"} <= _tool_names(server)
    wiki_only = build_server(scan_paths([zim_dir / "wikipedia_en_test.zim"]))
    assert _tool_names(wiki_only) == {"list_libraries", "search", "get_article", "get_main_page"}


def test_list_libraries(server):
    out = _call(server, "list_libraries")
    assert out["count"] == 2
    assert {"general_knowledge", "maps", "plan_route"} <= set(out["capabilities"])


def test_fulltext_search_returns_hits(server):
    out = _call(server, "search", query="aspirin")
    assert out["count"] == 1
    hit = out["hits"][0]
    assert (hit["zim"], hit["path"], hit["title"]) == ("wikipedia_en_test.zim", "Aspirin", "Aspirin")
    assert "medication" in hit["snippet"]


def test_search_non_ascii_and_kind_filter(server):
    assert [h["path"] for h in _call(server, "search", query="café")["hits"]] == ["Café"]
    assert _call(server, "search", query="aspirin", kind="streetzim")["count"] == 0
    assert _call(server, "search", query="aspirin", kind=" Wikipedia ")["count"] == 1


def test_search_degenerate_arguments(server):
    assert _call(server, "search", query="   ")["count"] == 0
    assert _call(server, "search", query="aspirin", limit=-5)["count"] == 1
    with pytest.raises(Exception, match="unknown kind"):
        _call(server, "search", query="aspirin", kind="bogus")


def test_get_article_and_redirect(server):
    direct = _call(server, "get_article", path="Aspirin")
    assert direct["title"] == "Aspirin"
    assert "reduce pain" in direct["text"]
    assert direct["truncated"] is False and "next_offset" not in direct
    assert _call(server, "get_article", path="ASA")["path"] == "Aspirin"


@pytest.mark.parametrize(
    "spelling, expected",
    [("A/Aspirin", "Aspirin"), ("/Aspirin", "Aspirin"),
     ("New York City", "New_York_City"), ("A/New York City", "New_York_City")],
)
def test_get_article_tolerates_near_miss_paths(server, spelling, expected):
    assert _call(server, "get_article", path=spelling)["path"] == expected


def test_get_article_zim_selection(server):
    assert _call(server, "get_article", path="Aspirin", zim="wikipedia_en_test.zim")["title"] == "Aspirin"
    assert _call(server, "get_article", path="Aspirin", zim="wikipedia_en_test")["title"] == "Aspirin"
    with pytest.raises(Exception, match="unknown zim 'nope.zim'"):
        _call(server, "get_article", path="Aspirin", zim="nope.zim")
    with pytest.raises(Exception, match="no entry for path='Nope'"):
        _call(server, "get_article", path="Nope")


def test_get_article_pages_long_text_without_losing_any(server):
    whole = _call(server, "get_article", path="Long_article", max_chars=0)
    assert whole["truncated"] is False
    assert whole["total_chars"] == len(whole["text"]) > 20_000

    first = _call(server, "get_article", path="Long_article")
    assert first["truncated"] is True
    assert len(first["text"]) <= 20_000
    assert first["text"].endswith("\n"), "a page should end on a paragraph break"

    pieces, offset = [], 0
    for _ in range(20):
        page = _call(server, "get_article", path="Long_article", max_chars=7_000, offset=offset)
        pieces.append(page["text"])
        if not page["truncated"]:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    else:
        pytest.fail("paging never terminated")
    assert "".join(pieces) == whole["text"]

    past_end = _call(server, "get_article", path="Long_article", offset=10**9)
    assert past_end["text"] == "" and past_end["truncated"] is False


def test_get_article_binary_entry_is_described_not_dumped(server):
    assert _call(server, "get_article", path="data.bin")["text"].startswith("[binary content: application/octet-stream")


def test_get_main_page(server):
    pages = _call(server, "get_main_page")["pages"]
    assert {p["zim"] for p in pages} == {"wikipedia_en_test.zim", "streetzim_test.ZIM"}
    assert "Welcome" in _call(server, "get_main_page", zim="wikipedia_en_test.zim")["text"]
    with pytest.raises(Exception, match="unknown zim"):
        _call(server, "get_main_page", zim="nope.zim")


def test_geocode(server):
    out = _call(server, "geocode", query="north")
    assert [r["name"] for r in out["results"]] == ["North End", "North Cafe"]
    assert [r["name"] for r in _call(server, "geocode", query="north", kinds=["poi"])["results"]] == ["North Cafe"]
    assert _call(server, "geocode", query="zz")["count"] == 0
    # A non-positive limit used to slice from the wrong end (limit=-1 silently
    # dropped the last match); it now means "at least one".
    assert _call(server, "geocode", query="north", limit=-1)["count"] == 1
    assert _call(server, "geocode", query="north", limit=0)["count"] == 1


def test_geocode_names_the_usable_zim_when_given_the_wrong_one(server):
    with pytest.raises(Exception, match=r"not a loaded streetzim.*streetzim_test\.ZIM"):
        _call(server, "geocode", query="north", zim="wikipedia_en_test.zim")


def test_plan_driving_route_prefers_the_faster_road(server):
    out = _call(server, "plan_driving_route", origin_lat=0, origin_lon=0, dest_lat=0.01, dest_lon=0.01)
    assert [r["name"] for r in out["roads"]] == ["North Rd"]
    assert out["distance_m"] == pytest.approx(2 * haversine_m(0, 0, 0, 0.01), abs=0.2)
    assert "polyline" not in out


@pytest.mark.parametrize(
    "bad",
    [
        {"origin_lat": 999, "origin_lon": 0},
        {"origin_lat": 0, "origin_lon": 181},
        {"dest_lat": -91, "dest_lon": 0},
    ],
)
def test_plan_driving_route_rejects_impossible_coordinates(server, bad):
    args = {"origin_lat": 0, "origin_lon": 0, "dest_lat": 0.01, "dest_lon": 0.01, **bad}
    with pytest.raises(Exception, match="not a valid latitude/longitude"):
        _call(server, "plan_driving_route", **args)


def test_route_from_places(server):
    out = _call(server, "route_from_places", origin="North Cafe", destination="West Gate")
    assert [r["name"] for r in out["roads"]] == ["West Rd"]
    assert out["origin_resolved"]["name"] == "North Cafe"
    with pytest.raises(Exception, match="could not locate destination 'Nowhere'"):
        _call(server, "route_from_places", origin="North Cafe", destination="Nowhere")


def test_plan_driving_route_refuses_endpoints_outside_the_map(server):
    # ~500 km from the only map: snapping to its nearest corner used to
    # return a confident 0-2 km "route".
    with pytest.raises(Exception, match=r"origin \(4\.5, 0(\.0)?\) is outside the area covered by streetzim_test\.ZIM"):
        _call(server, "plan_driving_route", origin_lat=4.5, origin_lon=0, dest_lat=0.01, dest_lon=0.01)
    with pytest.raises(Exception, match=r"destination .* is outside the area"):
        _call(server, "plan_driving_route", origin_lat=0, origin_lon=0, dest_lat=-4.5, dest_lon=0.01)


def _street_zim(path, *, name, origin, graph=None, chunked_graph=None, search=None, extra=()):
    """Write a small streetzim whose 4-node square sits at ``origin`` (lat, lon)."""
    lat0, lon0 = origin
    nodes = [(lat0, lon0), (lat0, lon0 + 0.01), (lat0 + 0.01, lon0 + 0.01), (lat0 + 0.01, lon0)]
    side = haversine_m(lat0, lon0, lat0, lon0 + 0.01)
    edges = [(0, 1, side, 50, 1), (1, 2, side, 50, 1), (0, 3, side, 30, 2), (3, 2, side, 30, 2)]
    blob = encode_graph_v2(nodes=nodes, edges=edges, names=["", "North Rd", "West Rd"])
    with Creator(str(path)) as c:
        c.set_mainpath("index.html")
        c.add_item(_Item("index.html", "Map", "<html><body>map</body></html>"))
        c.add_item(_Item("map-config.json", "cfg", "{}", mime="application/json", front=False))
        if graph == "bin":
            c.add_item(_Item("routing-data/graph.bin", "graph", blob, mime="application/octet-stream", front=False))
        if chunked_graph:
            import hashlib

            size = -(-len(blob) // 3)
            parts = [blob[i * size : (i + 1) * size] for i in range(3)]
            manifest = {
                "schema": 1,
                "total_bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
                "chunks": [{"path": f"graph-chunk-{i:04d}.bin", "bytes": len(p)} for i, p in enumerate(parts)],
            }
            for i, part in enumerate(parts):
                c.add_item(
                    _Item(f"routing-data/graph-chunk-{i:04d}.bin", f"chunk {i}", part,
                          mime="application/octet-stream", front=False)
                )
            c.add_item(
                _Item("routing-data/graph-chunk-manifest.json", "manifest", json.dumps(manifest),
                      mime="application/json", front=False)
            )
        for entry_path, content in extra:
            c.add_item(_Item(entry_path, entry_path, content, mime="application/json", front=False))
        search = search or {}
        c.add_item(
            _Item("search-data/manifest.json", "manifest", json.dumps({"chunks": {k: len(v) for k, v in search.items()}}),
                  mime="application/json", front=False)
        )
        for prefix, records in search.items():
            c.add_item(_Item(f"search-data/{prefix}.json", prefix, json.dumps(records), mime="application/json",
                             front=False))
        _metadata(c, Name=name, Title=name, Tags="streetzim")


@pytest.fixture(scope="module")
def two_maps(tmp_path_factory):
    """Two routable maps far apart (scan order: a_north first, b_south second),
    plus a graph.json-only streetzim that must not count as routable."""
    root = tmp_path_factory.mktemp("maps")
    _street_zim(
        root / "a_north.zim", name="a_north", origin=(10.0, 10.0), graph="bin",
        search={"no": [{"n": "North Gate", "t": "poi", "a": 10.0, "o": 10.0}],
                "pa": [{"n": "Park North", "t": "poi", "a": 10.01, "o": 10.01}]},
    )
    # The southern map ships its graph CHUNKED (continent-scale layout).
    _street_zim(
        root / "b_south.zim", name="b_south", origin=(-10.0, -10.0), chunked_graph=True,
        search={"so": [{"n": "South Gate", "t": "poi", "a": -10.0, "o": -10.0}],
                "pa": [{"n": "Park South", "t": "poi", "a": -9.99, "o": -9.99}]},
    )
    _street_zim(
        root / "c_legacy.zim", name="c_legacy", origin=(30.0, 30.0),
        extra=[("routing-data/graph.json", "{}")],
    )
    return root


def test_only_graph_bin_or_chunked_graphs_count_as_routable(two_maps):
    library = scan_paths([two_maps])
    by_name = {z.path.name: z for z in library}
    assert {n: z.kind.value for n, z in by_name.items()} == {
        "a_north.zim": "streetzim", "b_south.zim": "streetzim", "c_legacy.zim": "streetzim",
    }
    assert [z.path.name for z in library.streetzims] == ["a_north.zim", "b_south.zim"]
    legacy_only = build_server(scan_paths([two_maps / "c_legacy.zim"]))
    assert "plan_driving_route" not in _tool_names(legacy_only)


def test_plan_driving_route_picks_the_map_that_covers_the_endpoints(two_maps):
    server = build_server(scan_paths([two_maps]))
    north = _call(server, "plan_driving_route", origin_lat=10, origin_lon=10, dest_lat=10.01, dest_lon=10.01)
    assert north["zim"] == "a_north.zim"
    # Not in the first map scanned: must fall through to the second (whose
    # graph is the chunked layout) instead of snapping onto a_north.
    south = _call(server, "plan_driving_route", origin_lat=-10, origin_lon=-10, dest_lat=-9.99, dest_lon=-9.99)
    assert south["zim"] == "b_south.zim"
    assert [r["name"] for r in south["roads"]] == ["North Rd"]
    assert south["distance_m"] == pytest.approx(2 * haversine_m(-10, -10, -10, -9.99), rel=1e-3)
    # An explicit zim is honoured even when another map would have fit.
    with pytest.raises(Exception, match="outside the area covered by a_north.zim"):
        _call(server, "plan_driving_route", origin_lat=-10, origin_lon=-10, dest_lat=-9.99, dest_lon=-9.99,
              zim="a_north.zim")
    # One endpoint per map: no single map covers both.
    with pytest.raises(Exception, match="no loaded streetzim covers both endpoints"):
        _call(server, "plan_driving_route", origin_lat=10, origin_lon=10, dest_lat=-10, dest_lon=-10)
    with pytest.raises(Exception, match="not a loaded streetzim ZIM with routing data"):
        _call(server, "plan_driving_route", origin_lat=30, origin_lon=30, dest_lat=30.01, dest_lon=30.01,
              zim="c_legacy.zim")


def test_route_from_places_and_geocode_search_every_map(two_maps):
    server = build_server(scan_paths([two_maps]))
    out = _call(server, "route_from_places", origin="South Gate", destination="Park South")
    assert out["zim"] == "b_south.zim"
    assert out["origin_resolved"]["name"] == "South Gate"
    # "Park" resolves in both maps; the first map that resolves BOTH places wins.
    north = _call(server, "route_from_places", origin="North Gate", destination="Park")
    assert north["zim"] == "a_north.zim"
    with pytest.raises(Exception, match="no single loaded map contains both"):
        _call(server, "route_from_places", origin="North Gate", destination="South Gate")
    with pytest.raises(Exception, match="could not locate origin 'Atlantis'"):
        _call(server, "route_from_places", origin="Atlantis", destination="South Gate")

    geo = _call(server, "geocode", query="south gate")
    assert (geo["zim"], [r["name"] for r in geo["results"]]) == ("b_south.zim", ["South Gate"])
    assert _call(server, "geocode", query="atlantis")["count"] == 0


def test_http_server_built_for_lan_accepts_non_loopback_host_header():
    # FastMCP pins the allowed Host header to loopback names when constructed
    # with its default host; binding 0.0.0.0 must not inherit that allow-list.
    lan = build_server(scan_paths([]), host="0.0.0.0", port=8765)
    assert (lan.settings.host, lan.settings.port) == ("0.0.0.0", 8765)
    security = lan.settings.transport_security
    assert security is None or not security.enable_dns_rebinding_protection

    local = build_server(scan_paths([]), host="127.0.0.1", port=8765)
    security = local.settings.transport_security
    if security is not None:  # older mcp releases have no such setting
        assert security.enable_dns_rebinding_protection


def test_cli_rejects_unknown_log_level(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--log-level", "bogus"])
    assert exc.value.code == 2
    assert "invalid log level 'bogus'" in capsys.readouterr().err


def test_http_transport_answers_a_one_shot_tool_call(zim_dir):
    # A plain POST — no initialize handshake, no SSE Accept header — is what
    # simple HTTP clients (mobile/android/README.md, curl) send. FastMCP's
    # defaults answered 406 and then 400 "Missing session ID".
    from starlette.testclient import TestClient

    server = build_server(scan_paths([zim_dir]), host="127.0.0.1", port=8765)
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search", "arguments": {"query": "aspirin"}},
    }
    with TestClient(server.streamable_http_app()) as client:
        resp = client.post(
            "/mcp",
            json=body,
            headers={"Accept": "application/json", "Host": "127.0.0.1:8765"},
        )
    assert resp.status_code == 200, resp.text
    payload = json.loads(resp.json()["result"]["content"][0]["text"])
    assert [h["path"] for h in payload["hits"]] == ["Aspirin"]


def test_border_trip_uses_the_map_that_contains_it(tmp_path):
    # A small city map is scanned first; its roads come within ~22 km of a
    # trip that lies entirely inside the second (country) map. Accepting the
    # first map within the 25 km tolerance routed the trip on the city map's
    # edge roads: a short, confident, wrong route.
    _street_zim(tmp_path / "a_city.zim", name="a_city", origin=(0.0, 0.0), graph="bin")
    _street_zim(tmp_path / "b_country.zim", name="b_country", origin=(0.15, 0.15), graph="bin")
    server = build_server(scan_paths([tmp_path]))
    out = _call(server, "plan_driving_route", origin_lat=0.15, origin_lon=0.15, dest_lat=0.16, dest_lon=0.16)
    assert out["zim"] == "b_country.zim"
    # A trip only the city map reaches (within tolerance) still routes there.
    near_city = _call(server, "plan_driving_route", origin_lat=0.0, origin_lon=0.0, dest_lat=0.01, dest_lon=0.01)
    assert near_city["zim"] == "a_city.zim"


def test_scan_survives_entries_it_cannot_stat(zim_dir, monkeypatch):
    # Python 3.12+ re-raises EACCES/EIO from Path.is_file()/is_dir(); one
    # unreadable entry used to abort the whole startup scan.
    import pathlib as _pathlib

    real_is_file = _pathlib.Path.is_file

    def flaky_is_file(self, *args, **kwargs):
        if self.name == "wikipedia_en_test.zim":
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_file(self, *args, **kwargs)

    monkeypatch.setattr(_pathlib.Path, "is_file", flaky_is_file)
    library = scan_paths([zim_dir])
    assert [z.path.name for z in library] == ["streetzim_test.ZIM"]
