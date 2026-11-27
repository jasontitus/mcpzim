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


@pytest.mark.parametrize("spelling", ["A/Aspirin", "/Aspirin", "New York City", "A/New York City"])
def test_get_article_tolerates_near_miss_paths(server, spelling):
    out = _call(server, "get_article", path=spelling)
    assert out["path"] in ("Aspirin", "New_York_City")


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
