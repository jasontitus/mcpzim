#!/usr/bin/env python3
"""Hermetic test: two fake OpenAI-compatible servers, one with server timings
(mlx-serve/llama-server shape) and one without. Run: python3 test_engine_ab.py"""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_ab  # noqa: E402


def make_server(text_chunks, timings):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for t in text_chunks:
                self.wfile.write(f"data: {json.dumps({'choices': [{'text': t, 'finish_reason': None}]})}\n\n".encode())
            fin = {"choices": [{"text": "", "finish_reason": "stop"}]}
            if timings:
                fin["timings"] = timings
            self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode())
            usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": len(text_chunks),
                                              "prompt_tokens_details": {"cached_tokens": 4}}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


class EngineABTest(unittest.TestCase):
    def test_same_prompts_reach_every_engine_and_server_clock_wins(self):
        timings = {"prompt_n": 10, "cached_n": 4, "prompt_per_second": 500.0,
                   "predicted_n": 3, "predicted_per_second": 42.0}
        a, seen_a = make_server(["Hel", "lo", "!"], timings)
        b, seen_b = make_server(["Hel", "lo", "?"], None)
        with tempfile.TemporaryDirectory() as d:
            for i, p in enumerate(["<|im_start|>user\nhi<|im_end|>\n", "<|im_start|>user\nyo<|im_end|>\n"]):
                with open(os.path.join(d, f"invocation-{i:06d}.json"), "w") as f:
                    json.dump({"modelID": "x", "runtime": "y", "prompt": p}, f)
            table = engine_ab.main([
                "--engine", f"mlxserve=http://127.0.0.1:{a.server_port},model=org/m",
                "--engine", f"other=http://127.0.0.1:{b.server_port}",
                "--prompts", d, "--reps", "2", "--max-tokens", "8"])
        a.shutdown(); b.shutdown(); a.server_close(); b.server_close()
        self.assertEqual(sorted(x["prompt"] for x in seen_a), sorted(x["prompt"] for x in seen_b))
        self.assertEqual(len(seen_a), 4)
        self.assertEqual(seen_a[0]["model"], "org/m")
        self.assertNotIn("model", seen_b[0])
        rows = {line.split("|")[1].strip(): line for line in table.splitlines()[2:]}
        self.assertIn("| 42.0 |", rows["mlxserve"])
        self.assertIn("| server |", rows["mlxserve"])
        self.assertIn("| client |", rows["other"])
        self.assertIn("| 16/40 |", rows["other"])  # usage-only cached count
        self.assertIn("| 0/4 |", rows["other"])     # different text than the first engine

    def test_llama_server_cache_count_is_read_from_cache_n(self):
        srv, _ = make_server(["a", "b"], {"prompt_n": 7, "cache_n": 3, "predicted_n": 2,
                                          "predicted_per_second": 9.0})
        eng = engine_ab.parse_engine(f"llama=http://127.0.0.1:{srv.server_port}")
        args = engine_ab.argparse.Namespace(max_tokens=4, temperature=0.0, top_k=20, top_p=0.95,
                                            stop=["<|im_end|>"], timeout=10)
        r = engine_ab.run_one(eng, "p", args)
        srv.shutdown(); srv.server_close()
        self.assertEqual((r["cached"], r["prompt_tokens"]), (3, 10))

    def test_jsonl_prompts(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write('{"id": "a", "prompt": "p1"}\n\n{"prompt": "p2"}\n')
        try:
            self.assertEqual(engine_ab.load_prompts(f.name), [("a", "p1"), ("2", "p2")])
        finally:
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
