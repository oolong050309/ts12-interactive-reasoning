"""Exercise both HTTP endpoints on loopback, then release the model and network port."""
import argparse
import json
import sys
from pathlib import Path
from threading import Thread
from urllib.request import build_opener, ProxyHandler, Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ts12 import Algorithm, example
from ts12.server import serve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, help="Specify local 7B weights for real inference")
    p.add_argument("--adapter", choices=("round-2", "sft"), default="round-2")
    a = p.parse_args()
    backend = "local" if a.model_dir else "replay"
    service = Algorithm(backend, model_dir=a.model_dir, adapter=a.adapter)
    with serve(service, 0) as httpd:
        host = "http://127.0.0.1:%d" % httpd.server_port
        opener = build_opener(ProxyHandler({}))

        def call(path, obj=None):
            body = None if obj is None else json.dumps(obj, ensure_ascii=False).encode()
            req = Request(host + path, data=body, headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=300) as response:
                return json.load(response)

        worker = Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            data = call("/v1/example")
            assert data == example() and call("/health")["backend"] == backend
            first = call("/v1/analyze", data["analyze"])
            second = call("/v1/review", dict(session_id=first["session_id"], **data["review"]))
            assert first["turn"] == 1 and second["turn"] == 2
            assert first["session_id"] != second["session_id"]
            assert len(second["case"]["records"]) == 6
            for reply in (first, second):
                assert reply["backend"] == backend and reply["live"] == bool(a.model_dir)
                print(json.dumps({k: reply[k] for k in ("backend", "adapter", "turn", "raw", "audit")},
                                 ensure_ascii=False), flush=True)
            print("PASS: two HTTP turns")
        finally:
            httpd.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
