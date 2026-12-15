"""Small loopback-only TS12 JSON service. Run with python -m ts12.server."""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .api import Algorithm, Problem, example, invalid_constant, unique_object
from .chat import chat_example

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 131072


def profile_key(service):
    return json.dumps([service.backend, service.model, service.adapter],
                      ensure_ascii=False, separators=(",", ":"))


def dispatch(algorithm, path, body):
    if path == "/v1/chat":
        required, optional, action = {"message"}, {"history", "human_only"}, algorithm.chat
    elif path == "/v1/analyze":
        required, optional, action = {"subject", "records"}, set(), algorithm.analyze
    elif path == "/v1/review":
        required, optional, action = {"session_id"}, {"feedback", "add", "human_only"}, algorithm.review
    else:
        raise Problem(404, "not_found", "没有这个接口")
    if (not isinstance(body, dict) or not required.issubset(body)
            or set(body) - required - optional or any(v is None for v in body.values())):
        raise Problem(422, "invalid_input", "请核对必填字段、未知字段和空值")
    return action(**body)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *args):
        # No request paths, input materials, session handles or credentials on stdout.
        pass

    def send_data(self, payload, status=200, content_type="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(
            payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            profiles = [service.health() for service in self.server.chat_services.values()]
            self.send_data(dict(self.server.algorithm.health(), profiles=profiles))
        elif path == "/v1/example":
            self.send_data(example())
        elif path == "/v1/chat/example":
            self.send_data(chat_example())
        elif path == "/":
            self.send_data((ROOT/"docs/console.html").read_bytes(), content_type="text/html")
        elif path == "/openapi.json":
            self.send_data((ROOT/"docs/openapi.json").read_bytes())
        else:
            self.send_data({"error": {"code": "not_found", "message": "没有这个接口"}}, 404)

    def do_POST(self):
        try:
            if self.headers.get_content_type() != "application/json":
                raise Problem(415, "invalid_media", "请使用 application/json")
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                raise Problem(400, "invalid_length", "需要唯一的 Content-Length")
            try:
                size = int(self.headers["Content-Length"])
            except ValueError:
                raise Problem(400, "invalid_length", "无效的 Content-Length") from None
            if not 0 < size <= MAX_BYTES:
                raise Problem(413, "body_size", "请求应在 1 到 131072 字节内")
            try:
                body = json.loads(self.rfile.read(size).decode("utf-8-sig"),
                                  object_pairs_hook=unique_object, parse_constant=invalid_constant)
            except (ValueError, RecursionError):
                raise Problem(400, "invalid_json", "需要合法的 UTF-8 JSON，字段不可重复") from None
            path = urlsplit(self.path).path
            algorithm = self.server.algorithm
            # Route only to an exact, server-configured profile. Never fall back
            # to another model for a transcript after a service restart.
            profile = self.headers.get("X-TS12-Profile")
            if path == "/v1/chat" and profile is not None:
                algorithm = self.server.chat_services.get(unquote(profile))
                if algorithm is None:
                    raise Problem(409, "service_changed", "服务配置已变化，请刷新页面")
            result = dispatch(algorithm, path, body)
        except Problem as err:
            self.send_data({"error": {"code": err.code, "message": str(err)}}, err.status)
        except Exception:
            self.send_data({"error": {"code": "inference_failed", "message": "推理失败，请检查模型和资源"}}, 500)
        else:
            self.send_data(result)


def serve(algorithm, port=8765, *, chat_services=()):
    # The existing structured APIs and clients without a profile keep the default.
    choices = {profile_key(algorithm): algorithm}
    if algorithm.backend != "replay":
        replay = Algorithm("replay")
        choices[profile_key(replay)] = replay
    for other in chat_services:
        key = profile_key(other)
        if key in choices:
            raise ValueError("重复的对话模型")
        choices[key] = other
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.algorithm = algorithm
    server.chat_services = choices
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["replay", "local", "compatible", "refiner"], default="replay")
    p.add_argument("--refiner-dir", type=Path, default=Path("repro/refiner"))
    p.add_argument("--max-revisions", type=int, choices=range(6), default=1)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--adapter", choices=["sft", "round-2"], default="round-2")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    service = Algorithm(args.backend, model_dir=args.model_dir, adapter=args.adapter,
                        refiner_dir=args.refiner_dir, max_revisions=args.max_revisions,
                        endpoint=os.getenv("TS12_ENDPOINT"), model=os.getenv("TS12_MODEL"))
    with serve(service, args.port) as httpd:
        print("http://127.0.0.1:%d/" % httpd.server_port, service.health(), flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
