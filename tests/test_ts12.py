import json
import os
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, build_opener, ProxyHandler

from ts12 import Algorithm, Problem, example
from ts12.api import MAX_TURNS
from ts12.server import serve, ROOT
from docs.build_spec import spec


@contextmanager
def running(server):
    with server:
        worker = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        worker.start()
        try:
            yield "http://127.0.0.1:%s" % server.server_port
        finally:
            server.shutdown()
            worker.join()


def http(url, data=None, media="application/json", headers=None):
    if data is not None and not isinstance(data, bytes):
        data = json.dumps(data).encode()
    req = Request(url, data=data, headers={"Content-Type":media, **(headers or {})})
    try:
        res = build_opener(ProxyHandler({})).open(req, timeout=4)
    except HTTPError as err:
        res = err
    with res:
        return res.code, json.load(res) if res.headers.get_content_type()=="application/json" else res.read()


class APITest(unittest.TestCase):
    def test_sample_record_and_review(self):
        service, ex = Algorithm(), example()
        a = service.analyze(**ex["analyze"])
        b = service.review(session_id=a["session_id"], **ex["review"])
        self.assertFalse(b["live"])
        self.assertEqual((a["example_stage"], b["example_stage"]), ("record", "review"))
        self.assertEqual((a["prediction"]["minutes"][2], b["prediction"]["minutes"][2]), (102, 85))
        self.assertEqual((a["prediction"]["refs"][2], b["prediction"]["refs"][2]), (2, 6))
        self.assertEqual(b["refinement"]["stop"], "no_hint")
        self.assertEqual(b["refinement"]["raw"], b["raw"])
        self.assertIsNone(b["audit"]["answer"])
        self.assertEqual(b["case"]["records"][:5], ex["analyze"]["records"])
        self.assertNotEqual(a["session_id"], b["session_id"])

    def test_invalid_model_output(self):
        with patch("ts12.api.local_generator", return_value=lambda _: '{"minutes":['):
            reply = Algorithm("local", model_dir="mock").analyze(**example()["analyze"])
        self.assertEqual(reply["raw"], '{"minutes":[')
        self.assertIsNone(reply["prediction"])
        self.assertIsNone(reply["audit"]["answer"])

    def test_accepts_user_input_only_on_live(self):
        a = Algorithm()
        with self.assertRaises(Problem) as e:
            a.analyze(subject="其他月份", records=["安保0分钟。"])
        self.assertEqual(e.exception.status, 409)

    def test_session_isolation(self):
        a, ex = Algorithm(), example()
        before = a.analyze(**ex["analyze"])
        before["case"]["records"].clear()
        with self.assertRaises(Problem):
            Algorithm().review(session_id=before["session_id"])
        after = a.review(session_id=before["session_id"], **ex["review"])
        self.assertEqual(len(after["case"]["records"]), 6)
        with patch("ts12.api.time.monotonic",return_value=10**16):
            with self.assertRaises(Problem) as e:
                a.review(session_id=before["session_id"])
        self.assertEqual(e.exception.status, 404)

    def test_malformed_inputs(self):
        a = Algorithm()
        for records in ([],[None],[" "],["x"]*33,["x"*513],"x"):
            with self.subTest(records=records):
                with self.assertRaises(Problem):
                    a.analyze(subject="航司",records=records)
        with self.assertRaises(Problem):
            a.analyze(subject=" ", records=["1"])

    def test_neutral_review_and_turn_limit(self):
        submitted = []
        def fake(messages):
            submitted.append(messages)
            return '{"minutes":[null,null,null,null,null],"refs":[null,null,null,null,null],"top":[]}'
        with patch("ts12.api.local_generator", return_value=fake):
            service = Algorithm("local", model_dir="mock")
        x = service.analyze(subject="例",records=["本期报表未提供任何延误分钟明细。"])
        for i in range(MAX_TURNS-1):
            x = service.review(session_id=x["session_id"])
        self.assertIn("独立核对",submitted[1][-1]["content"])
        self.assertEqual(submitted[1][-2]["content"],x["raw"])
        with self.assertRaises(Problem):
            service.review(session_id=x["session_id"])

    def test_contract_and_end_to_end(self):
        with running(serve(Algorithm(),0)) as url:
            self.assertEqual(http(url+"/openapi.json"),(200,spec))
            page = http(url+"/")[1]
            self.assertIn(b'id="modelMenu"',page)
            self.assertNotIn(b'id="mode"',page)
            self.assertNotIn(b'id="apiLinks"',page)
            self.assertIn(b"/v1/chat",page)
            self.assertIn(b'id="prompt"',page)
            sample = http(url+"/v1/chat/example")[1]
            code, error = http(url+"/v1/chat", {"message": sample["messages"][0]},
                               headers={"X-TS12-Profile": "stale"})
            self.assertEqual((code, error["error"]["code"]), (409, "service_changed"))
            history = []
            for n, message in enumerate(sample["messages"], 1):
                code, answer = http(url+"/v1/chat", dict(message=message, history=history))
                self.assertEqual((code, answer["turn"], answer["live"]), (200, n, False))
                history.append(dict(user=message, assistant=answer["reply"], raw=answer["raw"]))
            self.assertEqual(len(history), 2)
            self.assertFalse(http(url+"/health")[1]["live"])
            data = http(url+"/v1/example")[1]
            a = http(url+"/v1/analyze",data["analyze"])[1]
            code,b = http(url+"/v1/review",dict(session_id=a["session_id"],**data["review"]))
            self.assertEqual(code,200)
            self.assertEqual(b["prediction"]["minutes"], [117,12,85,0,1045])
            self.assertEqual(b["refinement"]["steps"][0]["feedback"], "No hint")
            self.assertEqual(b["turn"], 2)

    def test_http_errors(self):
        with running(serve(Algorithm(),0)) as url:
            for path,body,expected in [
                ("analyze",b"{",400), ("analyze",b'{"a":1,"a":2}',400),
                ("analyze",{"subject":"x","records":[]},422),
                ("review",{"session_id":"unknown"},404),
                ("review",{"session_id":"x","gold":[1]},422),
                ("analyze",{"subject":"x","records":["x"]},409),
                ("analyze",b"x"*131073,413),("missing",{},404)]:
                code,out = http(url+"/v1/"+path,body)
                self.assertEqual(code, expected)
                self.assertIn("code",out['error'])
            self.assertEqual(http(url+"/v1/analyze",{},"text/plain")[0],415)

    def test_windows_chat_profiles(self):
        with patch("ts12.api.local_generator", return_value=lambda messages: "本机回复"):
            local = Algorithm("local", model_dir="unused")
            with running(serve(local, 0)) as url:
                info, demo = http(url + "/health")[1]["profiles"]
                self.assertEqual((info["adapter"], demo["live"]), ("generator", False))
                key = json.dumps([info[k] for k in ("backend","model","adapter")], separators=(",",":"))
                real = {"X-TS12-Profile": quote(key)}
                code, reply = http(url + "/v1/chat", {"message": "测试"}, headers=real)
                self.assertEqual((code, reply["reply"], reply["live"]), (200, "本机回复", True))
                stale = {"X-TS12-Profile": quote(key.replace("generator","refiner"))}
                self.assertEqual(http(url + "/v1/chat", {"message": "测试"}, headers=stale)[0], 409)
                sample = http(url + "/v1/chat/example")[1]["messages"][0]
                key = json.dumps([demo[k] for k in ("backend","model","adapter")], separators=(",",":"))
                recorded = {"X-TS12-Profile": quote(key)}
                reply = http(url + "/v1/chat", {"message": sample}, headers=recorded)[1]
                self.assertFalse(reply["live"])
                structured = http(url + "/v1/analyze", example()["analyze"], headers=recorded)[1]
                self.assertEqual(structured["backend"], "local")

    def test_replay_does_not_call_the_active_model(self):
        with patch("ts12.api.local_generator") as generator:
            service=Algorithm("local", model_dir="unused")
            with running(serve(service,0)) as url:
                profiles=http(url+"/health")[1]["profiles"]
                self.assertEqual([p["backend"] for p in profiles], ["local","replay"])
                info=profiles[1]
                key=json.dumps([info["backend"],info["model"],info["adapter"]],separators=(",",":"))
                msg=http(url+"/v1/chat/example")[1]["messages"][0]
                code,reply=http(url+"/v1/chat", {"message":msg},headers={"X-TS12-Profile":quote(key)})
                self.assertEqual((code,reply["backend"],reply["live"]),(200,"replay",False))
                generator.return_value.assert_not_called()

    def test_local_standin_for_site_protocol(self):
        received = []
        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, body))
                text='{"minutes":[null,null,null,0,null],"refs":[null,null,null,1,null],"top":[]}'
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"choices":[{"message":{"content":text}}]}).encode())
            def log_message(self,*args):
                pass
        with patch.dict(os.environ, {"TS12_API_KEY":""}), running(ThreadingHTTPServer(("127.0.0.1",0),Stub)) as url:
            a=Algorithm("compatible",endpoint=url+"/v1/chat/completions",model="site-test")
            x=a.analyze(subject="月报",records=["安保0分钟。"])
            y=a.review(session_id=x["session_id"])
            self.assertEqual(received[0][0],"/v1/chat/completions")
            self.assertEqual(received[1][1]["messages"][-2]["content"], x["raw"])
            self.assertIsNone(y["adapter"])
            self.assertEqual(y["audit"]["answer"]["minutes"][3],0)
            self.assertNotIn("gold",received[0][1])

    def test_no_credentials_in_url(self):
        with self.assertRaises(ValueError):
            Algorithm("compatible",endpoint="http://user:pass@localhost/endpoint",model="site-test")


if __name__ == "__main__":
    unittest.main()
