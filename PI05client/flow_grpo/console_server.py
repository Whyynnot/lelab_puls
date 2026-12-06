"""Local operator console for supervised WSL RTC-GRPO rollouts."""
import argparse
import fcntl
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import operator_config
import secrets
import signal
import threading
from urllib.parse import urlsplit

from console_control import Console, Conflict, Runtime


def handler_for(console, web, port):
    token = secrets.token_urlsafe(32)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_data(self, status, data, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def send_json(self, status, data):
            self.send_data(
                status,
                json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def local(self):
            return self.headers.get("Host", "").lower() in hosts

        def do_GET(self):
            if not self.local():
                self.send_json(403, {"error": "本控制台仅接受本机访问"})
                return
            path = urlsplit(self.path).path
            try:
                if path == "/api/state":
                    self.send_json(200, {**console.view(), "token": token})
                    return
                elif path.startswith("/api/image/"):
                    parts = path.split("/")
                    if len(parts) != 5:
                        raise FileNotFoundError()
                    file = console.image(parts[3], parts[4])
                else:
                    file = (web / (path.lstrip("/") or "index.html")).resolve()
                    if not file.is_relative_to(web):
                        raise FileNotFoundError()
                if not file.is_file():
                    raise FileNotFoundError()
                self.send_data(
                    200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                )
            except (FileNotFoundError, IsADirectoryError):
                self.send_json(404, {"error": "资源尚未生成或不存在"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (
                not self.local()
                or origin != "http://" + self.headers["Host"]
                or not hmac.compare_digest(self.headers.get("X-Console-Token", ""), token)
            ):
                self.send_json(403, {"error": "本机控制令牌失效，请刷新页面"})
                return
            if urlsplit(self.path).path != "/api/action":
                self.send_json(404, {"error": "操作不存在"})
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                # A maximum-size schedule can contain 128 distinct 80-character layout names.
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 128 * 1024:
                    raise ValueError("需要 JSON 操作数据")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("无效的操作")
                self.send_json(200, {**console.action(payload), "token": token})
            except Conflict as exc:
                self.send_json(409, {"error": str(exc)})
            except (TypeError, ValueError) as exc:
                self.send_json(400, {"error": str(exc)})
            except OSError as exc:
                self.send_json(503, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17861)
    parser.add_argument("--url", default="http://127.0.0.1:17455")
    parser.add_argument("--runs", type=Path, default=operator_config.runs)
    parser.add_argument("--source", choices=("hardware", "synthetic"), default="hardware")
    parser.add_argument("--client-root", type=Path, default=operator_config.client)
    parser.add_argument("--web-root", type=Path, default=Path(__file__).resolve().parent / "console_web")
    args = parser.parse_args()
    args.runs.mkdir(exist_ok=True, parents=True)
    with (args.runs / "console.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        console = Console(args.runs, Runtime(args.url, args.client_root, args.source))
        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port), handler_for(console, args.web_root.resolve(), args.port)
        )
        done = threading.Event()

        def poll_health():
            while not done.is_set():
                with console.cv:
                    busy = console.s["stage"] in ("checking", "starting", "rolling", "stopping", "updating")
                if not busy:
                    try:
                        status = {**console.runtime.health(), "online": True}
                    except Exception as exc:
                        status = {"online": False, "error": str(exc)}
                    with console.cv:
                        console.health = status
                done.wait(10)

        def stop(*unused):
            done.set()
            console.shutdown()
            threading.Thread(target=server.shutdown, daemon=True).start()

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        threading.Thread(target=poll_health, daemon=True, name="sampler-health").start()
        print(f"RTC-GRPO console http://127.0.0.1:{args.port} ({args.source})", flush=True)
        try:
            server.serve_forever()
        finally:
            done.set()
            server.server_close()
            if console.pose_worker:
                console.pose_worker.join()


if __name__ == "__main__":
    main()
