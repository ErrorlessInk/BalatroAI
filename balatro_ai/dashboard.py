"""Serve live training metrics and local trainer controls over loopback HTTP."""

import argparse
import json
import math
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.parse import parse_qs, urlsplit


LOOPBACK = "127.0.0.1"
INDEX = Path(__file__).with_name("static") / "index.html"
MAX_SNAPSHOT_BYTES = 512 * 1024
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_CONTROL_BYTES = 4096
HEARTBEAT_STALE_SECONDS = 45
COMMANDS = {"pause", "resume", "stop"}


class DashboardError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _decode_object(raw):
    def finite_float(text):
        value = float(text)
        return value if math.isfinite(value) else None

    value = json.loads(raw, parse_constant=lambda _: None, parse_float=finite_float)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _read_snapshot(run, name, errors):
    path = run / name
    try:
        if path.is_symlink():
            raise ValueError("symlinks are not supported")
        with path.open("rb") as stream:
            content = stream.read(MAX_SNAPSHOT_BYTES + 1)
        if len(content) > MAX_SNAPSHOT_BYTES:
            raise ValueError("snapshot exceeds the size limit")
        return _decode_object(content)
    except FileNotFoundError:
        return None
    except (ValueError, OSError, RecursionError):
        errors.append(name)
        return None


def _read_log(run, name, limit, errors):
    path = run / name
    try:
        if path.is_symlink():
            raise ValueError("symlinks are not supported")
        with path.open("rb") as stream:
            start = max(0, stream.seek(0, os.SEEK_END) - MAX_LOG_BYTES)
            partial = False
            if start:
                stream.seek(start - 1)
                partial = stream.read(1) != b"\n"
            stream.seek(start)
            lines = stream.read(MAX_LOG_BYTES).split(b"\n")
    except FileNotFoundError:
        return []
    except (ValueError, OSError):
        errors.append(name)
        return []

    # The first line may start halfway through a record, and the last may
    # not yet have been completely written by the trainer.
    rows = []
    for line in lines[int(partial):-1][-limit:]:
        if not line.strip():
            continue
        try:
            rows.append(_decode_object(line))
        except (ValueError, RecursionError):
            if name not in errors:
                errors.append(name)
    return rows


def _heartbeat(latest, errors):
    state = latest.get("status")
    timestamp = latest.get("timestamp")
    age = None
    if type(timestamp) in (int, float) and 0 <= timestamp < 1e12:
        age = round(max(0, time.time() - timestamp), 1)
    if "latest.json" in errors or state == "error":
        state = "error"
    elif state in ("stopped", "completed"):
        state = "ended"
    elif age is None:
        state = "waiting"
    elif age > HEARTBEAT_STALE_SECONDS:
        state = "stale"
    else:
        state = "live"
    return {"state": state, "age_seconds": age}


def _resolve_run(root, name):
    if (
        not isinstance(name, str) or not name or len(name) > 120
        or name in {".", ".."} or any(char in name for char in '/\\:\x00')
    ):
        raise DashboardError(HTTPStatus.BAD_REQUEST, "无效的训练任务名称。")
    path = root / name
    if path.is_symlink() or path.resolve().parent != root or not path.is_dir():
        raise DashboardError(HTTPStatus.NOT_FOUND, "找不到这个训练任务。")
    return path


def _read_run(run):
    errors = []
    latest = _read_snapshot(run, "latest.json", errors) or {}
    evaluations = _read_log(run, "evaluations.jsonl", 120, errors)
    if not evaluations:
        evaluation = _read_snapshot(run, "evaluation.json", errors) or latest.get("evaluation")
        if isinstance(evaluation, dict) and evaluation:
            evaluations = [evaluation]
    return {
        "run": run.name,
        "latest": latest,
        "metrics": _read_log(run, "metrics.jsonl", 180, errors),
        "evaluations": evaluations,
        "public_view": _read_snapshot(run, "public_view.json", errors),
        "control": _read_snapshot(run, "control.json", errors),
        "heartbeat": _heartbeat(latest, errors),
        "errors": errors,
    }


def _list_runs(root):
    rows = []
    for path in root.iterdir():
        if path.name.startswith(".") or path.is_symlink() or path.resolve().parent != root or not path.is_dir():
            continue
        latest = _read_snapshot(path, "latest.json", []) or {}
        timestamp = latest.get("timestamp")
        if type(timestamp) not in (int, float) or not 0 <= timestamp < 1e12:
            timestamp = None
        rows.append({"id": path.name, "status": latest.get("status"), "timestamp": timestamp})
    rows.sort(key=lambda row: (row["timestamp"] or 0, row["id"]), reverse=True)
    return rows


def _write_command(run, command):
    path = run / "control.json"
    if path.is_symlink():
        raise DashboardError(HTTPStatus.CONFLICT, "控制文件不能是符号链接。")
    message = {"command": command, "requested_at": time.time()}
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=run, prefix=".control-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(message, stream, allow_nan=False)
            stream.write("\n")
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return message


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, runs, port):
        self.runs = runs.resolve()
        self.runs.mkdir(parents=True, exist_ok=True)
        super().__init__((LOOPBACK, port), DashboardHandler)

    @property
    def hosts(self):
        return {f"{LOOPBACK}:{self.server_port}", f"localhost:{self.server_port}"}


class DashboardHandler(BaseHTTPRequestHandler):
    timeout = 5

    def _answer(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, value):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._answer(code, body, "application/json; charset=utf-8")

    def _check_host(self):
        if self.headers.get("Host") not in self.server.hosts:
            raise DashboardError(HTTPStatus.FORBIDDEN, "此面板仅接受本机请求。")

    def do_GET(self):
        try:
            self._check_host()
            route = urlsplit(self.path)
            if route.path == "/":
                self._answer(HTTPStatus.OK, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif route.path == "/api/runs":
                self._json(HTTPStatus.OK, {"runs": _list_runs(self.server.runs)})
            elif route.path == "/api/run":
                name = parse_qs(route.query).get("run", [None])[0]
                run = _resolve_run(self.server.runs, name)
                self._json(HTTPStatus.OK, _read_run(run))
            else:
                raise DashboardError(HTTPStatus.NOT_FOUND, "找不到这个页面。")
        except DashboardError as error:
            self._json(error.status, {"error": str(error)})
        except (OSError, ValueError):
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "无法读取面板数据。"})

    def do_POST(self):
        try:
            self._check_host()
            if self.path != "/api/control":
                raise DashboardError(HTTPStatus.NOT_FOUND, "找不到这个页面。")
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers['Host']}":
                raise DashboardError(HTTPStatus.FORBIDDEN, "未经授权的控制请求来源。")
            if self.headers.get_content_type() != "application/json":
                raise DashboardError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "控制请求必须使用 JSON。")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_CONTROL_BYTES:
                    raise ValueError("invalid body size")
                request = _decode_object(self.rfile.read(length))
            except (ValueError, RecursionError) as error:
                raise DashboardError(HTTPStatus.BAD_REQUEST, "控制请求内容无效。") from error
            command = request.get("command")
            if not isinstance(command, str) or command not in COMMANDS:
                raise DashboardError(HTTPStatus.BAD_REQUEST, "无法识别的控制命令。")
            run = _resolve_run(self.server.runs, request.get("run"))
            # A mirrored run (experiments/panel_mirror.py) is a copy; its trainer runs elsewhere.
            if (_read_snapshot(run, "latest.json", []) or {}).get("read_only_mirror"):
                raise DashboardError(HTTPStatus.CONFLICT, "这是只读镜像，不能在这里控制训练。")
            self._json(HTTPStatus.OK, {"control": _write_command(run, command)})
        except DashboardError as error:
            self._json(error.status, {"error": str(error)})
        except OSError:
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "无法写入训练控制文件。"})

    def log_message(self, format, *args):
        # Metric polling should not flood the trainer's terminal.
        return


def make_server(runs, port=8765):
    return DashboardServer(Path(runs), port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(args.runs, args.port) as server:
        print(f"BalatroAI dashboard: http://{LOOPBACK}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
