"""The management HTTP contract and a byte-preserving native inference relay."""

import contextlib
import hmac
import json
import logging
import select
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from urllib.parse import urlsplit

from managed_assets import Problem

LOG = logging.getLogger("exmekh.core.http")
MAX_REQUEST = 64 * 1024
CHUNK = 64 * 1024


class ManagedHTTP(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, core, token):
        super().__init__(address, Handler)
        self.core = core
        self.token = token

    def authorize_management(self, *, host, origin, authorization, peer):
        """Keep loopback convenient and require authentication for LAN management."""
        try:
            address = urlsplit(f"//{host}")
            if (
                address.netloc != host
                or address.path
                or address.query
                or address.fragment
                or address.username is not None
            ):
                raise ValueError("invalid management host")
            hostname = address.hostname
            host_ip = ip_address("127.0.0.1" if hostname == "localhost" else hostname)
            peer_ip = ip_address(peer)
            listening_ip = ip_address(self.server_address[0])
        except ValueError:
            raise Problem(
                "MANAGEMENT_ORIGIN", "Use the Core management address.", 403
            ) from None

        if origin is not None or not (
            host_ip.is_loopback
            or listening_ip.is_unspecified
            or host_ip == listening_ip
        ):
            raise Problem("MANAGEMENT_ORIGIN", "Use the Core management address.", 403)
        if not self.token and not (host_ip.is_loopback and peer_ip.is_loopback):
            raise Problem(
                "MANAGEMENT_AUTH",
                "Configure a Core management token for remote access.",
                401,
            )
        if self.token and not hmac.compare_digest(
            authorization.encode(), ("Bearer " + self.token).encode()
        ):
            raise Problem("MANAGEMENT_AUTH", "Provide the Core management token.", 401)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def do_GET(self):
        self.route()

    def do_POST(self):
        self.route()

    def do_DELETE(self):
        self.route()

    def do_OPTIONS(self):
        self.route()

    def json_response(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def body_length(self):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) > 1:
            raise Problem(
                "REQUEST_FRAMING", "Use a single Content-Length for request bodies."
            )
        length = lengths[0] if lengths else "0"
        if not length.isascii() or not length.isdecimal() or len(length) > 12:
            raise Problem("REQUEST_FRAMING", "Invalid Content-Length.")
        return int(length)

    def json_payload(self):
        length = self.body_length()
        if length > MAX_REQUEST:
            raise Problem(
                "PAYLOAD_TOO_LARGE", "The management payload is too large.", 413
            )
        if self.headers.get_content_type() != "application/json":
            raise Problem("MEDIA_TYPE", "Send an application/json payload.", 415)
        try:
            data = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError) as exc:
            raise Problem("JSON_INVALID", "Send a valid JSON object.") from exc
        if not isinstance(data, dict):
            raise Problem("JSON_INVALID", "Send a JSON object.")
        return data

    def route(self):
        self.close_connection = True
        try:
            path = urlsplit(self.path).path
            if self.command == "GET" and path in ("/", "/v1", "/v1/"):
                # Only expose readiness. Detailed status requires management access.
                self.json_response(
                    200,
                    {
                        "service": "ExMekh Core",
                        "chat_ready": self.server.core.is_chat_ready(),
                        "api_base": "/v1",
                        "models": "/v1/models",
                        "management_status": "/v1/manage/status",
                    },
                )
            elif path.startswith("/v1/manage/"):
                self.manage(path.removeprefix("/v1/manage/"))
            elif path.startswith("/v1/") and self.path.startswith("/"):
                self.proxy()
            else:
                raise Problem("NOT_FOUND", "Endpoint not found.", 404)
        except Problem as exc:
            with contextlib.suppress(OSError):
                self.json_response(
                    exc.status, {"error": {"code": exc.code, "message": str(exc)}}
                )
        except (OSError, ValueError):
            LOG.debug("HTTP request ended", exc_info=True)

    def manage(self, path):
        self.server.authorize_management(
            host=self.headers.get("Host", ""),
            origin=self.headers.get("Origin"),
            authorization=self.headers.get("Authorization", ""),
            peer=self.client_address[0],
        )
        core = self.server.core
        if self.command == "GET":
            if path == "status":
                self.json_response(200, core.status())
                return
            if path == "hardware":
                self.json_response(200, core.host())
                return
            if path == "checkpoints":
                self.json_response(200, core.checkpoint_storage())
                return
            if path == "catalog":
                self.json_response(
                    200, core.catalog(refresh=urlsplit(self.path).query == "refresh=1")
                )
                return
            if path == "jobs" or path.startswith("jobs/"):
                key = path.removeprefix("jobs/") if path != "jobs" else None
                self.json_response(200, core.get_jobs(key))
                return
        if self.command == "DELETE" and path.startswith("checkpoints/"):
            self.json_response(
                200, core.delete_checkpoint(path.removeprefix("checkpoints/"))
            )
            return
        if self.command == "POST":
            if path == "checkpoints/settings":
                self.json_response(
                    200, core.save_checkpoint_policy(self.json_payload())
                )
                return
            if path == "inference/stop":
                self.json_response(202, core.stop_inference())
                return
            if path == "plans":
                self.json_response(200, core.plan(self.json_payload()))
                return
            if path == "jobs":
                key = self.headers.get("Idempotency-Key")
                if key and len(key) > 128:
                    raise Problem(
                        "IDEMPOTENCY_INVALID", "The idempotency key is too long."
                    )
                self.json_response(202, core.submit(self.json_payload(), key))
                return
            if path.startswith("jobs/") and path.endswith("/actions"):
                key = path.split("/")[1]
                self.json_response(
                    200, core.action(key, self.json_payload().get("action"))
                )
                return
        raise Problem("NOT_FOUND", "Management endpoint not found.", 404)

    def proxy(self):
        length = self.body_length()
        processing = self.command == "POST"
        with self.server.core.open_inference(processing=processing) as worker:
            omit = {"connection", "proxy-connection", "keep-alive", "expect", "upgrade"}
            omit.update(
                part.strip().lower()
                for part in self.headers.get("Connection", "").split(",")
            )
            if omit & {"host", "content-length"}:
                raise Problem(
                    "REQUEST_FRAMING",
                    "Connection cannot remove Host or Content-Length.",
                )
            lines = [f"{self.command} {self.path} HTTP/1.1", "Connection: close"]
            lines.extend(
                f"{name}: {value}"
                for name, value in self.headers.raw_items()
                if name.lower() not in omit
            )
            worker.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin1"))
            while length:
                data = self.rfile.read(min(CHUNK, length))
                if not data:
                    return
                worker.sendall(data)
                length -= len(data)
            self.relay_response(worker, processing)

    def relay_response(self, worker, processing):
        # A write half-close cancels native work. Keep reading until native
        # closes its side so profile replacement waits for cancellation to finish.
        client = self.connection
        while not self.server.core.is_closing():
            sockets = [worker] if client is None else [worker, client]
            readable, _, _ = select.select(sockets, [], [], 0.5)
            if client in readable:
                client = None
            if worker in readable:
                data = worker.recv(CHUNK)
                if not data:
                    return
                if client is not None:
                    try:
                        client.sendall(data)
                    except OSError:
                        client = None
            if client is None and len(sockets) == 2:
                if not processing:
                    return
                with contextlib.suppress(OSError):
                    worker.shutdown(socket.SHUT_WR)
