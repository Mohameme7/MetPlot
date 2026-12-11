import concurrent.futures
import threading
import time
import urllib.parse
import httpx
from MetPlot.Downloader.RequestHandler import RequestClient
from multiprocessing import Queue


_COOLDOWN_LOCK = threading.Lock()
_HOST_COOLDOWN_UNTIL: dict[str, float] = {}


def _extract_host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc.lower()


def _wait_for_host_cooldown(host: str, cancel_event=None) -> None:
    if not host:
        return
    with _COOLDOWN_LOCK:
        until = _HOST_COOLDOWN_UNTIL.get(host, 0.0)
    wait = until - time.monotonic()
    if wait > 0 and (cancel_event is None or not cancel_event.is_set()):
        time.sleep(wait)


def _set_host_cooldown(host: str, delay_s: float) -> None:
    if not host or delay_s <= 0:
        return
    target = time.monotonic() + delay_s
    with _COOLDOWN_LOCK:
        prev = _HOST_COOLDOWN_UNTIL.get(host, 0.0)
        if target > prev:
            _HOST_COOLDOWN_UNTIL[host] = target


def _parse_retry_after(req) -> float | None:
    resp = getattr(req, "response_handler", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _is_rate_limited(req) -> bool:
    if req.status_code in (302, 429, 503):
        return True
    resp = getattr(req, "response_handler", None)
    history = getattr(resp, "history", None) or []
    had_302 = any(getattr(h, "status_code", None) == 302 for h in history)
    if had_302 and isinstance(req.response_text, (bytes, bytearray)):
        head = req.response_text[:256].lstrip().lower()
        if head.startswith(b"<html") or head.startswith(b"<!doctype") or b"rate limit" in head:
            return True
    return False


class Downloader(RequestClient):
    MAX_WORKERS = 8
    MAX_RETRIES = 3
    RATE_LIMIT_RETRIES = 5

    def __init__(self, links: list, queue: Queue = None, cancel_event=None, stats_callback=None):
        super().__init__()
        self.links = links
        self.queue = queue
        self.cancel_event = cancel_event
        self.stats_callback = stats_callback

    def retrieve_data(self, item) -> bytes:
        if self.cancel_event is not None and self.cancel_event.is_set():
            return b""
        if isinstance(item, tuple):
            url, headers = item
        else:
            url, headers = item, None

        host = _extract_host(url)
        rate_limit_hits = 0
        net_errors = 0

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                return b""
            _wait_for_host_cooldown(host, self.cancel_event)
            try:
                kwargs = {"url": url, "follow_redirects": True}
                if headers:
                    kwargs["headers"] = headers
                req = self.SendRequest('get', **kwargs)
                if _is_rate_limited(req):
                    rate_limit_hits += 1
                    if rate_limit_hits >= self.RATE_LIMIT_RETRIES or (
                        self.cancel_event is not None and self.cancel_event.is_set()
                    ):
                        break
                    retry_after = _parse_retry_after(req)
                    delay = min(60.0, retry_after if retry_after is not None else 5.0 * (2 ** (rate_limit_hits - 1)))
                    _set_host_cooldown(host, delay)
                    time.sleep(delay)
                    continue
                if req.success:
                    if self.stats_callback is not None:
                        try:
                            self.stats_callback(len(req.response_text))
                        except Exception:
                            pass
                    if self.queue:
                        self.queue.put_nowait('.')
                    return req.response_text
                break
            except (httpx.RemoteProtocolError, httpx.ConnectError,
                    httpx.ReadTimeout, httpx.ReadError):
                net_errors += 1
                if net_errors >= self.MAX_RETRIES or (self.cancel_event is not None and self.cancel_event.is_set()):
                    break
                time.sleep(2 ** (net_errors - 1))

        if self.queue:
            self.queue.put_nowait('.')
        return b""

    def submit_downloads(self):
        """Submit all links to download the data."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            return list(executor.map(self.retrieve_data, self.links))