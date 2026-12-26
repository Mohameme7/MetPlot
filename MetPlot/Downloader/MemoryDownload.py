import bz2
import concurrent.futures
import os
import re
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

import httpx

from MetPlot.Downloader.FileHandler import stream_append_file
from MetPlot.Downloader.RequestHandler import RequestClient
from multiprocessing import Queue


_COOLDOWN_LOCK = threading.Lock()
_HOST_COOLDOWN_UNTIL: dict[str, float] = {}
_TRANSIENT_HTTP_STATUSES = (500, 502, 504)
_RANGE_RE = re.compile(r"bytes=(\d+)-(\d+)", re.IGNORECASE)


def _sleep_or_cancel(delay: float, cancel_event=None) -> bool:
    """Sleep for delay seconds, returning True early when cancel_event is set."""
    if delay <= 0:
        return cancel_event is not None and cancel_event.is_set()
    if cancel_event is not None:
        return bool(cancel_event.wait(delay))
    time.sleep(delay)
    return False


def _extract_host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc.lower()


def _wait_for_host_cooldown(host: str, cancel_event=None) -> None:
    if not host:
        return
    with _COOLDOWN_LOCK:
        until = _HOST_COOLDOWN_UNTIL.get(host, 0.0)
    wait = until - time.monotonic()
    if wait > 0:
        _sleep_or_cancel(wait, cancel_event)


def _expected_range_length(headers) -> int | None:
    if not headers or not isinstance(headers, dict):
        return None
    for k, v in headers.items():
        if str(k).lower() == "range":
            m = _RANGE_RE.search(str(v))
            if m:
                start, end = int(m.group(1)), int(m.group(2))
                if end >= start:
                    return end - start + 1
    return None


def _looks_like_html_error(buf: bytes) -> bool:
    """Return True when a payload begins with an HTML page or NOMADS plain-text error."""
    if not buf:
        return False
    head = bytes(buf[:512]).lstrip().lower()
    if head.startswith((b"<!doctype html", b"<html", b"<head>", b"<body>")):
        return True
    if b"data file is not present" in head or head.startswith(b"error:"):
        return True
    return False


def _is_rate_limit_html(buf: bytes) -> bool:
    if not buf:
        return False
    head = bytes(buf[:512]).lstrip().lower()
    return b"rate limit" in head or b"too many requests" in head


def _set_host_cooldown(host: str, delay_s: float) -> None:
    if not host or delay_s <= 0:
        return
    target = time.monotonic() + delay_s
    with _COOLDOWN_LOCK:
        prev = _HOST_COOLDOWN_UNTIL.get(host, 0.0)
        if target > prev:
            _HOST_COOLDOWN_UNTIL[host] = target


def _parse_retry_after_headers(headers) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _parse_retry_after(req) -> float | None:
    resp = getattr(req, "response_handler", None)
    return _parse_retry_after_headers(getattr(resp, "headers", None))


def _is_rate_limited(req) -> bool:
    if req.status_code in (302, 429, 503):
        return True
    body = req.response_text if isinstance(req.response_text, (bytes, bytearray)) else b""
    if _is_rate_limit_html(body):
        return True
    resp = getattr(req, "response_handler", None)
    history = getattr(resp, "history", None) or []
    had_302 = any(getattr(h, "status_code", None) == 302 for h in history)
    if had_302 and _looks_like_html_error(body):
        return True
    return False


def _is_rate_limited_stream(resp, first_chunk: bytes = b"") -> bool:
    if resp.status_code in (302, 429, 503):
        return True
    if _is_rate_limit_html(first_chunk):
        return True
    history = getattr(resp, "history", None) or []
    had_302 = any(getattr(h, "status_code", None) == 302 for h in history)
    if had_302 and _looks_like_html_error(first_chunk):
        return True
    return False


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


class Downloader(RequestClient):
    MAX_WORKERS = 8
    MAX_RETRIES = 3
    RATE_LIMIT_RETRIES = 5
    STREAM_CHUNK_SIZE = 131072

    def __init__(self, links: list, queue: Queue = None, cancel_event=None, stats_callback=None):
        super().__init__()
        self.links = links
        self.queue = queue
        self.cancel_event = cancel_event
        self.stats_callback = stats_callback

    def _notify_queue(self) -> None:
        if self.queue:
            self.queue.put_nowait(".")

    def _notify_bytes(self, nbytes: int) -> None:
        if self.stats_callback is not None and nbytes > 0:
            try:
                self.stats_callback(nbytes)
            except Exception:
                pass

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
                    if _sleep_or_cancel(delay, self.cancel_event):
                        break
                    continue
                if req.status_code in _TRANSIENT_HTTP_STATUSES:
                    net_errors += 1
                    if net_errors >= self.MAX_RETRIES:
                        break
                    if _sleep_or_cancel(2 ** (net_errors - 1), self.cancel_event):
                        break
                    continue
                if req.success:
                    body = req.response_text if isinstance(req.response_text, (bytes, bytearray)) else b""
                    if _looks_like_html_error(body):
                        break
                    expected_len = _expected_range_length(headers)
                    if req.status_code == 206 and expected_len is not None and len(body) < expected_len:
                        net_errors += 1
                        if net_errors >= self.MAX_RETRIES:
                            break
                        if _sleep_or_cancel(2 ** (net_errors - 1), self.cancel_event):
                            break
                        continue
                    self._notify_bytes(len(body))
                    self._notify_queue()
                    return body
                break
            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ConnectTimeout,
                    httpx.PoolTimeout, httpx.WriteTimeout, httpx.ReadTimeout, httpx.ReadError):
                net_errors += 1
                if net_errors >= self.MAX_RETRIES or (self.cancel_event is not None and self.cancel_event.is_set()):
                    break
                if _sleep_or_cancel(2 ** (net_errors - 1), self.cancel_event):
                    break

        self._notify_queue()
        return b""

    def retrieve_to_file(self, item, dest_path: str | Path) -> bool:
        """Stream a single URL directly to dest_path in fixed-size chunks without buffering in RAM."""
        dest = Path(dest_path)
        if self.cancel_event is not None and self.cancel_event.is_set():
            return False
        if isinstance(item, tuple):
            url, headers = item
        else:
            url, headers = item, None

        host = _extract_host(url)
        rate_limit_hits = 0
        net_errors = 0

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                _safe_unlink(dest)
                return False
            _wait_for_host_cooldown(host, self.cancel_event)
            try:
                kwargs = {"url": url, "follow_redirects": True}
                if headers:
                    kwargs["headers"] = headers
                with self.stream("GET", **kwargs) as resp:
                    if _is_rate_limited_stream(resp):
                        rate_limit_hits += 1
                        if rate_limit_hits >= self.RATE_LIMIT_RETRIES or (
                            self.cancel_event is not None and self.cancel_event.is_set()
                        ):
                            break
                        retry_after = _parse_retry_after_headers(resp.headers)
                        delay = min(
                            60.0,
                            retry_after if retry_after is not None else 5.0 * (2 ** (rate_limit_hits - 1)),
                        )
                        _set_host_cooldown(host, delay)
                        if _sleep_or_cancel(delay, self.cancel_event):
                            break
                        continue

                    if resp.status_code in _TRANSIENT_HTTP_STATUSES:
                        net_errors += 1
                        if net_errors >= self.MAX_RETRIES:
                            break
                        if _sleep_or_cancel(2 ** (net_errors - 1), self.cancel_event):
                            break
                        continue

                    if not resp.is_success:
                        break

                    chunk_iter = resp.iter_bytes(chunk_size=self.STREAM_CHUNK_SIZE)
                    first_chunk = next(chunk_iter, b"")
                    if _is_rate_limited_stream(resp, first_chunk):
                        rate_limit_hits += 1
                        if rate_limit_hits >= self.RATE_LIMIT_RETRIES or (
                            self.cancel_event is not None and self.cancel_event.is_set()
                        ):
                            break
                        retry_after = _parse_retry_after_headers(resp.headers)
                        delay = min(
                            60.0,
                            retry_after if retry_after is not None else 5.0 * (2 ** (rate_limit_hits - 1)),
                        )
                        _set_host_cooldown(host, delay)
                        if _sleep_or_cancel(delay, self.cancel_event):
                            break
                        continue

                    if _looks_like_html_error(first_chunk):
                        _safe_unlink(dest)
                        break

                    written = 0
                    cancelled = False
                    with open(dest, "wb") as out_fh:
                        if first_chunk:
                            if self.cancel_event is not None and self.cancel_event.is_set():
                                cancelled = True
                            else:
                                out_fh.write(first_chunk)
                                written += len(first_chunk)
                                self._notify_bytes(len(first_chunk))
                        if not cancelled:
                            for chunk in chunk_iter:
                                if self.cancel_event is not None and self.cancel_event.is_set():
                                    cancelled = True
                                    break
                                if chunk:
                                    out_fh.write(chunk)
                                    written += len(chunk)
                                    self._notify_bytes(len(chunk))

                    if cancelled or (self.cancel_event is not None and self.cancel_event.is_set()):
                        _safe_unlink(dest)
                        return False
                    expected_len = _expected_range_length(headers)
                    if resp.status_code == 206 and expected_len is not None and written < expected_len:
                        _safe_unlink(dest)
                        net_errors += 1
                        if net_errors >= self.MAX_RETRIES:
                            break
                        if _sleep_or_cancel(2 ** (net_errors - 1), self.cancel_event):
                            break
                        continue
                    if written > 0:
                        self._notify_queue()
                        return True
                    _safe_unlink(dest)
                    break
            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ConnectTimeout,
                    httpx.PoolTimeout, httpx.WriteTimeout, httpx.ReadTimeout, httpx.ReadError):
                _safe_unlink(dest)
                net_errors += 1
                if net_errors >= self.MAX_RETRIES or (self.cancel_event is not None and self.cancel_event.is_set()):
                    break
                if _sleep_or_cancel(2 ** (net_errors - 1), self.cancel_event):
                    break

        _safe_unlink(dest)
        self._notify_queue()
        return False

    def submit_downloads(self):
        """Submit all links to download the data into memory."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            return list(executor.map(self.retrieve_data, self.links))

    def download_to_dir(self, dest_dir: str | Path) -> list[Path | None]:
        """Stream all links concurrently to numbered part files in dest_dir, preserving link order."""
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not self.links:
            return []

        def _worker(indexed_item: tuple[int, object]) -> Path | None:
            idx, item = indexed_item
            part = out_dir / f"chunk_{idx:06d}.part"
            ok = self.retrieve_to_file(item, part)
            return part if ok and part.is_file() else None

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            return list(executor.map(_worker, enumerate(self.links)))

    def download_to_file(
        self,
        dest_path: str | Path,
        *,
        decompress_bz2: bool = False,
        buf_size: int = 1024 * 1024,
    ) -> tuple[int, int]:
        """Stream all links concurrently to disk and flush in order into dest_path using minimal RAM."""
        out_path = Path(dest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        total = len(self.links)
        if total == 0:
            out_path.write_bytes(b"")
            return (0, 0)

        flush_lock = threading.Lock()
        completed: dict[int, Path | None] = {}
        next_idx = 0
        succeeded = 0
        failed = 0

        with tempfile.TemporaryDirectory(prefix=".metplot_dl_", dir=str(out_path.parent)) as tmp_dir:
            tmp_root = Path(tmp_dir)
            with open(out_path, "wb") as out_fh:
                def _flush_ready() -> None:
                    nonlocal next_idx
                    while next_idx in completed:
                        part = completed.pop(next_idx)
                        next_idx += 1
                        if part is not None and part.is_file():
                            try:
                                stream_append_file(
                                    part,
                                    out_fh,
                                    decompress_bz2=False,
                                    buf_size=buf_size,
                                )
                            finally:
                                _safe_unlink(part)

                def _worker(idx: int, item: object) -> None:
                    nonlocal succeeded, failed
                    part = tmp_root / f"chunk_{idx:06d}.part"
                    ok = self.retrieve_to_file(item, part)
                    if ok and decompress_bz2 and part.is_file():
                        decompressed = tmp_root / f"chunk_{idx:06d}.raw"
                        try:
                            with open(decompressed, "wb") as raw_fh:
                                stream_append_file(part, raw_fh, decompress_bz2=True, buf_size=buf_size)
                            _safe_unlink(part)
                            part = decompressed
                        except (OSError, EOFError, bz2.BZ2Error if hasattr(bz2, "BZ2Error") else OSError):
                            _safe_unlink(part)
                            _safe_unlink(decompressed)
                            ok = False
                    if not ok:
                        _safe_unlink(part)
                    with flush_lock:
                        if ok and part.is_file():
                            succeeded += 1
                            completed[idx] = part
                        else:
                            failed += 1
                            completed[idx] = None
                        if self.cancel_event is None or not self.cancel_event.is_set():
                            _flush_ready()

                with concurrent.futures.ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
                    futures = [executor.submit(_worker, idx, item) for idx, item in enumerate(self.links)]
                    for fut in futures:
                        fut.result()

                if self.cancel_event is None or not self.cancel_event.is_set():
                    with flush_lock:
                        _flush_ready()

        if self.cancel_event is not None and self.cancel_event.is_set():
            _safe_unlink(out_path)
        return (succeeded, failed)