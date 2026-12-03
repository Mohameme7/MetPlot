import concurrent.futures
import time
import httpx
from MetPlot.Downloader.RequestHandler import RequestClient
from multiprocessing import Queue


class Downloader(RequestClient):
    MAX_WORKERS = 8
    MAX_RETRIES = 3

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

        for attempt in range(self.MAX_RETRIES):
            if self.cancel_event is not None and self.cancel_event.is_set():
                return b""
            try:
                kwargs = {"url": url, "follow_redirects": True}
                if headers:
                    kwargs["headers"] = headers
                req = self.SendRequest('get', **kwargs)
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
                if attempt + 1 == self.MAX_RETRIES or (self.cancel_event is not None and self.cancel_event.is_set()):
                    break
                time.sleep(2 ** attempt)

        if self.queue:
            self.queue.put_nowait('.')
        return b""

    def submit_downloads(self):
        """Submit all links to download the data."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            return list(executor.map(self.retrieve_data, self.links))