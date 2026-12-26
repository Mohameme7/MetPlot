"""Dedicated binary WebSocket server for streaming grid frames to the WebGL2 canvas."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import struct
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dataset_manager import DatasetManager

logger = logging.getLogger(__name__)

class GridWebSocketServer:
    """Dedicated binary WebSocket server on its own port & event loop (isolated from NiceGUI).

    Wire format (Server -> Client binary frame):
      [4-byte uint32 LE headerLen] [headerLen bytes UTF-8 JSON padded to 4-byte alignment] [raw uint16/float32 bytes]
    """

    def __init__(self, dataset_mgr: DatasetManager, host: str = "127.0.0.1", port: int = 0) -> None:
        self.dataset_mgr = dataset_mgr
        self.host = host
        self._requested_port = port
        self.port: int = 0
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        ws_workers = min(12, max(4, (os.cpu_count() or 4) - 2))
        self._ws_workers = ws_workers
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=ws_workers, thread_name_prefix="grid-ws")

    def start(self) -> int:
        if self._thread is not None and self._thread.is_alive():
            return self.port
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="GridWSServer")
        self._thread.start()
        self._ready.wait(timeout=5.0)
        return self.port

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except Exception as exc:
            logger.error("GridWebSocketServer stopped: %s", exc)
        finally:
            loop.close()

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        async def handler(ws):
            loop = asyncio.get_running_loop()
            send_lock = asyncio.Lock()

            async def _handle_msg(message: str | bytes):
                req = None
                try:
                    req = json.loads(message)
                    req_id = req.get("reqId")
                    var_key = req["varKey"]
                    time_idx = int(req.get("timeIdx", 0))
                    level_idx = int(req.get("levelIdx", 0))
                    dim_indices = req.get("dimIndices") or {}
                    stride = int(req.get("stride", 1))
                    crop = req.get("crop")

                    payload, meta = await loop.run_in_executor(
                        self._executor,
                        self.dataset_mgr.get_frame,
                        var_key,
                        time_idx,
                        level_idx,
                        dim_indices,
                        stride,
                        crop,
                        req.get("generation"),
                    )
                    header_bytes = json.dumps({**meta, "reqId": req_id}, separators=(",", ":")).encode("utf-8")
                    pad = (4 - (len(header_bytes) % 4)) % 4
                    if pad:
                        header_bytes += b" " * pad
                    async with send_lock:
                        await ws.send((struct.pack("<I", len(header_bytes)) + header_bytes, payload))
                except Exception as exc:
                    err = json.dumps({"reqId": req.get("reqId") if isinstance(req, dict) else None, "error": str(exc)})
                    try:
                        async with send_lock:
                            await ws.send(err)
                    except Exception:
                        pass

            tasks = set()
            max_inflight = max(12, self._ws_workers + 4)
            async for message in ws:
                if len(tasks) >= max_inflight:
                    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    tasks.intersection_update(pending)
                t = asyncio.create_task(_handle_msg(message))
                tasks.add(t)
                t.add_done_callback(tasks.discard)

        # compression=None is crucial on localhost so zlib deflate doesn't burn CPU
        async with serve(
            handler,
            self.host,
            self._requested_port,
            max_size=64 * 1024 * 1024,
            compression=None,
        ) as server:
            sock = next(iter(server.sockets))
            self.port = sock.getsockname()[1]
            logger.info("Dedicated binary Grid WebSocket listening on ws://%s:%d", self.host, self.port)
            self._ready.set()
            await asyncio.Future()  # run forever

