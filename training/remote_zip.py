"""Read single files out of a zip on a web server, without downloading the whole zip.

Uses HTTP range requests: the zip's table of contents sits at its end, and each file can be
fetched on its own. Used to get only HERIDAL's 101 test photos (~0.5 GB) out of its 8.3 GB zip.
"""
from __future__ import annotations

import io
import time
import urllib.request
import zipfile

USER_AGENT = "drone-swarm-dataset-fetcher"


class RemoteFile(io.RawIOBase):
    """A read-only, seekable file whose bytes come from HTTP range requests."""

    def __init__(self, url: str, retries: int = 4):
        self.url, self.pos, self.retries = url, 0, retries
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}",
                                                                "User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=1 << 20))
