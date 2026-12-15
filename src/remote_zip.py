"""Read individual members of a large remote .zip over HTTP range requests (no full download)."""
import io, urllib.request, zipfile


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-zip-range"})
        with urllib.request.urlopen(req) as r:
            self.url = r.geturl()                       # follow the HF -> CDN redirect once
            self.size = int(r.headers["Content-Length"])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, start, end):                         # inclusive byte range
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                        "User-Agent": "python-zip-range"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except Exception:
                if attempt == 4: raise

    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0: return b""
        if n > self.block:                               # big reads (central directory): fetch directly
            data = self._get(self.pos, self.pos + n - 1)
        else:                                            # small reads: block cache
            out, p = b"", self.pos
            while len(out) < n:
                b = p // self.block
                if b not in self.cache:
                    self.cache = {b: self._get(b * self.block, min(self.size, (b + 1) * self.block) - 1)}
                blk = self.cache[b]; o = p - b * self.block
                take = blk[o:o + n - len(out)]; out += take; p += len(take)
            data = out
        self.pos += len(data)
        return data


def open_remote_zip(url):
    return zipfile.ZipFile(HTTPRangeFile(url))
