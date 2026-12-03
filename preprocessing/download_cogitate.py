"""Copy selected participants out of the Cogitate M-EEG release without downloading the whole archive.

The release is one zip of uncompressed entries served with HTTP range requests, so each file is fetched by its offset
and checked against its CRC-32. Files already present with the right size are skipped.

    python -m preprocessing.download_cogitate --subjects all --dest datasets/cogitate/bids
    python -m preprocessing.download_cogitate --subjects CA146,CA154 --dest datasets/cogitate/bids
"""
import argparse
import io
import re
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = ("https://cogitate-bundles.ae.mpg.de/"
       "20231231_cog_exp1_bids_meeg_5e6c3d9b-9f5d-4b5e-9d5d-9f9c7f6e7b9b.zip")
PREFIX = "mnt/beegfs/workspace/2023-0385-Cogitatedatarelease/CURATE/COG_MEEG_EXP1_BIDS/"
SKIP = re.compile(r"task-noise_meg\.fif$")
CHUNK = 8 << 20


def get(url, start, end, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=timeout)


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        with get(self.url, self.pos, self.pos + n - 1) as r:
            d = r.read()
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


class CrcReader(io.RawIOBase):
    def __init__(self, r):
        self.r, self.crc, self.n = r, 0, 0

    def readable(self):
        return True

    def read(self, n=-1):
        d = self.r.read(CHUNK if n is None or n < 0 else n)
        self.crc, self.n = zlib.crc32(d, self.crc), self.n + len(d)
        return d


def data_offset(url, info):
    with get(url, info.header_offset, info.header_offset + 29) as r:
        h = r.read()
    return info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")


def copy(url, info, dest, tries=3):
    if dest.exists() and dest.stat().st_size == info.file_size:
        return "skip", 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    if info.file_size == 0:
        dest.write_bytes(b"")
        return "ok", 0
    err = ""
    for k in range(tries):
        try:
            start = data_offset(url, info)
            with get(url, start, start + info.compress_size - 1, timeout=600) as r, open(dest, "wb") as f:
                c = CrcReader(r)
                while d := c.read(CHUNK):
                    f.write(d)
            if c.n == info.file_size and c.crc == info.CRC:
                return "ok", c.n
            dest.unlink()
            err = f"bad copy: {c.n} bytes, crc {c.crc:08x} vs {info.CRC:08x}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(5 * (k + 1))
    return f"FAILED {err}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    root = Path(a.dest)
    subs = None if a.subjects == "all" else set(s.removeprefix("sub-") for s in a.subjects.split(","))
    want = []
    for i in zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20)).infolist():
        if i.is_dir() or not i.filename.startswith(PREFIX):
            continue
        rel = i.filename[len(PREFIX):]
        m = re.search(r"sub-(\w+?)/", rel)
        if SKIP.search(rel) or (m and subs is not None and m.group(1) not in subs):
            continue
        if m and not re.search(r"ses-1/meg/.*_(acq-|task-dur_run-0[1-5]_)|ses-1/(anat|beh)?[^/]*$|sub-\w+/[^/]*$", rel):
            continue
        want.append((i, rel))
    print(f"{len(want)} files, {sum(i.file_size for i, _ in want) / 1e9:.2f} GB", flush=True)
    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        for (i, rel), (msg, n) in zip(want, ex.map(lambda w: copy(URL, w[0], root / w[1]), want)):
            print(f"{msg:6s} {n / 1e6:9.1f} MB  {rel}", flush=True)
            if msg.startswith("FAILED"):
                failed.append(rel)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
