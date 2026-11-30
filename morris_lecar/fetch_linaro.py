"""Fetch the rate experiment of Linaro et al. 2019 (figshare 7241144, variable_f_cells.zip, CC BY 4.0)
into data/variable_f_cells.

    python fetch_linaro.py           spike files of all 60 cells (11 MB)
    python fetch_linaro.py traces    also the raw trials of the 12 cells that have them (5 GB)

Files are read out of the remote 5 GB zip one by one with HTTP range requests. The zip is larger
than 4 GB but not zip64, so the offsets in its directory wrap at 2**32; they are unwrapped here.
"""
import os
import struct
import sys
import threading
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

URL = "https://ndownloader.figshare.com/files/13330031"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "variable_f_cells")
_lock, _url = threading.Lock(), [None]


def _resolve():
    """Follow figshare's redirect to the (temporary) storage address; returns the zip's size."""
    with _lock:
        r = urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=0-0"}), timeout=60)
        _url[0] = r.url
        return int(r.headers["Content-Range"].split("/")[1])


def read(start, n):
    for attempt in range(6):
        try:
            req = urllib.request.Request(_url[0], headers={"Range": f"bytes={start}-{start + n - 1}"})
            return urllib.request.urlopen(req, timeout=120).read()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 5:
                raise
            _resolve()  # the storage address expires after a while


def directory(size):
    """(name, crc, compressed size, size, true offset of the local header) of every file in the zip."""
    tail = read(size - 65536, 65536)
    end = tail.rindex(b"PK\x05\x06")
    cd_size, comment = struct.unpack("<I", tail[end + 12:end + 16])[0], struct.unpack("<H", tail[end + 20:end + 22])[0]
    cd = read(size - (len(tail) - end) - cd_size, cd_size)
    assert len(tail) - end == 22 + comment
    out, p, wraps, last = [], 0, 0, 0
    while p < len(cd):
        (sig, _, _, _, _, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, off) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        assert sig == 0x02014B50
        wraps += off < last  # files are stored in order, so a smaller offset means it wrapped
        last = off
        out.append((cd[p + 46:p + 46 + nlen].decode(), crc, csize, usize, off + (wraps << 32)))
        p += 46 + nlen + xlen + clen
    return out


def fetch(entry):
    name, crc, csize, usize, off = entry
    dst = os.path.normpath(os.path.join(OUT, name.split("/", 1)[1]))
    assert dst.startswith(OUT + os.sep)
    if os.path.exists(dst) and os.path.getsize(dst) == usize:
        return 0
    raw = read(off, 30 + len(name.encode()) + 512 + csize)
    sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", raw[:30])
    assert sig == 0x04034B50 and raw[30:30 + nlen].decode() == name, name
    body = raw[30 + nlen + xlen:30 + nlen + xlen + csize]
    data = zlib.decompress(body, -15) if method == 8 else body
    assert len(data) == usize and zlib.crc32(data) == crc, name
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".part", "wb") as f:
        f.write(data)
    os.replace(dst + ".part", dst)
    return len(raw)


if __name__ == "__main__":
    kinds = ("correlations.mat", "CELL_TYPE") + ((".h5",) if "traces" in sys.argv[1:] else ())
    todo = [e for e in directory(_resolve()) if e[0].startswith("variable_f_cells/") and e[0].endswith(kinds)]
    print(f"{len(todo)} files, {sum(e[3] for e in todo) / 1e6:.0f} MB", flush=True)
    done = 0
    with ThreadPoolExecutor(8) as pool:
        for k, n in enumerate(pool.map(fetch, todo), 1):
            done += n
            if k % 250 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} files, {done / 1e6:.0f} MB transferred", flush=True)
