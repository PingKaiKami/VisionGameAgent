"""Extract a split ("spanned") zip archive (name.z01 ... name.zNN + name.zip) without 7-Zip.

AMEX ships its screenshots as such an archive. Python's zipfile refuses multi-disk archives, so this reads
the (zip64) central directory from the last part and maps each entry's (disk, offset) onto the parts.
Only stored and deflated entries are supported; every file is CRC-checked.

    python scripts/extract_split_zip.py data/AMEX-raw/screenshot.zip data/AMEX/images [--flat]
"""
from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path


class SpannedReader:
    def __init__(self, last: Path):
        stem = last.with_suffix("")
        self.parts = sorted(stem.parent.glob(stem.name + ".z[0-9][0-9]")) + [last]
        self.sizes = [p.stat().st_size for p in self.parts]
        self.handles = [p.open("rb") for p in self.parts]

    def read(self, disk: int, offset: int, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            fh = self.handles[disk]
            fh.seek(offset)
            chunk = fh.read(min(n, self.sizes[disk] - offset))
            out += chunk
            n -= len(chunk)
            disk, offset = disk + 1, 0
            if n > 0 and disk >= len(self.parts):
                raise EOFError("read past the last part")
        return bytes(out)


def central_directory(r: SpannedReader):
    last = len(r.parts) - 1
    tail_len = min(r.sizes[last], 1 << 20)
    tail = r.read(last, r.sizes[last] - tail_len, tail_len)
    eocd = tail.rfind(b"PK\x05\x06")
    (_, cd_disk, _, total, cd_size, cd_off) = struct.unpack("<HHHHII", tail[eocd + 4: eocd + 20])
    loc = tail.rfind(b"PK\x06\x07", 0, eocd)
    if loc != -1:  # zip64
        z64_disk, z64_off, _ = struct.unpack("<IQI", tail[loc + 4: loc + 20])
        rec = r.read(z64_disk, z64_off, 56)
        assert rec[:4] == b"PK\x06\x06"
        (_, _, _, _, cd_disk, _, total, cd_size, cd_off) = struct.unpack("<QHHIIQQQQ", rec[4:56])
    cd = r.read(cd_disk, cd_off, cd_size)
    pos = 0
    for _ in range(total):
        assert cd[pos: pos + 4] == b"PK\x01\x02", "bad central directory entry"
        (flags, method, crc, csize, usize, nlen, elen, clen, disk, off) = struct.unpack(
            "<4xHH4xIIIHHHH6xI", cd[pos + 4: pos + 46])
        name = cd[pos + 46: pos + 46 + nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[pos + 46 + nlen: pos + 46 + nlen + elen]
        i = 0
        while i + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[i: i + 4])
            if hid == 1:
                vals, j = extra[i + 4: i + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[j: j + 8])[0]; j += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[j: j + 8])[0]; j += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[j: j + 8])[0]; j += 8
                if disk == 0xFFFF:
                    disk = struct.unpack("<I", vals[j: j + 4])[0]
            i += 4 + hlen
        pos += 46 + nlen + elen + clen
        yield name, flags, method, crc, csize, usize, disk, off


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path, help="the last part (name.zip)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--flat", action="store_true", help="drop directories from member names")
    args = ap.parse_args()
    r = SpannedReader(args.archive)
    print(f"{len(r.parts)} parts, {sum(r.sizes) / 2**30:.1f} GiB", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    for name, flags, method, crc, csize, usize, disk, off in central_directory(r):
        if name.endswith("/"):
            continue
        dest = args.out / (Path(name).name if args.flat else name)
        if dest.exists() and dest.stat().st_size == usize:
            skipped += 1
            continue
        if flags & 1:
            raise RuntimeError(f"{name}: encrypted entries are not supported")
        head = r.read(disk, off, 30)
        assert head[:4] == b"PK\x03\x04", f"{name}: bad local header"
        nlen, elen = struct.unpack("<HH", head[26:30])
        start = off + 30 + nlen + elen
        while start >= r.sizes[disk]:  # data may begin in the next part
            start -= r.sizes[disk]; disk += 1
        raw = r.read(disk, start, csize)
        if method == 0:
            data = raw
        elif method == 8:
            data = zlib.decompressobj(-15).decompress(raw)
        else:
            raise RuntimeError(f"{name}: compression method {method} not supported")
        if zlib.crc32(data) != crc or len(data) != usize:
            raise RuntimeError(f"{name}: CRC/size mismatch")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        n += 1
        if n % 5000 == 0:
            print(f"{n} extracted", flush=True)
    print(f"done: {n} extracted, {skipped} already present", flush=True)


if __name__ == "__main__":
    main()
