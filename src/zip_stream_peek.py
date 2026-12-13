"""Stream a zip member without trusting its declared size, and peek at it.

Some zips (like ztf2r.zip) declare a wrong uncompressed size, which makes
tar / Explorer / Python's zipfile stop early or report corruption. This reads
the raw deflate stream directly instead.

Usage: python zip_stream_peek.py C:\\Users\\Test\\Downloads\\ztf2r.zip
"""
import struct
import sys
import zipfile
import zlib


def stream_member(zip_path, chunk=1 << 20):
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist()
                 if not i.filename.startswith("__MACOSX") and not i.is_dir()]
        info = infos[0]
    with open(zip_path, "rb") as f:
        f.seek(info.header_offset)
        hdr = f.read(30)
        n, m = struct.unpack("<HH", hdr[26:30])
        method = struct.unpack("<H", hdr[8:10])[0]
        f.seek(info.header_offset + 30 + n + m)
        dec = zlib.decompressobj(-15) if method == 8 else None
        while True:
            raw = f.read(chunk)
            if not raw:
                break
            data = dec.decompress(raw) if dec else raw
            if data:
                yield data
            if dec and dec.eof:
                break
    yield b""


def main():
    path = sys.argv[1]
    total, lines_seen, head, tail, buf = 0, 0, [], [], b""
    for data in stream_member(path):
        total += len(data)
        buf += data
        parts = buf.split(b"\n")
        buf = parts.pop()
        for ln in parts:
            lines_seen += 1
            if lines_seen <= 40:
                head.append(ln.decode("utf-8", "replace"))
            tail.append(ln.decode("utf-8", "replace"))
            tail = tail[-5:]
    print(f"uncompressed bytes read: {total:,}")
    print(f"lines: {lines_seen:,}")
    print("--- first 40 lines ---")
    print("\n".join(head))
    print("--- last 5 lines ---")
    print("\n".join(tail))


if __name__ == "__main__":
    main()