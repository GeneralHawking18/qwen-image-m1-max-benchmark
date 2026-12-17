"""Experimental strict decoder for noninterlaced 8-bit RGB/RGBA benchmark PNGs."""
import hashlib
from pathlib import Path
import struct
import zlib


def inspect_png(path: Path) -> dict:
    data = path.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not PNG')
    pos, compressed, dimensions, ended = 8, bytearray(), None, False
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError('truncated chunk')
        size = int.from_bytes(data[pos:pos+4], 'big')
        kind, payload = data[pos+4:pos+8], data[pos+8:pos+8+size]
        end = pos + 12 + size
        if end > len(data) or zlib.crc32(kind + payload) != int.from_bytes(data[end-4:end], 'big'):
            raise ValueError('PNG CRC/truncation')
        if kind == b'IHDR':
            if dimensions is not None or size != 13:
                raise ValueError('invalid IHDR')
            width, height, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            if depth != 8 or color not in (2, 6) or compression or filtering or interlace:
                raise ValueError('unsupported PNG encoding')
            if not (0 < width <= 4096 and 0 < height <= 4096):
                raise ValueError('invalid image size')
            dimensions = (width, height)
            channels = 3 if color == 2 else 4
        elif kind == b'IDAT':
            compressed.extend(payload)
        elif kind == b'IEND':
            ended = True
            if size or end != len(data):
                raise ValueError('invalid IEND/trailing bytes')
            break
        pos = end
    if not ended or dimensions is None:
        raise ValueError('incomplete PNG')
    try:
        raw = zlib.decompress(compressed)
    except zlib.error as error:
        raise ValueError('invalid compressed pixels') from error
    stride = width * channels
    if len(raw) != height * (stride + 1):
        raise ValueError('unexpected decoded size')
    previous = bytearray(stride)
    minimum, maximum, total, total_squared = 255, 0, 0, 0
    first_pixel, varied = None, False
    for y in range(height):
        offset = y * (stride + 1)
        mode, row = raw[offset], bytearray(raw[offset+1:offset+1+stride])
        if mode > 4:
            raise ValueError('invalid filter')
        for x in range(stride):
            a = row[x-channels] if x >= channels else 0
            b = previous[x]
            c = previous[x-channels] if x >= channels else 0
            predictor = 0
            if mode == 1: predictor = a
            elif mode == 2: predictor = b
            elif mode == 3: predictor = (a+b)//2
            elif mode == 4:
                p = a+b-c
                distances = (abs(p-a), abs(p-b), abs(p-c))
                predictor = (a,b,c)[distances.index(min(distances))]
            row[x] = (row[x] + predictor) & 255
        for x in range(0,stride,channels):
            rgb = bytes(row[x:x+3])
            if first_pixel is None: first_pixel = rgb
            varied |= rgb != first_pixel
            minimum = min(minimum, *rgb)
            maximum = max(maximum, *rgb)
            total += sum(rgb)
            total_squared += sum(v*v for v in rgb)
        previous = row
    if not varied or maximum == 0:
        raise ValueError('uniform/black image')
    count = width * height * 3
    return dict(width=width, height=height, pixel_min=minimum, pixel_max=maximum,
                pixel_mean=total/count, pixel_stddev=(total_squared/count-(total/count)**2)**0.5,
                image_sha256=hashlib.sha256(data).hexdigest())
