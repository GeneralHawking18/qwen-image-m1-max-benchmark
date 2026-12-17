"""Validate the completed probe and write its timing summary."""
import hashlib
import json
import pathlib
import re
import statistics
import struct
import zlib

root = pathlib.Path(__file__).resolve().parents[1]
out = root / 'results'
data = json.loads((out / 'benchmark.json').read_text())
assert 'error' not in data, data.get('error')
assert len(data['runs']) == 4, 'The four-run benchmark is not complete'
log = (out / 'server.log').read_text()
patterns = {
    'prompt_seconds': r'get_learned_condition completed, taking ([0-9.]+)s',
    'diffusion_seconds': r'sampling completed, taking ([0-9.]+)s',
    'vae_seconds': r'decode_first_stage completed, taking ([0-9.]+)s',
    'backend_generation_seconds': r'generate_image completed in ([0-9.]+)s',
}
phases = {key: list(map(float, re.findall(pattern, log))) for key, pattern in patterns.items()}
assert all(len(values) == 4 for values in phases.values()), phases
rows = []
for index, run in enumerate(data['runs']):
    info = json.loads(run['info'])
    assert (info['width'], info['height'], info['steps'], info['seed'], info['cfg_scale'], info['sampler_name']) == (1024, 1024, 20, 42, 6, 'euler')
    png = (out / run['image']).read_bytes()
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    pos = 8
    compressed = bytearray()
    dimensions = None
    while pos < len(png):
        length = struct.unpack('>I', png[pos:pos + 4])[0]
        kind = png[pos + 4:pos + 8]
        chunk = png[pos + 8:pos + 8 + length]
        crc = struct.unpack('>I', png[pos + 8 + length:pos + 12 + length])[0]
        assert zlib.crc32(kind + chunk) & 0xffffffff == crc
        if kind == b'IHDR':
            dimensions = struct.unpack('>II', chunk[:8])
        if kind == b'IDAT':
            compressed.extend(chunk)
        pos += length + 12
        if kind == b'IEND':
            break
    assert dimensions == (1024, 1024)
    decoded = zlib.decompress(compressed)
    assert len(decoded) > 1024 * 1024
    row = {'run': index + 1, 'request_seconds': run['request_seconds'], **{key: values[index] for key, values in phases.items()}, 'image': run['image'], 'sha256': hashlib.sha256(png).hexdigest()}
    assert abs(row['request_seconds'] - row['backend_generation_seconds']) < 5
    rows.append(row)
summary = {'startup_to_ready_seconds': data['startup_to_ready_seconds'], 'rows': rows, 'warm_median_request_seconds': statistics.median(row['request_seconds'] for row in rows[1:]), 'warm_median_backend_generation_seconds': statistics.median(row['backend_generation_seconds'] for row in rows[1:]), 'child_max_rss_bytes_macos': data['child_max_rss_bytes_macos'], 'weights_mib_backend': float(re.search(r'total params memory size = ([0-9.]+)MB', log).group(1))}
(out / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
