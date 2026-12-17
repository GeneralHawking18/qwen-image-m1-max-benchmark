"""Verify downloaded weights against publisher SHA256 values."""
import hashlib
import json
import pathlib
root = pathlib.Path(__file__).resolve().parents[1]
expected = json.loads((root / 'results/expected-sha256.json').read_text())
verified = {}
for name, checksum in expected.items():
    destination = root / 'models' / name
    source = destination if destination.exists() else destination.with_name(name + '.partial')
    if source.with_name(source.name + '.aria2').exists():
        raise RuntimeError(f'Download is still incomplete: {name}')
    with source.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != checksum:
        raise RuntimeError(f'SHA256 mismatch for {name}: {actual}')
    if source != destination:
        source.rename(destination)
    verified[name] = {'sha256': actual, 'size_bytes': destination.stat().st_size}
    print('Verified', name, flush=True)
(root / 'results/verified-models.json').write_text(json.dumps(verified, indent=2))
