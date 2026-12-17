"""Throwaway local inference probe; not a production application."""
import base64
import json
import pathlib
import resource
import statistics
import subprocess
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
config = json.loads((OUT / 'benchmark-config.json').read_text())
command = config['command']
request_body = config['request']
base_url = config['base_url']
results = {'config': config, 'runs': []}
server = None

def save():
    (OUT / 'benchmark.json').write_text(json.dumps(results, indent=2))

try:
    with (OUT / 'server.log').open('w') as log:
        started = time.perf_counter()
        server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while True:
            if server.poll() is not None:
                raise RuntimeError(f'Server exited with status {server.returncode}; see server.log')
            try:
                with urllib.request.urlopen(base_url + '/sdapi/v1/options', timeout=2) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                pass
            if time.perf_counter() - started > 1800:
                raise TimeoutError('Server did not become ready within 30 minutes')
            time.sleep(1)
        results['startup_to_ready_seconds'] = time.perf_counter() - started
        save()
        print('Server ready:', results['startup_to_ready_seconds'], flush=True)
        for index in range(4):
            request = urllib.request.Request(base_url + '/sdapi/v1/txt2img', data=json.dumps(request_body).encode(), headers={'Content-Type': 'application/json'})
            start = time.perf_counter()
            with urllib.request.urlopen(request, timeout=7200) as response:
                payload = json.load(response)
            elapsed = time.perf_counter() - start
            if len(payload.get('images', [])) != 1:
                raise RuntimeError(f'Expected one generated image, received keys {list(payload)}')
            image = base64.b64decode(payload['images'][0])
            if not image.startswith(b'\x89PNG\r\n\x1a\n'):
                raise RuntimeError('Output is not PNG')
            name = f'run-{index + 1}.png'
            (OUT / name).write_bytes(image)
            run = {'run': index + 1, 'request_seconds': elapsed, 'image': name, 'info': payload.get('info'), 'parameters': payload.get('parameters')}
            results['runs'].append(run)
            save()
            print(f'Run {index + 1}: {elapsed:.3f} s, {name}', flush=True)
        results['warm_median_request_seconds'] = statistics.median(r['request_seconds'] for r in results['runs'][1:])
except BaseException as exc:
    results['error'] = repr(exc)
    raise
finally:
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    results['child_max_rss_bytes_macos'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    save()
