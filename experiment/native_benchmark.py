"""Experimental macOS benchmark harness; argv only, isolated process timers."""
import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def run_case(case_name: str, argv: list[str], output_dir: Path, timeout_s: int = 1800) -> dict:
    if not 0 < timeout_s <= 1800:
        raise ValueError('timeout must be in (0, 1800] seconds')
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'command.json').write_text(json.dumps(argv, indent=2) + '\n')
    metrics = dict(case_name=case_name, configuration={'argv': argv},
                   started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   status='failed', timeout=False, exit_code=None,
                   image_path=str(output_dir / 'output.png'), width=None, height=None,
                   peak_rss_bytes=None, phase_seconds={},
                   memory_scope='macOS time -l per-process RSS; not total unified/GPU memory',
                   timer_scope='fresh process including time launcher, model load and PNG output')
    start = time.perf_counter()
    with (output_dir / 'stdout.log').open('w') as stdout, (output_dir / 'stderr.log').open('w') as stderr:
        try:
            child = subprocess.Popen(['/usr/bin/time', '-l', '-o', str(output_dir / 'resource.log'), *argv],
                                     stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                metrics['exit_code'] = child.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                metrics['timeout'] = True
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                # Kill any descendants even if the time launcher already exited.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                metrics['exit_code'] = child.wait()
        except OSError as error:
            metrics['error'] = str(error)
    metrics['process_wall_seconds'] = time.perf_counter() - start
    resource = output_dir / 'resource.log'
    if resource.exists():
        match = re.search(r'(\d+)\s+maximum resident set size', resource.read_text())
        if match:
            metrics['peak_rss_bytes'] = int(match[1])
    logs = (output_dir / 'stdout.log').read_text() + (output_dir / 'stderr.log').read_text()
    metrics['phase_seconds'] = {k: float(v) / 1000 for k, v in re.findall(r'pipeline timing: (\w+)_wall_ms=([0-9.]+)', logs)}
    for name, pattern in {'prompt':r'get_learned_condition completed, taking ([0-9.]+)s',
                          'diffusion':r'sampling completed, taking ([0-9.]+)s',
                          'vae':r'decode_first_stage completed, taking ([0-9.]+)s',
                          'backend_total':r'generate_image completed in ([0-9.]+)s'}.items():
        match = re.search(pattern, logs)
        if match:
            metrics['phase_seconds'][name] = float(match[1])
    # Image validity is a separate gate; exit 0 alone never denotes success.
    if metrics['exit_code'] == 0 and not metrics['timeout']:
        try:
            from native_png import inspect_png
            metrics.update(inspect_png(Path(metrics['image_path'])))
            metrics['status'] = 'success'
        except (OSError, ValueError, ImportError) as error:
            metrics['image_error'] = str(error)
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics
