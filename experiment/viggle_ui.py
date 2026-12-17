"""Web UI local tối giản để chạy thử Qwen-Image (Viggle/base) qua qwen-image-cplus CLI.

Chạy: python3 experiment/viggle_ui.py  →  mở http://127.0.0.1:7860
Chỉ dùng thư viện chuẩn. Mỗi lần chạy một ảnh; ảnh + JSON tham số lưu vào outputs/,
ảnh tham chiếu (nếu có) lưu vào outputs/refs/.
"""
import base64
import datetime
import json
import os
import pty
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models-native'
CANDIDATE_DIR = ROOT / 'models-candidates'  # pack thử nghiệm: pruna8/, v03/ (mỗi thư mục tự có processor/text_encoder/vae)
OUTPUT_DIR = ROOT / 'outputs'
REF_DIR = OUTPUT_DIR / 'refs'
MAX_REFS = 10
GEN_BIN = ROOT / 'vendor/qwen-image-cplus-v0.2.3/bin/qwen-image-cplus'   # có lệnh `generate W H`
META_BIN = ROOT / 'vendor/qwen-image-cplus-release/bin/qwen-image-cplus'  # có lệnh `pack-metadata` (chỉ đọc khi không truyền key=value)
HOST, PORT = '127.0.0.1', 7860
SIZES = ['1024x1024', '832x1248', '1248x832', '1344x768', '768x1344', '512x512']


def read_metadata(pack: Path) -> dict:
    out = subprocess.run([str(META_BIN), 'pack-metadata', str(pack)], capture_output=True, text=True, timeout=60).stdout
    return dict(line.split('=', 1) for line in out.splitlines() if '=' in line)


def describe(pack: Path, meta: dict) -> tuple[str, int, bool]:
    """(nhãn, thứ tự, ưu tiên khi có ảnh tham chiếu) — số giây từ results-native/*REPORT.md."""
    steps = meta.get('steps', '40')
    if 'pruna' in pack.name:
        return 'Pruna 8-step — tốt nhất cho ảnh tham chiếu (~140 s)', 1, True
    if meta.get('kind') == 'distilled' and meta.get('lora'):
        version = 'v0.3' if pack.parent.name == 'v03' else 'v0.2.1'
        return f'Viggle {steps}-step LoRA {version} (~100 s)', 2 if version == 'v0.2.1' else 3, False
    if meta.get('kind') == 'distilled':
        return f'Viggle {steps}-step — nhanh nhất (~55 s, ảnh tham chiếu ~85 s)', 0, False
    return f'Base {steps} bước (~8 phút)', 4, False


def list_models() -> list[dict]:
    models = []
    for pack in sorted(MODEL_DIR.glob('*.qipack')) + sorted(CANDIDATE_DIR.glob('*/*.qipack')):
        label, order, for_refs = describe(pack, read_metadata(pack))
        models.append(dict(id=str(pack.relative_to(ROOT)), label=label, order=order, for_refs=for_refs,
                           steps=int(read_metadata(pack).get('steps', '40'))))
    return sorted(models, key=lambda m: m['order'])


class Job:
    """Trạng thái của lần sinh ảnh hiện tại (chỉ một job tại một thời điểm)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = dict(status='idle')
        self.proc = None

    def snapshot(self) -> dict:
        with self.lock:
            s = dict(self.state)
        if s.get('status') == 'running':
            s['elapsed'] = round(time.time() - s['started'], 1)
        return s

    def start(self, params: dict, model: dict, refs: list[str]) -> str | None:
        with self.lock:
            if self.state.get('status') == 'running':
                return 'Đang có một ảnh chạy, chờ xong rồi thử lại.'
            stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            width, height = params['size'].split('x')
            out = OUTPUT_DIR / f'{stamp}.png'
            pack = ROOT / model['id']
            model_dir = str(pack.parent)  # processor/text_encoder/vae (và LoRA) nằm cạnh pack
            pack = str(pack)
            if refs:  # sửa/ghép ảnh: số bước lấy theo pack metadata
                argv = [str(GEN_BIN), 'generate-multi-image-sized', pack, model_dir, str(out), params['prompt'],
                        str(params['seed']), 'pack', width, height, *(str(REF_DIR / r) for r in refs)]
            else:
                argv = [str(GEN_BIN), 'generate', pack, model_dir, str(out), params['prompt'],
                        width, height, str(params['seed'])]
            argv = ['caffeinate', '-dims', *argv]
            self.state = dict(status='running', started=time.time(), step=0, steps=model['steps'],
                              phase='Đang nạp model / mã hoá prompt' + (' + ảnh tham chiếu' if refs else ''), image=None, error=None,
                              record=dict(file=out.name, prompt=params['prompt'], model=model['id'],
                                          model_label=model['label'], seed=params['seed'], size=params['size'], refs=refs))
            # pty thay vì pipe: binary chỉ flush log từng dòng khi ghi ra terminal → có tiến độ realtime.
            master, slave = pty.openpty()
            self.proc = subprocess.Popen(argv, stdout=slave, stderr=slave, close_fds=True)
            os.close(slave)
        threading.Thread(target=self._watch, args=(self.proc, master, out), daemon=True).start()
        return None

    def _watch(self, proc, master: int, out: Path):
        tail = []
        for line in _pty_lines(master):
            tail = (tail + [line.rstrip()])[-15:]
            m = re.match(r'trajectory step (\d+):', line)
            with self.lock:
                if m:
                    self.state['step'] = int(m[1])
                    self.state['phase'] = 'Đang khử nhiễu'
                elif 'trajectory pack:' in line and (s := re.search(r'steps=(\d+)', line)):
                    self.state['steps'] = int(s[1])
                elif line.startswith('pipeline timing: transformer'):
                    self.state['phase'] = 'Đang giải mã VAE'
        code = proc.wait()
        with self.lock:
            record = self.state['record']
            record['seconds'] = round(time.time() - self.state['started'], 1)
            if self.state.get('status') == 'cancelled':
                return
            if code == 0 and out.exists():
                out.with_suffix('.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
                self.state.update(status='done', image=out.name, seconds=record['seconds'])
            else:
                hint = ('Runtime tính ra NaN với đầu vào này (bug đã biết, hay gặp ở Viggle khi có ảnh tham chiếu). '
                        'Thử lại bằng Pruna 8-step.\n\n') if any('non-finite' in t for t in tail) else ''
                self.state.update(status='error', error=hint + f'exit {code}\n' + '\n'.join(tail))

    def cancel(self):
        with self.lock:
            if self.state.get('status') == 'running' and self.proc:
                self.state['status'] = 'cancelled'
                self.proc.terminate()


def _pty_lines(master: int):
    buf = b''
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:  # EIO khi tiến trình con đóng terminal
            chunk = b''
        if not chunk:
            break
        buf += chunk
        *lines, buf = buf.split(b'\n')
        for line in lines:
            yield line.decode('utf-8', 'replace').rstrip('\r')
    os.close(master)
    if buf:
        yield buf.decode('utf-8', 'replace')


def save_refs(items: list, stamp: str) -> list[str]:
    """Mỗi phần tử: {'data': dataURL} (ảnh mới tải lên) hoặc {'ref': tên file đã có trong outputs/refs}."""
    if len(items) > MAX_REFS:
        raise ValueError(f'Tối đa {MAX_REFS} ảnh tham chiếu.')
    names = []
    for i, item in enumerate(items):
        if 'ref' in item:
            name = Path(str(item['ref'])).name
            if not (REF_DIR / name).is_file():
                raise ValueError(f'Không tìm thấy ảnh tham chiếu {name}.')
        else:
            raw = base64.b64decode(str(item['data']).split(',', 1)[-1])
            ext = 'png' if raw.startswith(b'\x89PNG') else 'jpg' if raw.startswith(b'\xff\xd8') else None
            if not ext:
                raise ValueError('Ảnh tham chiếu phải là PNG hoặc JPG.')
            name = f'{stamp}-{i + 1}.{ext}'
            (REF_DIR / name).write_bytes(raw)
        names.append(name)
    return names


def history() -> list[dict]:
    items = []
    for meta in sorted(OUTPUT_DIR.glob('*.json'), reverse=True)[:60]:
        try:
            items.append(json.loads(meta.read_text()))
        except (OSError, ValueError):
            pass
    return items


JOB = Job()
MODELS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self):
        if self.path == '/':
            self._send(200, PAGE.encode(), 'text/html; charset=utf-8')
        elif self.path == '/api/models':
            self._json(MODELS)
        elif self.path == '/api/status':
            self._json(JOB.snapshot())
        elif self.path == '/api/history':
            self._json(history())
        elif self.path.startswith('/outputs/'):
            path = self.path.split('?')[0]
            name = Path(path).name  # chỉ lấy tên file, chặn ../
            file = (REF_DIR if path.startswith('/outputs/refs/') else OUTPUT_DIR) / name
            ctype = {'.png': 'image/png', '.jpg': 'image/jpeg'}.get(file.suffix)
            if ctype and file.is_file():
                self._send(200, file.read_bytes(), ctype)
            else:
                self._send(404, b'not found', 'text/plain')
        else:
            self._send(404, b'not found', 'text/plain')

    def do_POST(self):
        if self.path == '/api/cancel':
            JOB.cancel()
            return self._json({'ok': True})
        if self.path != '/api/generate':
            return self._send(404, b'not found', 'text/plain')
        try:
            params = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            prompt = str(params['prompt']).strip()
            seed = int(params['seed'])
            size = params['size'] if params['size'] in SIZES else '1024x1024'
            model = next(m for m in MODELS if m['id'] == params['model'])
        except (ValueError, KeyError, StopIteration, TypeError):
            return self._json({'error': 'Tham số không hợp lệ.'}, 400)
        if not prompt:
            return self._json({'error': 'Prompt đang trống.'}, 400)
        try:
            refs = save_refs(list(params.get('refs') or []), datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
        except (ValueError, TypeError) as e:
            return self._json({'error': str(e) or 'Ảnh tham chiếu không hợp lệ.'}, 400)
        error = JOB.start(dict(prompt=prompt, seed=seed, size=size), model, refs)
        self._json({'error': error} if error else {'ok': True}, 409 if error else 200)


PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Image Local</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--text:#1d1d1f;--muted:#6b6b70;--line:#e2e0db;--accent:#c2410c}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--card:#212121;--text:#ececec;--muted:#9a9a9f;--line:#333;--accent:#fb923c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px;display:grid;grid-template-columns:380px 1fr;gap:20px}
@media (max-width:860px){main{grid-template-columns:1fr}}
h1{font-size:20px;margin:0 0 16px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
label{display:block;font-size:13px;color:var(--muted);margin:12px 0 4px}
select,textarea,input{width:100%;font:inherit;color:var(--text);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px}
textarea{min-height:140px;resize:vertical}.row{display:flex;gap:8px}.row>*{flex:1}
button{font:inherit;border:0;border-radius:8px;padding:10px 14px;cursor:pointer;background:var(--line);color:var(--text)}
button.primary{background:var(--accent);color:#fff;width:100%;margin-top:16px;font-weight:600}button:disabled{opacity:.5;cursor:default}
#status{margin-top:12px;font-size:14px;color:var(--muted);white-space:pre-wrap}.bar{height:6px;background:var(--line);border-radius:3px;margin-top:8px;overflow:hidden}
.bar>div{height:100%;width:0;background:var(--accent);transition:width .4s}
#result img{width:100%;border-radius:10px;display:block}#result .empty{aspect-ratio:1;display:grid;place-items:center;color:var(--muted);border:1px dashed var(--line);border-radius:10px}
#meta{font-size:13px;color:var(--muted);margin-top:8px}h2{font-size:15px;margin:24px 0 8px}
#drop{border:1px dashed var(--line);border-radius:8px;padding:10px;text-align:center;color:var(--muted);font-size:13px;cursor:pointer}
#drop.over{border-color:var(--accent);color:var(--accent)}
#refs{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin-top:8px}#refs:empty{display:none}
#refs div{position:relative}#refs img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block}
#refs button{position:absolute;top:2px;right:2px;padding:0 6px;font-size:12px;line-height:18px;background:rgba(0,0,0,.6);color:#fff;border-radius:9px}
#history{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:8px}
#history img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:8px;cursor:pointer;border:2px solid transparent}#history img:hover{border-color:var(--accent)}
</style></head><body><main>
<section><h1>Qwen Image Local</h1><div class="card">
<label for="model">Model</label><select id="model"></select>
<label for="prompt">Prompt</label><textarea id="prompt" placeholder='A lovely orange cat holding a sign that reads "HELLO"'></textarea>
<label>Ảnh tham chiếu (tùy chọn, tối đa 10) — gọi trong prompt là "image 1", "image 2"…; ảnh 1 quyết định khung hình</label>
<div id="drop">Kéo thả ảnh PNG/JPG vào đây hoặc bấm để chọn</div><input id="file" type="file" accept="image/png,image/jpeg" multiple hidden>
<div id="refs"></div>
<div class="row"><div><label for="seed">Seed</label><div class="row"><input id="seed" type="number" value="42"><button id="dice" title="Seed ngẫu nhiên" style="flex:0">🎲</button></div></div>
<div><label for="size">Kích thước</label><select id="size"></select></div></div>
<button id="go" class="primary">Tạo ảnh</button><button id="cancel" style="width:100%;margin-top:8px;display:none">Huỷ</button>
<div class="bar"><div id="bar"></div></div><div id="status">Sẵn sàng.</div></div></section>
<section><div id="result"><div class="empty">Ảnh sẽ hiện ở đây</div></div><div id="meta"></div>
<h2>Đã tạo</h2><div id="history"></div></section></main>
<script>
const $=id=>document.getElementById(id);let polling=null,lastShown=null;
// refs: {src: để hiển thị, data: dataURL ảnh mới} hoặc {src, ref: tên file đã lưu trên server}
let refs=[],models=[];
function preferRefModel(){const m=models.find(x=>x.for_refs);if(m&&refs.length===0)$('model').value=m.id}
function renderRefs(){$('refs').innerHTML='';refs.forEach((r,i)=>{const d=document.createElement('div');
 d.innerHTML=`<img src="${r.src}"><button title="Bỏ ảnh này">✕</button>`;d.querySelector('button').onclick=()=>{refs.splice(i,1);renderRefs()};$('refs').append(d)})}
function addFiles(files){if([...files].some(f=>/^image\\/(png|jpeg)$/.test(f.type)))preferRefModel();for(const f of files){if(!/^image\\/(png|jpeg)$/.test(f.type))continue;if(refs.length>=10)break;
 const rd=new FileReader();const slot={src:'',data:''};refs.push(slot);rd.onload=()=>{slot.src=slot.data=rd.result;renderRefs()};rd.readAsDataURL(f)}}
$('drop').onclick=()=>$('file').click();$('file').onchange=e=>{addFiles(e.target.files);e.target.value=''};
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');addFiles(e.dataTransfer.files)};
async function api(p,body){const r=await fetch(p,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});return r.json()}
function show(rec){$('result').innerHTML=`<img src="/outputs/${rec.file}?t=${Date.now()}">`;
 $('meta').textContent=`${rec.model_label} · seed ${rec.seed} · ${rec.size}`+(rec.refs&&rec.refs.length?` · ${rec.refs.length} ảnh tham chiếu`:'')+(rec.seconds?` · ${rec.seconds} s`:'')}
function fill(rec){refs=(rec.refs||[]).map(n=>({src:'/outputs/refs/'+n,ref:n}));renderRefs();$('prompt').value=rec.prompt;$('seed').value=rec.seed;$('size').value=rec.size;
 if([...$('model').options].some(o=>o.value===rec.model))$('model').value=rec.model;show(rec)}
async function loadHistory(){const items=await api('/api/history');$('history').innerHTML='';
 for(const rec of items){const img=document.createElement('img');img.src='/outputs/'+rec.file;img.title=rec.prompt;img.onclick=()=>fill(rec);$('history').append(img)}}
function busy(on){$('go').disabled=on;$('cancel').style.display=on?'block':'none'}
async function poll(){const s=await api('/api/status');
 if(s.status==='running'){busy(true);const pct=s.steps?Math.min(100,100*s.step/s.steps):0;$('bar').style.width=pct+'%';
  $('status').textContent=`${s.phase} — bước ${s.step}/${s.steps} — ${s.elapsed} s`;return}
 clearInterval(polling);polling=null;busy(false);
 if(s.status==='done'){$('bar').style.width='100%';$('status').textContent=`Xong trong ${s.seconds} s.`;
  if(lastShown!==s.image){lastShown=s.image;show({...s.record,seconds:s.seconds});loadHistory()}}
 else if(s.status==='error'){$('bar').style.width='0';$('status').textContent='Lỗi:\\n'+s.error}
 else if(s.status==='cancelled'){$('bar').style.width='0';$('status').textContent='Đã huỷ.'}}
$('go').onclick=async()=>{if(refs.some(r=>!r.src)){$('status').textContent='Đang đọc ảnh, thử lại sau giây lát.';return}
 const r=await api('/api/generate',{model:$('model').value,prompt:$('prompt').value,seed:$('seed').value,size:$('size').value,
  refs:refs.map(x=>x.ref?{ref:x.ref}:{data:x.data})});
 if(r.error){$('status').textContent=r.error;return}busy(true);if(!polling)polling=setInterval(poll,1000);poll()};
$('cancel').onclick=()=>api('/api/cancel',{});
$('dice').onclick=()=>{$('seed').value=Math.floor(Math.random()*2**31)};
(async()=>{models=await api('/api/models');for(const m of models)$('model').add(new Option(m.label,m.id));
 for(const s of ["""+','.join(f"'{s}'" for s in SIZES)+"""])$('size').add(new Option(s.replace('x',' × '),s));
 loadHistory();const s=await api('/api/status');if(s.status==='running'){polling=setInterval(poll,1000);poll()}})();
</script></body></html>"""


if __name__ == '__main__':
    REF_DIR.mkdir(parents=True, exist_ok=True)
    MODELS.extend(list_models())
    print('Models:', ', '.join(m['label'] for m in MODELS))
    print(f'Mở http://{HOST}:{PORT}  (Ctrl+C để dừng)')
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
