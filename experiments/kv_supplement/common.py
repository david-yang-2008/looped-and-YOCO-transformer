from pathlib import Path
import os, csv, json, datetime as dt, time, hashlib, statistics, math
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts'
DATA=ROOT/'DLOPT9'/'data'
ZONE=dt.timezone(dt.timedelta(hours=8))
def now():return dt.datetime.now(ZONE)
def stamp():return now().isoformat(timespec='seconds')
def read(p,default=None):
    try:return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default
def atomic(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    s=data if isinstance(data,str) else json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)
    tmp.write_text(s,encoding='utf8')
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)
def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
    return h.hexdigest()
def csvrows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
BASE={r['variant']:r for r in csvrows(DATA/'experiments.csv')}
CORE='loop loop_norm yoco_tied yoco replay'.split()
WINS=['local_last','local_first']
