"""Host monotonic timeline. Never stores pixels."""
import json, time, queue, threading, zipfile
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from unittest.mock import patch
from collections import Counter
from functools import wraps
import numpy as np

clock = time.perf_counter

class Log:
    def __init__(self, root='local/rollout_logs'):
        self.path=Path(root)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.path.mkdir(parents=True)
        self.q=queue.Queue(16384)
        self.stop=threading.Event()
        self.zero=clock()
        self.lost=0
        self.error=None

    def event(self, kind, **fields):
        try: self.q.put_nowait(dict(t_ms=round((clock()-self.zero)*1000,3),event=kind,**fields))
        except Exception: self.lost+=1

    def writer(self):
        try:
            with (self.path/'events.jsonl').open('w',encoding='utf8') as f:
                last=clock()
                while True:
                    item=self.q.get()
                    if item is None: break
                    f.write(json.dumps(item,default=str)+'\n')
                    if clock()-last>.25:
                        f.flush()
                        last=clock()
        except Exception as exc: self.error=str(exc)

    def pulse(self):
        prev=clock()
        while not self.stop.wait(.010):
            now=clock()
            if now-prev>.025: self.event('scheduler_gap',gap_ms=(now-prev)*1000)
            prev=now

    def __enter__(self):
        self.threads=[threading.Thread(target=f,daemon=True) for f in (self.writer,self.pulse)]
        for t in self.threads:t.start()
        print('LOG:',self.path.resolve(),flush=True)
        return self

    def __exit__(self, typ, exc, tb):
        if exc:self.event('exit_error',error=str(exc))
        self.stop.set()
        self.threads[1].join(1)
        try:
            self.q.put(None,timeout=2)
            self.threads[0].join(5)
            if self.error or self.threads[0].is_alive():raise RuntimeError(self.error or 'writer timeout')
            self.report()
        except Exception as err: print('Log incomplete:',repr(err), self.path)

    def report(self):
        stats={}
        counts=Counter()
        errors=[]
        with (self.path/'events.jsonl').open(encoding='utf8') as f:
            for line in f:
                r=json.loads(line)
                counts[r['event']]+=1
                if 'error' in r: errors.append(r['error'])
                for key,v in r.items():
                    if key.endswith('_ms') and key!='t_ms' and isinstance(v,(float,int)):
                        stats.setdefault(r['event']+'.'+key,[]).append(v)
        lines=[str(dict(counts)),f'dropped={self.lost}','metric  p50  p95  max (ms)']
        for k,v in stats.items():
            lines.append(k+'  '+'  '.join(f'{n:.2f}' for n in np.percentile(v,[50,95,100])))
        lines+=errors[-4:]
        summary='\n'.join(lines)
        (self.path/'summary.txt').write_text(summary,encoding='utf8')
        out=self.path.parent/(self.path.name+'.zip')
        with zipfile.ZipFile(out,'w',8) as z:
            for p in self.path.iterdir():z.write(p,p.name)
        print(summary,'\nLOG ZIP:',out.resolve(),flush=True)

    def capture(self, original):
        def stream(*a,**kw):
            prev=None
            source=original(*a,**kw)
            try:
                for row in source:
                    fid,us,host,_=row
                    fields=dict(fid=fid,device_us=us,arrival_s=host-self.zero,copy_ms=(clock()-host)*1000)
                    if prev:
                        fields.update(id_delta=fid-prev[0],device_ms=(us-prev[1])/1000,host_ms=(host-prev[2])*1000)
                    prev=(fid,us,host)
                    self.event('ximea',**fields)
                    yield row
            except Exception as e:
                self.event('capture_error',error=str(e))
                raise
            finally:source.close()
        return stream

    def pairs(self,original):
        def read(x,w,discard):
            t=clock()
            scene,wrist=x.latest,w.latest
            base=dict(x_id=scene[0] if scene else None,x_age_ms=(t-scene[2])*1000 if scene else None,
                      wrist_age_ms=(t-wrist[0])*1000 if wrist else None,attempt=getattr(w,'attempt',None))
            def reset():
                self.event('queue_reset')
                discard()
            try:ts,raw,hand=original(x,w,reset)
            except Exception as e:
                self.event('camera_fault',**base,wait_ms=(clock()-t)*1000,error=str(e))
                raise
            now=clock()
            self.event('pair',**base,wait_ms=(now-t)*1000,scene_s=ts-self.zero,wrist_s=hand[0]-self.zero,
                       skew_ms=abs(ts-hand[0])*1000)
            return ts,raw,hand
        return read

    def timed(self,fn,kind):
        @wraps(fn)
        def call(*a,**kw):
            start=clock()
            try:out=fn(*a,**kw)
            except Exception as e:
                self.event(kind+'_error',error=str(e),duration_ms=(clock()-start)*1000)
                raise
            end=clock()
            try:
                fields={}
                if kind in ('observe','send'):
                    fields['positions']={k:float(v) for k,v in out.items() if k.endswith('.pos')}
                    if kind=='send':fields['requested']={k:float(v) for k,v in a[0].items()}
                self.event(kind,start_s=start-self.zero,duration_ms=(end-start)*1000,**fields)
            except Exception:self.lost+=1
            return out
        return call

    @contextmanager
    def cameras(self):
        from . import cameras, rollout_rgb
        with patch.object(cameras,'capture',self.capture(cameras.capture)), patch.object(rollout_rgb,'fresh_pair',self.pairs(rollout_rgb.fresh_pair)), patch.object(cameras,'scene_rgb',self.timed(cameras.scene_rgb,'rgb')):
            yield
