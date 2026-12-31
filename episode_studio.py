"""Run from the SO101 repository. No robot or camera connections."""
import argparse,base64,csv,html,io,json,math,secrets,shutil,subprocess,tempfile,threading,webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
from studio_export import export,ff
import pyarrow.parquet as pq
from so101_act.kinematics import RobotFK

names='shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper'.split()
def tables(p):
    for f in sorted(p.glob('**/*.parquet')):
        yield from pq.read_table(f).to_pylist()

class Studio:
    def __init__(self,p):
        self.p=p.resolve()
        self.plan=p/'studio'/'trim.json'
        info=json.loads((p/'meta/info.json').read_text('utf8'))
        if info['fps']!=30: raise ValueError('30 Hz kayıt gerekli')
        fk=RobotFK(p/'d50/settings')
        self.meta={r['episode_index']:r for r in tables(p/'meta/episodes')}
        self.rows=[[] for _ in self.meta]
        self.cfg={}
        for n in names:
            m=fk.mapping[n]
            a=m['scale_rad_per_unit']*(fk.fit['gripper_gain'] if n=='gripper' else 1)
            self.cfg[n]=[math.degrees(a),math.degrees(m['offset_rad'])+fk.fit['offset_deg'][n],*np.degrees(fk.model.joint(m['joint']).range).tolist()]
        self.csv=io.StringIO()
        w=csv.writer(self.csv)
        w.writerow(['episode','frame','time_s']+[k+'_'+n for k in ['state','action'] for n in names]+[k+'_'+i+'_mm' for k in ['gripper_origin','moving_jaw_origin','D50_center'] for i in 'xyz']+['model_range_exceeded'])
        for r in sorted(tables(p/'data'),key=lambda x:(x['episode_index'],x['frame_index'])):
            e,i=r['episode_index'],r['frame_index']
            if i!=len(self.rows[e]): raise ValueError('Eksik kare')
            q,a=([r[k][info['features'][k]['names'].index(n+'.pos')] for n in names] for k in ['observation.state','action'])
            t,R=fk.poses(dict(zip([n+'.pos' for n in names],q)))['moving_jaw_so101_v1']
            b=fk.data.body('base')
            pts=[b.xmat.reshape(3,3).T@(fk.data.body(n).xpos-b.xpos) for n in ['base','shoulder','upper_arm','lower_arm','wrist','gripper','moving_jaw_so101_v1']]
            pts=np.array(pts+[t+R@fk.fit['mount_translation_m']])*1000
            flags=','.join(n for n,v in zip(names,q) for k,h,l,u in [self.cfg[n]] if not l-.0000573<=k*v+h<=u+.0000573)
            self.rows[e].append([q,a,pts.round(4).tolist(),flags])
            w.writerow([e,i,i/30,*q,*a,*pts[5:].flat,flags])
        if not self.rows or any(len(r)!=self.meta[j]['length'] or len(r)<2 for j,r in enumerate(self.rows)): raise ValueError('Bölüm uzunluğu uyuşmuyor')
        self.lock=threading.Lock()
    def page(self):
        s=Path(__file__).with_name('episode_studio.html').read_text('utf8')
        for k,v in [('DATA',self.rows),('CFG',self.cfg),('CSV',self.csv.getvalue().splitlines()),('SOURCE',self.p.name)]:
            s=s.replace('@'+k+'@',json.dumps(v,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
        return s.encode()
    def validate(self,o):
        if o['source']!=self.p.name or o['fps']!=30 or len(o['episodes'])!=len(self.rows):raise ValueError('Kayıt uyuşmuyor')
        for j,x in enumerate(o['episodes']):
            x.setdefault('reviewed',x['start']!=0 or x['end_inclusive']!=len(self.rows[j])-1)
            if type(x['reviewed']) is not bool:raise ValueError('Kontrol durumu geçersiz')
            if type(x.get('excluded',False)) is not bool: raise ValueError('Geçersiz bölüm seçimi')
            a,b=x['start'],x['end_inclusive']
            if x['episode']!=j or type(a)!=int or type(b)!=int or not 0<=a<=b<len(self.rows[j]):raise ValueError('Geçersiz kare aralığı')
        return o
    def write(self,o):
        body=json.dumps(self.validate(o),indent=2)
        with self.lock:
            self.plan.parent.mkdir(exist_ok=True)
            if self.plan.exists():
                self.validate(json.loads(self.plan.read_text('utf8')))
                shutil.copyfile(self.plan,self.plan.with_suffix('.previous.json'))
            with tempfile.NamedTemporaryFile(mode='w',dir=self.plan.parent,delete=False) as f:f.write(body)
            Path(f.name).replace(self.plan)
    def video(self,e):
        args=[]
        r=self.meta[e]
        for cam in ['environment','wrist']:
            k='observation.images.'+cam
            def field(n):return r['videos/'+k+'/'+n]
            path=self.p/'videos'/k/('chunk-%03d'%field('chunk_index'))/('file-%03d.mp4'%field('file_index'))
            args+=['-ss',str(round(field('from_timestamp')*30)/30),'-i',str(path)]
        args+=['-filter_complex','[0:v]setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[b];[a][b]hstack=shortest=1','-frames:v',str(len(self.rows[e])),'-an']
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'preview.mp4'
            try:
                ff(args+['-c:v','libx264','-preset','veryfast','-g','15','-pix_fmt','yuv420p',str(out)])
            except ValueError:
                out=Path(d)/'preview.webm'
                ff(args+['-c:v','libvpx','-deadline','realtime','-b:v','2400k',str(out)])
            return out.read_bytes(),'video/'+out.suffix[1:]

def run(parent):
    folders=sorted({p.parent.parent for p in parent.glob('*/meta/info.json')}|({parent} if (parent/'meta/info.json').exists() else set()),reverse=True)
    if not folders:raise SystemExit('Kayıt bulunamadı. --parent ile kayıt klasörünü seçin.')
    token=secrets.token_hex(20)
    cache={}
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,post):
            try:
                host='127.0.0.1:'+str(self.server.server_port)
                if self.headers.get('Host')!=host or (post and self.headers.get('Origin')!='http://'+host):return self.send_error(403)
                path=self.path.split('/')
                if path[1]!=token:return self.send_error(404)
                typ='text/html; charset=utf-8'
                if path[2]=='' and not post:
                    body=('<meta charset=utf-8><style>body{margin:8%;background:#09131e;color:white;font:18px system-ui}a{color:#76e0c9;display:block;padding:18px;background:#142638;margin:8px}</style><h1>SO-101 · Kayıt seç</h1>'+''.join(f'<a href="{j}/view">{html.escape(p.name)}</a>' for j,p in enumerate(folders))).encode()
                else:
                    j=int(path[2])
                    with lock:
                        if j not in cache:cache.clear();cache[j]=Studio(folders[j])
                        s=cache[j]
                    op=path[3]
                    if post:
                        if op not in ('trim','export'):return self.send_error(404)
                        size=int(self.headers['Content-Length'])
                        if not 0<size<2000000:raise ValueError('Boyut')
                        o=json.loads(self.rfile.read(size))
                        if op=='trim':s.write(o);body=b'ok'
                        else:
                            with s.lock:
                                if not s.plan.exists() or s.validate(json.loads(s.plan.read_text('utf8')))!=o:
                                    raise ValueError('Önce bu seçimi kaydedin.')
                                body=export(s,o).encode()
                                typ='text/plain; charset=utf-8'
                    elif op=='view':body=s.page()
                    elif op=='trim':
                        if not s.plan.exists():return self.send_error(404)
                        body=json.dumps(s.validate(json.loads(s.plan.read_text('utf8')))).encode();typ='application/json'
                    elif op=='video':body,typ=s.video(int(path[4]))
                    else:return self.send_error(404)
                self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):return
            except Exception as err:
                print(repr(err))
                self.send_response(400);self.send_header('Content-Type','text/plain; charset=utf-8');self.end_headers()
                self.wfile.write(str(err).encode())
        def do_GET(self):self.reply(False)
        def do_POST(self):self.reply(True)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        url=f'http://127.0.0.1:{server.server_port}/{token}/'
        print(url,flush=True);webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent',type=Path,default=Path('local/datasets'))
    run(parser.parse_args().parent.resolve())
