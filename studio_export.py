"""Export selected 30 Hz SO101 LeRobot v3 episodes without modifying the source."""
import datetime,json,shutil,subprocess,tempfile
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

def ff(args):
    exe=shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe=imageio_ffmpeg.get_ffmpeg_exe()
    r=subprocess.run([exe,'-nostdin','-loglevel','error',*args],capture_output=True)
    if r.returncode:
        raise ValueError(r.stderr.decode(errors='replace')[-600:] or 'FFmpeg başarısız')
    return r.stdout

def stats(x):
    x=np.asarray(x,dtype=np.float64).reshape(len(x),-1)
    d={k:getattr(x,k)(axis=0).tolist() for k in ('mean','std','min','max')}
    d.update({f'q{q:02}':np.percentile(x,q,axis=0).tolist() for q in (1,10,50,90,99)})
    return dict(d,count=[len(x)])

def rgb(hist):
    d={'count':[int(hist[0].sum())]}
    for h in hist:
        a=np.flatnonzero(h)/255.
        prob=h[h>0]/h.sum()
        m=np.dot(prob,a)
        for key,val in dict(min=a[0],max=a[-1],mean=m,std=np.sqrt(prob@((a-m)**2)),**{f'q{q:02}':a[np.searchsorted(prob.cumsum(),q/100)] for q in (1,10,50,90,99)}).items():
            d.setdefault(key,[]).append([[float(val)]])
    return d

def clip(studio,ep,key,start,n,out):
    v=studio.meta[ep]
    def col(k):return v[f'videos/{key}/{k}']
    src=studio.p/'videos'/key/('chunk-%03d'%col('chunk_index'))/('file-%03d.mp4'%col('file_index'))
    f=round(30*col('from_timestamp'))+start
    out.parent.mkdir(parents=True,exist_ok=True)
    ff(['-ss',f'{f/30:.9f}','-i',str(src),'-frames:v',str(n),'-an','-c:v','libx264','-crf','16','-preset','veryfast','-g','2','-pix_fmt','yuv420p',str(out)])
    # Decode the exported frames to count them and estimate RGB statistics.
    raw=ff(['-i',str(out),'-vf','scale=80:60:flags=neighbor','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    if len(raw)!=n*80*60*3:raise ValueError('Video kare sayısı uyuşmuyor')
    return np.array([np.bincount(c,minlength=256) for c in np.frombuffer(raw,np.uint8).reshape(-1,3).T])

def export(s,plan):
    s.validate(plan)
    keep=[x for x in plan['episodes'] if not x.get('excluded')]
    if not keep:raise ValueError('Bölüm seçilmedi')
    p=s.p
    info=json.loads((p/'meta/info.json').read_text('utf8'))
    if info['codebase_version']!='v3.0':raise ValueError('LeRobot v3.0 gerekli')
    dest=p.parent/'training'
    dest.mkdir(exist_ok=True)
    target=dest/(p.name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root=Path(tmp)/'ready'
        meta=root/'meta'
        (meta/'episodes/chunk-000').mkdir(parents=True)
        shutil.copyfile(p/'meta/tasks.parquet',meta/'tasks.parquet')
        shutil.copytree(p/'d50/settings',root/'d50/settings')
        table=pa.concat_tables([pq.read_table(f) for f in sorted((p/'data').glob('*/*.parquet'))]).sort_by('index')
        codes=pq.read_schema(next((p/'meta/episodes').glob('*/*.parquet')))
        rows=[];eps=[];total=0
        hist={k:np.zeros((3,256),np.int64) for k,v in info['features'].items() if v['dtype']=='video'}
        for j,x in enumerate(keep):
            old=x['episode'];a=x['start'];b=x['end_inclusive']+1;n=b-a
            if n<2:raise ValueError('En az iki kare seçin')
            r=s.meta[old].copy()
            parts=table.slice(r['dataset_from_index']+a,n).to_pylist()
            if len(parts)!=n:raise ValueError('Eksik veri')
            for i,z in enumerate(parts):
                if (z['episode_index'],z['frame_index'])!=(old,a+i):raise ValueError('Kare sırası')
                z.update(episode_index=j,frame_index=i,index=total+i,timestamp=i/30)
            r.update(episode_index=j,length=n,dataset_from_index=total,dataset_to_index=total+n)
            for k in ('meta/episodes','data'):
                r[k+'/file_index']=r[k+'/chunk_index']=0
            def put(k,d):
                for u,v in d.items():r[f'stats/{k}/{u}']=v
            for k in table.column_names:put(k,stats([z[k] for z in parts]))
            for k in hist:
                chunk,file=divmod(j,info['chunks_size'])
                out=root/info['video_path'].format(video_key=k,chunk_index=chunk,file_index=file)
                h=clip(s,old,k,a,n,out)
                hist[k]+=h;put(k,rgb(h))
                for u,v in dict(chunk_index=chunk,file_index=file,from_timestamp=0.,to_timestamp=n/30).items():r[f'videos/{k}/{u}']=v
                info['features'][k]['info'].update({'video.crf':16,'video.preset':'veryfast','video.video_backend':'ffmpeg'})
            logs=(p/f'd50/ep_{old:06}.jsonl').read_bytes().splitlines()[a:b]
            if len(logs)!=n:raise ValueError('D50 kayıtları eksik')
            (root/f'd50/ep_{j:06}.jsonl').write_bytes(b'\n'.join(logs)+b'\n')
            rows.extend(parts);eps.append(r);total+=n
        out=root/'data/chunk-000/file-000.parquet'
        out.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),out)
        pq.write_table(pa.Table.from_pylist(eps,schema=codes),meta/'episodes/chunk-000/file-000.parquet')
        info.update(total_frames=total,total_episodes=len(eps),splits={'train':f'0:{len(eps)}'})
        st={k:stats([r[k] for r in rows]) for k in table.column_names}
        st.update({k:rgb(h) for k,h in hist.items()})
        for f,o in [(meta/'info.json',info),(meta/'stats.json',st),(root/'d50/selection.json',plan)]:
            f.write_text(json.dumps(o,indent=2,allow_nan=False),'utf8')
        if pq.read_metadata(out).num_rows!=total:raise ValueError('Parquet')
        root.rename(target)
    return str(target)
