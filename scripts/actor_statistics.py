"""Count every currently annotated ego/vehicle/walker without model-specific caps."""
import argparse, gzip, json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def scan(route):
    hist=Counter();top=[];errors=[];classes=Counter()
    for path in (Path(route)/'anno').glob('*.json.gz'):
        try:
            with gzip.open(path,'rt') as f:anno=json.load(f)
            actors={str(a['id']):a for a in anno['bounding_boxes'] if a['class'] in ['ego_vehicle','vehicle','walker']}
            n=len(actors);hist[n]+=1;c=Counter(a['class'] for a in actors.values());classes.update(c)
            top.append({'route':Path(route).name,'frame':path.name,'actors_including_ego':n,**dict(c)})
            top=sorted(top,key=lambda x:x['actors_including_ego'],reverse=True)[:5]
        except Exception as e:errors.append({'file':str(path),'error':str(e)})
    return dict(hist),top,errors,dict(classes)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();routes=sorted(x.parent for x in a.data_root.glob('*/anno') if x.is_dir())
    hist=Counter();top=[];errors=[];classes=Counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,(h,t,e,c) in enumerate(pool.map(scan,map(str,routes)),1):
            hist.update(h);classes.update(c);top=sorted(top+t,key=lambda x:x['actors_including_ego'],reverse=True)[:10];errors+=e
            if i%100==0:print(f'{i}/{len(routes)} routes; {sum(hist.values())} frames; max {max(hist,default=0)}',flush=True)
    total=sum(hist.values());ordered=sorted(hist.items())
    def quantile(q):
        cumulative=0
        for n,count in ordered:
            cumulative+=count
            if cumulative>=total*q:return n
    report={'definition':'Unique current ego_vehicle/vehicle/walker IDs; includes ego; no distance or capacity cap. History is built for these current IDs.',
            'routes':len(routes),'frames':total,'max':max(hist,default=0),
            'mean':sum(n*c for n,c in hist.items())/total if total else None,
            'percentiles':{str(q):quantile(q/100) for q in [50,90,95,99]},
            'actor_observations_by_class':dict(classes),'top_frames':top,'histogram':dict(sorted(hist.items())), 'errors':errors}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['histogram','errors']},indent=2),flush=True)

if __name__=='__main__':main()
