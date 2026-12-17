"""Collect the DP clocks and additional loader traces for AP validation."""
import argparse
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

from .affinity import bind, physical_groups, select_cpus, psutil
from .common import ROOT, PHOTOS, OUT, check, save, stamp, sha, sources_used
from .inputs import B, SEED, Source, recv, sources
from .protocol import calibration_matrix, route


def rank_worker(c,jobs,initial):
    try:
        bind([initial])
        src=Source(jobs)
        from torch.utils.data import DataLoader,DistributedSampler
        c.send(("up",os.getpid()))
        while True:
            msg=c.recv()
            if msg is None:
                break
            case,role,key,n=msg
            rank,node,cpu,replicas,part,fields,meta=role
            bind([cpu])
            src.config(case,meta,key,n)
            sample=DistributedSampler(src,num_replicas=replicas,rank=part,shuffle=False,drop_last=True)
            batch=DataLoader(src,sampler=sample,batch_size=8,num_workers=0,drop_last=True)
            c.send("ready")
            check(c.recv()=="go","go")
            begin=time.perf_counter_ns()
            c0=time.process_time_ns()
            ids=[]
            labels=[]
            marks=[]
            for item in batch:
                ids.extend(item[0].tolist())
                if case[2]=="text":
                    x,y=item[2],item[1]
                    for a,b in zip(x.numpy(),y.numpy()):
                        marks.append(sha256(a.tobytes()+b.tobytes()).hexdigest()[:16])
                else:
                    labels.extend(item[1].tolist())
                    if not meta:
                        for a in item[2][:,:,::32,::32].numpy():
                            marks.append(sha256(a.tobytes()).hexdigest()[:16])
            used=time.process_time_ns()-c0
            stop=time.perf_counter_ns()
            c.send(dict(rank=rank,node=node,affinity=psutil.Process().cpu_affinity(),
                        pid=os.getpid(),fields=fields,metadata=meta,ids=ids,labels=labels,
                        sha16=marks,reads=src.reads,begin=begin,end=stop,cpu_ns=used))
    except BaseException:
        c.send(("error",traceback.format_exc()))
        raise
    finally:
        c.close()


def other(c,cpu,paths,count):
    try:
        bind([cpu])
        from PIL import Image
        c.send(("up",os.getpid()))
        while True:
            offset=c.recv()
            if offset is None:
                break
            while not c.poll():
                with Image.open(PHOTOS/paths[(offset+count.value)%len(paths)]) as f:
                    img=f.convert("RGB").resize((224,224),Image.Resampling.BILINEAR)
                    _=img.tobytes()
                count.value+=1
            check(c.recv()=="stop","peer stop")
            c.send(psutil.Process().cpu_affinity())
    except BaseException:
        c.send(("error",traceback.format_exc()))
        raise
    finally:
        c.close()


def trial(case,cs,others,cpus,smoke=False,warm=False):
    block,pipe,shape,cores,peers,path=case
    n=32 if smoke or warm else (B if shape=="pair" else 4*B)
    key="warm" if warm else "smoke" if smoke else str(block)+shape
    roles=route(case,cpus)
    ranks=cs[:len(roles)]
    for c,role in zip(ranks,roles):
        c.send((case,role,key,n))
    check(all(recv(c)=="ready" for c in ranks),"ready")
    active=others if peers else []
    for i,(c,t) in enumerate(active):
        t.value=0
        c.send(29*i)
    wait=time.monotonic()+30
    while any(t.value<3 for c,t in active):
        check(time.monotonic()<wait,"peer warmup")
        time.sleep(.04)
    initial=[t.value for c,t in active]
    start=time.perf_counter_ns()
    for c in ranks:
        c.send("go")
    entries=[recv(c) for c in ranks]
    steps=[t.value-v for (c,t),v in zip(active,initial)]
    for c,t in active:
        c.send("stop")
    for i,(c,t) in enumerate(active):
        check(recv(c)==[cpus[i//2]] and steps[i]>0,"inactive peer")
    hashes={}
    targets={}
    for r,(_,_,cpu,f,j,_,meta) in zip(entries,roles):
        ids=r["ids"]
        check(r["affinity"]==[cpu] and ids==list(range(j,n,f)),"sampler")
        check(start<=r["begin"]<r["end"] and r["reads"]==len(r["sha16"])==(0 if meta else len(ids)),"clock")
        for k,v in zip(ids,r["sha16"]):
            check(hashes.setdefault(k,v)==v,"mismatched decode")
        for k,v in zip(ids,r["labels"]):
            check(targets.setdefault(k,v)==v,"mismatched label")
    check(len(hashes)==n and (shape=="text" or len(targets)==n),"coverage")
    stamp_hash=sha256(str((sorted(hashes.items()),sorted(targets.items()))).encode()).hexdigest()
    duration=(max(r["end"] for r in entries)-start)*1e-9
    return dict(case=case,n=n,content=stamp_hash,rank_data=entries,start=start,
                elapsed=duration,rate=n/duration,peer_images=steps,completed=stamp())

def run(out,smoke):
    from importlib.metadata import version
    out.mkdir(exist_ok=True,parents=True)
    check(not any(out.iterdir()),"Need an empty output folder")
    allowed=psutil.Process().cpu_affinity()
    groups=physical_groups(allowed)
    cpus=select_cpus(groups,3,"physical")
    jobs=sources(smoke)
    seq=calibration_matrix(smoke)
    inputs=sources_used("profile")
    plan=dict(start=stamp(),smoke=smoke,python=sys.version,seed=SEED,cpus=cpus,groups=groups,
        versions={k:version(k) for k in ("torch","torchvision","numpy","pillow","psutil","tiktoken")},
        trials=seq,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        photos={k:sha256("\n".join(v).encode()).hexdigest() for k,v in jobs.items()})
    save(out/"plan.json",plan)
    ctx=mp.get_context("spawn")
    pool=[]
    cs=[]
    back=[]
    def add(func,*args):
        c,s=ctx.Pipe()
        proc=ctx.Process(target=func,args=(s,*args),daemon=True)
        proc.start()
        s.close()
        pool.append((c,proc))
        return c
    seconds=time.monotonic()
    print("Boot",len(seq),plan["versions"],cpus,flush=True)
    seen={}
    try:
        for i in range(4):
            cs.append(add(rank_worker,jobs,cpus[i//2]))
        for i in range(4):
            t=ctx.RawValue("i",0)
            back.append((add(other,cpus[i//2],jobs["back"],t),t))
        for c,p in pool:
            check(recv(c)==("up",p.pid),"startup")
        bind([cpus[-1]])
        for pipe,shape in [("standard","quad"),("augmix","quad"),("online","text"),("tokens","text")]:
            trial((1,pipe,shape,1,0,"dp"),cs,back,cpus,warm=True)
        print("Ready",round(time.monotonic()-seconds,1),flush=True)
        with (out/"trials.jsonl").open("x",encoding="utf8",newline="\n") as f:
            for i,case in enumerate(seq,1):
                r=trial(case,cs,back,cpus,smoke=smoke)
                key=(case[0],case[2],case[1] if case[2]!="text" else "text")
                check(seen.setdefault(key,r["content"])==r["content"],"consistency")
                f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
                f.flush()
                print(i,*case,round(r["rate"],2),round(time.monotonic()-seconds,2),flush=True)
    finally:
        for c,p in pool:
            if p.is_alive():
                try:
                    c.send(None)
                except OSError:
                    pass
        for c,p in pool:
            p.join(20)
            c.close()
        bind(allowed)
    check(all(p.exitcode==0 for _,p in pool),"worker exits")
    check(all(sha(ROOT/f)==v for f,v in plan["inputs"].items()),"source changed")
    save(out/"complete.json",dict(stop=stamp(),seconds=time.monotonic()-seconds,trials=len(seq),
        plan=sha(out/"plan.json"),log=sha(out/"trials.jsonl")))
    print("Complete",len(seq))


if __name__=="__main__":
    mp.freeze_support()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=None)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.out or OUT / ("profile-smoke" if args.smoke else "profile"), args.smoke)
