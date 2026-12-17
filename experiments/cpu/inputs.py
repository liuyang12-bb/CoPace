"""Image and text paths shared by calibration and the contention benchmark."""
import csv
from functools import lru_cache
from hashlib import sha1
import os
from pathlib import Path
import random

from .common import DATA, PHOTOS, TEXT, check, read, sha

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[name] = "1"

IMAGE = PHOTOS / "imagenette2/train"
SEED = 480404
B = 256
LEN = 1024
BLOCKS = 3


@lru_cache(maxsize=1)
def encoding(data_dir):
    """Use the hash-pinned GPT-2 vocabulary from the local tiktoken cache."""
    import tiktoken

    cache = data_dir / ".tiktoken"
    for item in read(DATA / "text_manifest.json")["encoding_files"]:
        name = sha1(item["url"].encode(), usedforsecurity=False).hexdigest()
        check(sha(cache / name) == item["sha256"], "GPT-2 vocabulary")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    enc = tiktoken.get_encoding("gpt2")
    check(enc.n_vocab == 50257 and enc.eot_token == 50256, "Unexpected GPT-2 vocabulary")
    return enc


def sources(smoke):
    photos=DATA/"jpeg_inventory.csv"
    check(read(DATA/"selection.json")["inventory_sha256"]==sha(photos),"inventory")
    with photos.open(encoding="utf-8-sig") as f:
        data={r["sha256"]:r["relative_path"] for r in csv.DictReader(f) if r["split"]=="train"}
    keys=sorted(data)
    random.Random(481903).shuffle(keys)
    # Reserve the first 18 blocks for earlier control sets and the training check.
    keys=keys[18*B:]
    random.Random(SEED).shuffle(keys)
    check(len(keys)>=BLOCKS*5*B+3*B,"not enough unique images")
    jobs={}
    for k,n in [("back",B),("warm",B),("smoke",B)] + [
           (str(b)+t,c*B) for b in range(1,BLOCKS+1) for t,c in [("pair",1),("quad",4)]]:
        taken,keys=keys[:n],keys[n:]
        jobs[k]=[data[x] for x in taken]
        if k in ("back","warm","smoke") or not smoke:
            for x in taken:
                check(sha(PHOTOS/data[x])==x,"JPEG digest")
    for name,h in read(DATA/"text_manifest.json")["prepared_sha256"].items():
        check(sha(TEXT/name)==h,"input text")
    return jobs


def pack(block,n):
    index=read(TEXT/"offsets.json")
    random.Random(SEED+block).shuffle(index)
    pos=off=0
    stream=[]
    for _ in range(n):
        seq=[]
        need=LEN+1
        while need:
            x=index[pos%len(index)]
            take=min(x[3]-off,need)
            seq.append((x,off,take))
            need-=take
            off+=take
            if off==x[3]:
                pos+=1
                off=0
        stream.append(seq)
    return stream


class Source:
    def __init__(self,jobs):
        import torch, numpy as np
        from torchvision import transforms as T
        from torchvision.datasets import ImageFolder
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.t=torch
        self.img=ImageFolder(str(IMAGE))
        mapping={str(Path(p).relative_to(PHOTOS)).replace(chr(92),"/"):i
                 for i,(p,y) in enumerate(self.img.samples)}
        self.ids={k:[mapping[p] for p in vs] for k,vs in jobs.items()}
        self.streams={b:pack(b,4*B) for b in range(1,BLOCKS+1)}
        self.tokens=np.memmap(TEXT/"tokens.i32",dtype="<i4",mode="r")
        self.text=(TEXT/"text.utf8").open("rb")
        self.enc=encoding(TEXT)
        self.aug={k:T.Compose([T.RandomResizedCrop(224,antialias=True),T.RandomHorizontalFlip()]
            +([T.AugMix()] if k=="augmix" else [])+[T.PILToTensor(),T.ConvertImageDtype(torch.float),
             T.Normalize((.485,.456,.406),(.229,.224,.225))]) for k in ("standard","augmix")}

    def config(self,case,meta,key,n):
        self.block,self.pipe,self.shape,*_=case
        self.n,self.meta,self.key=n,meta,key
        self.reads=0
        if self.shape!="text":
            self.img.transform=self.aug[self.pipe]

    def __len__(self):
        return self.n

    def __getitem__(self,i):
        if self.shape!="text":
            idx=self.ids[self.key][i]
            if self.meta:
                return i,self.img.targets[idx]
            self.t.random.default_generator.manual_seed(SEED+self.block*10000+i)
            x,y=self.img[idx]
            self.reads+=1
            return i,y,x
        toks=[]
        for (p,sz,base,n),off,take in self.streams[self.block][i]:
            if self.pipe=="online":
                self.text.seek(p)
                ids=self.enc.encode_ordinary(self.text.read(sz).decode("utf8"))+[self.enc.eot_token]
                check(len(ids)==n,"token count")
                toks.extend(ids[off:off+take])
            else:
                toks.extend(self.tokens[base+off:base+off+take].tolist())
        x=self.t.tensor(toks,dtype=self.t.long)
        self.reads+=1
        return i,x[1:],x[:-1]


def recv(c):
    check(c.poll(240),"process timeout")
    ans=c.recv()
    if isinstance(ans,tuple) and ans[0]=="error":
        raise RuntimeError(ans[1])
    return ans
