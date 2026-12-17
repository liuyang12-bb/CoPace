"""Deterministic, independently auditable trial orders. Standard library only."""
import random

SIZES = {"standard": 576, "augmix": 192, "online": 3072, "tokens": 12288}
LEVELS = (1, 2, 3, 4, 6, 8)
SEED = 424021
BATCH = 8
NS = 10**9


def matrix(smoke=False):
    if smoke:
        return [(1, pipe, 2, 16) for pipe in SIZES]
    cases = []
    for block in range(1, 4):
        group = [(block, p, k, n) for p, n in SIZES.items() for k in LEVELS]
        random.Random(SEED + block).shuffle(group)
        cases.extend(group)
    return cases


def calibration_matrix(smoke=False):
    result=[]
    rng=random.Random(480404)
    for block in range(1,(1 if smoke else 3)+1):
        tests=[]
        for pipe in ("standard","augmix"):
            for cores in (1,2):
                for path in ("dp","label","full"):
                    tests.append((pipe,"pair",cores,0,path))
            for peers in ((0,2) if pipe=="augmix" else (0,)):
                for path in ("dp","label","spread"):
                    tests.append((pipe,"quad",1,peers,path))
        for pipe in ("tokens","online"):
            for path in ("dp","full"):
                tests.append((pipe,"text",1,0,path))
        if smoke:
            tests=[v for v in tests if v[1]=="text" or (v[1]=="pair" and v[0]=="standard" and v[2]==1)
                   or (v[1]=="quad" and v[3]==2)]
        rng.shuffle(tests)
        result.extend((block,*v) for v in tests)
    return result


def route(case,cpus):
    block,pipe,shape,cores,peers,path=case
    world=4 if shape=="quad" else 2
    dp=world if path=="dp" else world//2
    roles=[]
    for rank in range(world):
        node=0 if shape=="pair" else rank//(world//2)
        cpu=cpus[rank if shape=="pair" and cores==2 else node]
        if path=="spread":
            part,stage=divmod(rank,2)
        else:
            stage,part=divmod(rank,dp)
        fields="both" if path=="dp" else ("inputs" if not stage else "labels")
        metadata=stage and path in ("label","spread")
        roles.append((rank,node,cpu,dp,part,fields,bool(metadata)))
    return roles
