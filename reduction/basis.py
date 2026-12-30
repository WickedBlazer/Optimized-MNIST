"""Independent coordinates of the 54 features and full-image projections."""
import numpy as np
from model import X,Y,H,fields,maps,W

def expansion(size):
    """F = E @ z. 43 works for any border, 42 for zero first-derivative DC."""
    assert size in (42,43)
    keep=([0,1,3] if size==43 else [0,3])+[i for i in range(6,54) if i%6!=5]
    E=np.zeros((54,size))
    E[keep]=np.eye(size)
    if size==42:E[1]=-.5*E[0]
    E[2]=E[1]
    E[4]=E[5]=-.5*E[3]
    for j in range(11,54,6): E[j]=-E[j-1]-E[j-2]
    return np.array(keep),E

def encode(f,size):
    idx,E=expansion(size)
    return f[...,idx], W@E

def extract(images,block=256):
    return np.vstack([maps_feature(images[i:i+block]) for i in range(0,len(images),block)])

B=fields(np.eye(54)).reshape(54,-1)
def maps_feature(x):
    return maps(x)[0].reshape(len(x),-1)@B.T
