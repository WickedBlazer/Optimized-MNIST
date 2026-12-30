"""Decode all scores into spatial fields. Coordinates are (row y, column x)."""
import numpy as np

CODE = b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"
W = (np.array(list(CODE), dtype=np.int64)**np.arange(11,21)[:, None]) / float(2**63)
BETA = W[:,53] - W[:,52]
Y, X = np.indices((28,28))
H = np.where((X==0)|(X==27), 0.5, 1.)
PHASE = 2*np.pi*(X/27+Y/14)
SINE = np.sin(PHASE)
# Scores and features below scaled by 9072/sqrt(3), images on [0,1].
# Thus T = sum H sin(phase) image (Dy-Dx)^2 image.
def fields(weights=W):
    """Coefficients of I * (Dx-Dy)I, I*Dyy I, I*Dyx I, I*Dxx I."""
    u,v,b,r = np.indices((3,3,2,3)).reshape(4,-1,1,1)
    phase = 2*np.pi*(X*u/54 + Y*v/28)
    sign = (-1.)**b
    c0,c1,c2 = [2*H/np.sqrt(3)*np.cos(phase + j*r*2*np.pi/3) for j in range(3)]
    basis = np.stack([(1+sign)*c0, c1, sign*c1+c2, sign*c2],axis=1)
    return np.einsum('ij,jabc->iabc',weights, basis, optimize=True)

K = fields()


def derivatives(a):
    return np.gradient(a,axis=(-2,-1))


def maps(a):
    """Batch of 4 exact fields, corresponding first derivative approximation, and T."""
    y,x = derivatives(a)
    yy,yx = derivatives(y)
    xy,xx = derivatives(x)
    exact = np.stack([a*(x-y), a*yy, a*(yx+xy)/2, a*xx],axis=1)
    approx = np.stack([a*(x-y), -y*y, -y*x, -x*x],axis=1)
    t = (H*SINE*a*(yy-xy-yx+xx)).sum(axis=(-2,-1))
    return exact, approx, t


def score(m, kernel=K):
    return m.reshape(len(m),-1) @ kernel.reshape(len(kernel),-1).T
