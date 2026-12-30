"""Build an offline experiment and check its independent JavaScript scores in Node."""

import json
import subprocess
from pathlib import Path

import numpy as np

from collective.data import mnist
from seed import SHORT, features, weights

HERE = Path(__file__).resolve().parent
ENGINE = r"""
const key=__KEY__, pixels=__PIXELS__;
const W=Array.from({length:10},(_,i)=>Array.from(key,c=>
 Number(BigInt.asIntN(64, BigInt(c.charCodeAt(0))**BigInt(i+11)))/2**63));
function diff(a,step) {
 const out=new Float64Array(784);
 for(let p=0;p<784;p++) {
   const n=Math.floor(p/step)%28;
   out[p]=n===0?a[p+step]-a[p]:n===27?a[p]-a[p-step]:(a[p+step]-a[p-step])/2;
 }
 return out;
}
const bases=Array.from({length:54},(_,j)=>{
 const group=Math.floor(j/6),u=Math.floor(group/3),v=group%3;
 const sign=j%6<3?1:-1, phase=2*Math.PI*(j%3)/3;
 const basis=new Float64Array(4*784);
 for(let p=0;p<784;p++){
   const x=p%28,y=Math.floor(p/28), a=2*Math.PI*(x*u/54+y*v/28);
   const scale=(x===0||x===27?1:2)/Math.sqrt(3);
   const b=scale*Math.cos(a+phase),c=scale*Math.cos(a+2*phase);
   basis.set([(1+sign)*scale*Math.cos(a),b,sign*b+c,sign*c],4*p);
 }
 return basis;
});
function measure(X) {
 const dx=diff(X,1),dy=diff(X,28),yy=diff(dy,28),yx=diff(dy,1),xx=diff(dx,1);
 const f=bases.map(b=>{
   let sum=0;
   for(let p=0;p<784;p++) if(X[p]) {
     sum+=X[p]*(b[4*p]*(dx[p]-dy[p])+b[4*p+1]*yy[p]+b[4*p+2]*yx[p]+b[4*p+3]*xx[p]);
   }
   return sum;
 });
 const T=(f[53]-f[52])/2;
 const s=W.map(w=>w.reduce((a,c,i)=>a+c*f[i],0));
 return {f,T,s};
}
const X=pixels.map(z=>z/255), base=measure(X);
const beta=W.map(w=>w[53]-w[52]);
function cut(row,col,amount){
 const z=X.map((v,p)=>Math.abs(p%28-col)<=2&&Math.abs(Math.floor(p/28)-row)<=2?v*(1-amount):v);
 const q=measure(z), t=beta.map(b=>b*(q.T-base.T));
 const modes=[base.s,q.s,base.s.map((v,k)=>v+t[k]),q.s.map((v,k)=>v-t[k]),base.s.map((v,k)=>v-beta[k]*base.T)];
 const blocks=Array.from({length:9},(_,j)=>q.f.slice(j*6,j*6+6).reduce((s,v,i)=>{
   const p=j*6+i;return s+(v-base.f[p])*(W[7][p]-W[9][p]);
 },0));
 return {z,modes,blocks,dt:q.T-base.T};
}
function winner(s){return s.indexOf(Math.min(...s));}
function gap(s){return s[7]-s[9];}
"""


def build():
    x = mnist(3770, 3771)[0][0]
    engine = ENGINE.replace("__KEY__", json.dumps(SHORT.decode())).replace(
        "__PIXELS__", json.dumps(x.ravel().tolist())
    )
    # All supported cut centers and two fractional intensities at each border.
    points = [[r, c, 1.0] for r in range(2, 26) for c in range(2, 26)]
    points += [[r, c, t] for r in (2, 14, 25) for c in (2, 9, 25) for t in (0.37, 0.8)]
    check = (
        engine
        + "\nconsole.log(JSON.stringify("
        + json.dumps(points)
        + ".map(p=>cut(...p).modes)))"
    )
    actual = json.loads(subprocess.check_output(["node", "-"], text=True, input=check))
    w = weights(SHORT).T / float(2**63)
    expected = []
    scale = 9072 / np.sqrt(3)
    f = features(x / 255)[:54] * scale
    b = w[53] - w[52]
    s = f @ w
    for row, col, t in points:
        y = x / 255
        y[row - 2 : row + 3, col - 2 : col + 3] *= 1 - t
        g = features(y)[:54] * scale
        delta = (g - f)[52:54]
        d = b * (delta[1] - delta[0]) / 2
        expected.append([s, g @ w, s + d, g @ w - d, s - b * (f[53] - f[52]) / 2])
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.0)
    print(
        "Largest absolute score discrepancy",
        np.abs(np.subtract(actual, expected)).max(),
    )
    text = (HERE / "experiment.template").read_text().replace("__ENGINE__", engine)
    (HERE / "experiment.html").write_text(text)


if __name__ == "__main__":
    build()
