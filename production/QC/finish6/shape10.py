"""v7: additional actor key and negative fill in linear light using the production normals.
The 16-bit premultiplied actor plate stays separate from the animal, effects, rope and background.
Exec from project root. The existing v6 compositor reads this through ACT. No grading the movie file.
"""
import numpy as np, cv2 as cv, os, sys, csv, json, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
P=Path('E:/GreenScreen_3D')
T=P/'AE/third'
track=np.loadtxt(P/'Relight/track.csv',skiprows=1,delimiter=',')
rows={int(r['frame']):r for r in csv.DictReader((T/'actorlight7/frames.csv').open(encoding='utf-8-sig'))}
assert len(rows)==304
def cut(i):return 0 if i<72 else 100 if i<260 else 288
def sm(x,a,b):
 t=np.clip((x-a)/(b-a),0,1)
 return t*t*(3-2*t)
def light(i,A,strength=1.):
    # The estimated normal field is already smooth. Filter it in image space once,
    # normalizing by coverage so that a dark border can't generate its own highlight.
    area=cv.boundingRect((A[:,:,3]>500).astype('u1'))
    x,y,w,h=area
    if not w:return A.copy(),[0]*6
    x=max(0,x-10);y=max(0,y-10);w=min(1920-x,w+20);h=min(1080-y,h+20)
    S=np.s_[y:y+h,x:x+w]
    b=A[S];alpha=b[...,3].astype('f')/65535
    c=np.minimum(1,b[...,:3].astype('f')/np.maximum(b[...,3:],1300))
    l=c[:,:,0]*.0722+c[:,:,1]*.7152+c[:,:,2]*.2126
    # Large-scale local illumination, with texture/pores kept out of the lighting mask
    sz=(max(1,w//4),max(1,h//4))
    down=lambda m:cv.resize(m,sz,interpolation=cv.INTER_AREA)
    up=lambda m:cv.resize(m,(w,h),interpolation=cv.INTER_LINEAR)
    ga=lambda m,r:cv.GaussianBlur(m,(0,0),r)
    mask=down(sm(alpha,.20,.90))
    def avg(m,s):return ga(m,s)/(ga(mask,s)+.0001)
    ll=down(l*sm(alpha,.20,.90))
    base=up(avg(ll,1.20))
    broad=up(avg(ll,10.5))
    N=np.load(T/f'normals/{i:04d}.npz')['n'].astype('f')/127
    n=cv.resize(N,(1920,1080),interpolation=cv.INTER_LINEAR)[S]
    g=ga(down(n*alpha[...,None]),1.8)
    g=g/np.maximum(.12,np.sqrt(np.sum(g*g,axis=2,keepdims=True)))
    # Elevated blue-white sky key from screen right. A small return on the opposite side.
    incidence=up((.77 if i<288 else -.68)*g[...,0]-(.61 if i<288 else .71)*g[...,1]-.19*g[...,2])
    k=sm(incidence,-.19,.91)
    x0,y0=track[i,3:5]
    u,v=np.ogrid[y:y+h,x:x+w]
    rad=((u.astype('f')-y0+9)/238)**2+((v.astype('f')-x0)/201)**2
    face=1-sm(rad,.40,2.2)
    # The spot at the crown and muzzle is already painted into the other layers.
    # Roll off bright pixels, rather than flattening eyes, teeth, speculars or flashes.
    bright=(1-sm(l,.385,.74))*(1-.42*sm(l,.285,.475))
    m=sm(alpha,.06,.86)*sm(l,.016,.091)*bright
    local=np.tanh((base-broad)/.093)
    # Midtone contrast around a low pivot, subtle negative fill under the jaw.
    curve=np.tanh((base-.202)/.101)
    relief=.73*curve+.46*local
    dim=(1-k)**2
    key=1.07*k-.56*dim
    hot=1-.64*sm(broad,.27,.45)
    t=.17 if i in (194,195) else .1 if i in (193,196) else 0.
    if i>=288: key=.89*k-.38*dim; relief*=.88
    stops=(relief+(key+.05)*hot)*(.78+.22*face)*(1-t)
    stops+=.13*np.tanh((l-base)/.068)*sm(base,.05,.16)
    stops=np.clip(stops,-1.30,1.64)*strength
    # Keep the original chroma in the main light, cool the narrow sky reflections slightly.
    gain=np.exp2(stops*m)
    sheen=sm(incidence,.53,.96)*m*strength*hot
    gain3=gain[...,None]*(1+sheen[...,None]*np.float32([.068,.025,-.028]))
    # Weak reflected leaf light opposing the key. Keep the blue sky, eyes and gold practicals.
    glint=sm(l,.315,.51)*(1-sm(np.ptp(c,axis=2),.058,.15))
    guard=ga(cv.dilate(glint,np.ones((5,5),'u1')),1.5)
    warm=sm(c[...,2]-c[...,1],.085,.24)
    bounce=sm(alpha,.12,.88)*sm(l,.017,.086)*(1-sm(l,.33,.64))
    bounce*=(.66+.34*(1-k))*(1-.92*guard)*(1-.68*warm)
    bounce*=1-.58*sm((c[...,1]-c[...,2]),.076,.20)
    gain3*=1+bounce[...,None]*np.float32([-.060,.193,-.119])
    linear=np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4)
    o=linear*gain3
    o=np.where(o<.0031308,o*12.92,np.maximum(o,0)**(1/2.4)*1.055-.055)
    R=A.copy()
    R[S][...,:3]=np.minimum(np.rint(o*b[...,3:]),b[...,3:]).clip(0,65535).astype('uint16')
    R[S][m==0]=b[m==0]
    facepix=(face>.58)&(alpha>.94)
    mets=[]
    for a in [b,R[S]]:
        d=cv.cvtColor(a,cv.COLOR_BGRA2GRAY)[facepix]
        mets+=list(np.round(np.percentile(d,[15,50,90])/257,2)) if d.size else [0]*3
    return R,mets
def bake(i,tag,strength):
    p=T/rows[i]['path'];b=p.read_bytes()
    assert hashlib.sha1(b).hexdigest()==rows[i]['sha1']
    a=cv.imdecode(np.frombuffer(b,'u1'),-1)
    q=T/f'{tag}/actor/{cut(i)}/{i:04d}.png';q.parent.mkdir(parents=True,exist_ok=True)
    assert not q.exists(),q
    out,m=light(i,a,strength)
    assert np.array_equal(a[...,3],out[...,3])
    assert np.all(out[...,:3]<=out[...,3:])
    data=cv.imencode('.png',out,[cv.IMWRITE_PNG_COMPRESSION,1])[1]
    with q.open('xb') as g:g.write(data)
    return [i,str(q.relative_to(T)),hashlib.sha1(data).hexdigest()]+m
if __name__=='__main__':
    tag=sys.argv[1];ids=sorted(rows) if sys.argv[2]=='all' else list(map(int,sys.argv[2].split(',')))
    strength=float(sys.argv[3]);n=int(sys.argv[4])
    start=time.time();d=T/tag;d.mkdir(parents=True,exist_ok=True)
    with (d/'frames.csv').open('x',newline='') as f,ThreadPoolExecutor(n) as pool:
        z=csv.writer(f);z.writerow(['frame','file','sha1','old_p15','old_median','old_p90','new_p15','new_median','new_p90'])
        for k,r in enumerate(pool.map(lambda i:bake(i,tag,strength),ids)):
            z.writerow(r);f.flush()
            if k%12==0 or len(ids)<20 or k==len(ids)-1: print(k+1,r[0],round(time.time()-start,2),flush=True)
