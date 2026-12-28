"""v4r: the night grade of the real rope (ROPEG x.33) was laid 3-7 px too wide, so the cloth beside the rope went black.
Works on the finished layers, CPU only: cumulative picture before/after the four actor layers -> scene linear (inverse of the final look) -> the grade is taken off the cloth,
the rope outline is unmixed again from the plate (real fibres) -> look -> the four layers are split again. Everything else is the approved v4.
ropefix.py test <out dir> <frames>      ropefix.py final <first> <last>"""
import sys,os,json,hashlib,cv2,numpy as np,torch,torch.nn.functional as TF
from concurrent.futures import ThreadPoolExecutor as TP
os.chdir('E:/GreenScreen_3D/AE/third');sys.path.insert(0,'../aep_v4');from split_v4 import enc,save,cut
from pathlib import Path as P
torch.set_num_threads(2);cv2.setNumThreads(2);Q=65535.;H,W=1080,1920
O=json.load(open('v4_layers/_order.json'));ACT=['actor','actor_muzzle','actor_shadow','actor_bounce'];K0=O.index('actor')
L3=np.array([.2126,.7152,.0722],'f4');GL=float((np.array([.5,.62,.7])*L3).sum()*.33);lum=lambda x:(x*L3).sum(-1)
sm=lambda t:(lambda u:u*u*(3-2*u))(np.clip(t,0,1));G=lambda x,s:cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REPLICATE)
LUT=torch.from_numpy(np.load('../early/agx.npy').astype('f4')).permute(3,0,1,2)[None]
grey=np.load('../early/agx.npy')[range(65),range(65),range(65)].mean(1).astype('f8');lg=np.linspace(-1,1,65)
def rd(n,i,root='v4_layers'):
    x=cv2.imread(f'{root}/{n}/{cut(i)}/{i:04d}.png',-1);assert x is not None,(n,i);return x[...,[2,1,0,3] if x.shape[2]==4 else [2,1,0]].astype('f4')/Q
def agl(l):return TF.grid_sample(LUT,torch.from_numpy(l.astype('f4'))[None,None],align_corners=True,mode='bilinear')[0,:,0].permute(1,2,0).numpy()
inv1=lambda D:np.interp(D,grey,lg).astype('f4')
def unagx(D):
    t=inv1(D);l=t.copy()
    for _ in range(14):l=np.clip(l+(t-inv1(agl(l))),-1,1)
    return np.exp2((l+1)*9.5-13)/1.25
def agx(x):return agl((np.clip((np.log2(np.maximum(x*1.25,2**-13))+13)/19,0,1)*2-1))
SD=.008;VC=np.array([.93,.99,1.07],'f4')
def toef(z):y=np.maximum(G(lum(z),3.),0)[...,None];return ((y+1e-5)/(y+SD))**.5*(1+(VC-1)*(SD*4/(y+SD*4)))
def untoe(g):
    z=g.copy()
    for _ in range(25):z=.5*z+.5*g/np.maximum(toef(z),.03)
    return z
def edges(i):
    """per row: outline of the tracked rope (left, right), nan where there is none"""
    cb=cv2.imread(f'grip_v4/patch168/mr/{i:04d}_cb.png',0).astype('f4')/255;l=np.full(H,np.nan);r=l.copy()
    for y in range(H):
        x=np.where(cb[y]>.5)[0]
        if len(x)>12:l[y],r[y]=x[0]-(cb[y,x[0]]-.5),x[-1]+(cb[y,x[-1]]-.5)
    ok=np.isfinite(l);yy=np.arange(H)
    if ok.sum()<60:return None
    w=np.median((r-l)[ok]);bad=ok&(np.abs(r-l-w)>.25*w);ok&=~bad                       # rows where something cuts the rope: taken from the rows around them
    f=lambda a:np.interp(yy,yy[ok],a[ok]);a,b=f(l),f(r);g=lambda a:cv2.GaussianBlur(a.astype('f4')[:,None],(1,0) if 0 else (1,31),6,borderType=cv2.BORDER_REPLICATE)[:,0];return g(a),g(b)
row=lambda a,x:cv2.remap(a.astype('f4'),x.astype('f4'),np.repeat(np.arange(x.shape[0],dtype='f4')[:,None],x.shape[1],1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
OF=np.arange(-15,4.01,.5)
def path(lp,e,s,wt):
    """real outline (sub-pixel) near e. s=-1 left, +1 right; offsets are positive outwards"""
    X=e[:,None]+s*OF[None];v=cv2.GaussianBlur(row(lp,X),(1,23),4.);w=row(wt,X);g=np.zeros_like(v);g[:,3:-3]=v[:,:-6]-v[:,6:];g=np.clip(g,0,1.)*w*np.linspace(.55,1.25,len(OF))[None]      # bright rope inside, dark cloth outside
    # the last pixel of the rope is the outermost strong step, not a groove between two strands
    best=OF[g.argmax(1)];c=g.max(1)>.3;yy=np.arange(H)
    d0=cv2.GaussianBlur(np.interp(yy,yy[c],medf(best[c],41)).astype('f4')[:,None],(1,0),25)[:,0] if c.sum()>40 else np.full(H,-5.)
    C=-g+.004*np.minimum((OF[None]-d0[:,None])**2,60);n=len(OF);A=C[0].copy();B=np.zeros((H,n),'i4');st=np.abs(np.arange(n)[:,None]-np.arange(n)[None])*.07
    for y in range(1,H):t=A[None]+st;B[y]=t.argmin(1);A=t.min(1)+C[y]
    k=np.zeros(H,'i4');k[-1]=A.argmin()
    for y in range(H-1,0,-1):k[y-1]=B[y,k[y]]
    return e+s*cv2.GaussianBlur(OF[k].astype('f4')[:,None],(1,23),3.5)[:,0],float(np.median(d0)),g.max(1)
def medf(a,n):
    p=np.pad(a,n//2,'edge');return np.median(np.lib.stride_tricks.sliding_window_view(p,n),-1)
def grade_mask(i):
    m=cv2.imread(f'grip_v4/patch168/mr/{i:04d}_out.png',0).astype('f4')/255;p=f'grip_v4/patch168/rope/{i:04d}.png'
    if os.path.exists(p):n=cv2.imread(p,0).astype('f4')/255;u=np.clip((np.arange(H,dtype='f4')-{139:560.,114:600.}.get(i,500.))/20,0,1)[:,None];m=m*(1-u)+n*u
    return m
SK=[]
def geometry(i,pa):
    e=edges(i)
    if e is None:return None
    p=cv2.imread(f'platef/{i:04d}.png',-1).astype('f4');p=(p/257 if p.max()>300 else p)[...,::-1]/255;pl=p**2.2;m=grade_mask(i);g=pl[...,1];yy=np.arange(H)
    green=G(sm((p[...,1]-np.maximum(p[...,0],p[...,2])-.02)/.06),.8);sw=np.clip(cv2.dilate(green,np.ones((3,3),'u1'))*1.5,0,1);sol=(1-sm(cv2.dilate(green,np.ones((3,5),'u1'))*1.3))*sm((pa-.8)/.18);lp=np.log(p[...,1]+.05)
    # start line: end of the old grade mask on each side (it follows the rope everywhere, only too wide). Its lumps and the slanted ends under hand, sleeve and head are taken out
    c=(e[0]+e[1])/2;w=float(np.median(e[1]-e[0]));xx=np.arange(W,dtype='f4')[None];al=np.zeros((H,W),'f4');S=[];l=np.full(H,np.nan);r=l.copy();cc=c.copy()
    for y in range(H):
        q=np.flatnonzero(np.diff(np.r_[0,(m[y]>.5).astype('i1'),0]));best=0
        for x0,x1 in zip(q[::2],q[1::2]):
            v=min(x1,c[y]+w/2+22)-max(x0,c[y]-w/2-22)
            if v>best and x1-x0>10:best=v;l[y],r[y]=x0,x1-1
    for s,q in((-1,l),(1,r)):
        ok=np.isfinite(q)
        if ok.sum()<40:q=c+s*w/2+4*s;ok=np.ones(H,bool)
        f=medf(np.interp(yy,yy[ok],q[ok]),41);f=cv2.GaussianBlur(f.astype('f4')[:,None],(1,0),5)[:,0];slope=np.abs(np.gradient(f));flat=cv2.GaussianBlur(sm((1.3-slope)/.5).astype('f4')[:,None],(1,0),3)[:,0]
        E,d0,st=path(lp,f,s,sol);S.append((s,E,s*(xx-E[:,None]),d0,flat))
    c=(S[0][1]+S[1][1])/2
    for s,E,d,d0,_ in S:
        side=(s*(xx-c[:,None])>=0);v=lambda a,lo,hi:cv2.GaussianBlur(row(a,E[:,None]+s*np.linspace(lo,hi,5)[None]).mean(1)[:,None],(1,13),2.2)
        R=v(g,-6.,-3.5);C=v(g,4.,7.);k=sm((R/(C+1e-4)-1.5)/1.);a=np.clip((g-C)/np.maximum(R-C,1e-4),0,1);an=sm(.5-d/5.);a=a*k+an*(1-k);a=np.maximum(a,sm((.25-d)/1.75));t=sm((5.5-d)/2.);a=a*t
        al[side]=a[side]
    # rows where forest, not cloth, is beside the rope stay as they are
    # a gap of the screen between rope and sleeve (cloth again within 16 px): where the key left it nearly closed it is shade of the sleeve; where forest shows in v4 it stays
    S2=[];slit=np.zeros((H,W),'f4')
    for s,E,d,*_ in S:
        q=sol*(d>1);b=np.zeros_like(q)
        for k in range(2,17,2):b=np.maximum(b,np.roll(q,-s*k,1))
        slit=np.maximum(slit,sw*sm(cv2.erode(cv2.dilate(b,np.ones((9,1),'u1')),np.ones((5,1),'u1'))*1.2)*sm(d/1.5)*(d<30))
    slit*=sm((pa-.45)/.4)*cv2.dilate((m>.1).astype('f4'),np.ones((3,3),'u1'));sol=np.maximum(sol,slit)
    for s,E,d,d0,flat in S:
        o=row(sol,E[:,None]+s*np.arange(2.,6.)[None]).min(1);pr=row(p[...,0],E[:,None]+s*np.arange(4.,13.)[None]).mean(1);pb=row(p[...,2],E[:,None]+s*np.arange(4.,13.)[None]).mean(1);skin=cv2.dilate((sm((pr-.22)/.08)*sm((pr-pb-.06)/.05)).astype('f4')[:,None],np.ones((31,1),'u1'));o=cv2.erode(o[:,None],np.ones((9,1),'u1'))*skin+cv2.erode(o[:,None],np.ones((5,1),'u1'))*(1-skin)
        if 304<=i<=318 and s>0:      # the lit forehead: v4 has the right outline there and no black line, so it stays
            lit=(sm((pr-.42)/.1)*sm((pr-pb-.12)/.08)).astype('f4')[:,None];lit[560:]=0;o=o*(1-cv2.GaussianBlur(cv2.dilate(lit,np.ones((45,1),'u1')),(1,0),4))
        # bare forearm, fingers and the trigger hand: same, v4 stays
        hr=(0,235) if i<205 else None;h2=(770,925) if 172<=i<=204 else None
        for h in(hr,h2):
            if h:
                lit=(sm((pr-.33)/.08)*sm((pr-pb-.08)/.06)).astype('f4')[:,None];lit[:h[0]]=0;lit[h[1]:]=0;o=o*(1-np.clip(cv2.GaussianBlur(cv2.dilate(lit,np.ones((45,1),'u1')),(1,0),4),0,1))
        S2.append((s,E,d,d0,flat,cv2.GaussianBlur(o,(1,0),1.5)[:,0]));SK.append((skin,S2[-1][-1]))
    # slanted end of the rope under sleeve and hand: distance to the old mask in two dimensions
    f=f'grip_v4/mask/{i:04d}.png';v=cv2.imread(f) if os.path.exists(f) else None;arm=np.zeros((H,W),'f4')
    if v is not None:arm=G(cv2.dilate((v[...,1:].max(2)>127).astype('f4'),np.ones((25,25),'u1')),3.)
    d2=2.5-cv2.distanceTransform((m>.5).astype('u1'),cv2.DIST_L2,5)
    return dict(S=S2,c=c,al=al,m=m,sol=sol,xx=xx,p=pl,slit=slit,arm=arm,d2=d2)
def fix(z,g):
    """z: scene linear picture with the graded rope. Takes the grade off the cloth, puts cloth and rope together again along the real outline"""
    m,al,sol,xx,p=g['m'],g['al'],g['sol'],g['xx'],g['p'];Y=np.maximum(lum(z),1e-7);near=np.zeros(z.shape[:2],'f4');rope=np.zeros(z.shape[:2],'f4');c=g['c']
    for s,E,d,*_ in g['S']:near=np.maximum(near,((d>0)&(d<34)).astype('f4'))
    edge=cv2.dilate(((m>.03)&(m<.97)).astype('u1'),np.ones((3,3),'u1')).astype('f4')                          # the half-graded pixels at the end of the old mask
    bad=np.maximum(edge,(g['slit']>.05).astype('f4'));ok=(1-bad)*sol*near*(al<.03)
    q=(m<.03)*ok+1e-6;n5=G(q,5.);n14=G(q,14.);ref=(G(z*q[...,None],5.)+.02*G(z*q[...,None],14.))/(n5+.02*n14)[...,None];yr=np.maximum(lum(ref),1e-7);chroma=ref/yr[...,None]
    yu=Y/(1-m*(1-GL));u=(m>.97)*ok                                                       # the grade taken off
    big=G(yu*u,4.)/np.maximum(G(u.astype('f4'),4.),1e-3);k=np.where(big>1e-7,np.clip(yr/np.maximum(big,1e-7),.45,1.08),1.);yu=yu*(1+(k-1)*(m>.5))      # light of the axolotl was tied to the same mask: level follows the cloth beside it, relief is its own
    hd=ok+1e-6;pg=p[...,1]+.004;n=G(hd,1.8)+.01*G(hd,5.);v=lambda a:(G(a*hd,1.8)+.01*G(a*hd,5.))/n;soft=sm(G(bad,.6)*1.6);det=np.clip(pg/np.maximum(v(pg),1e-5),.7,1.5)*(1-g['slit'])+g['slit'];yu=yu*(1-soft)+v(yu)*det*soft      # level of both neighbours, texture of the plate
    f=np.maximum(sm(m/.25),soft)[...,None];cl=z*(1-f)+chroma*yu[...,None]*f;cl=cl*(1-.3*g['slit'][...,None]);out=z.copy()
    for s,E,d,_,flat,cloth_ in g['S']:
        side=(s*(xx-c[:,None])>=0);v3=lambda a,lo,hi:np.dstack([cv2.GaussianBlur(row(a[...,j],E[:,None]+s*np.linspace(lo,hi,5)[None]).mean(1)[:,None],(1,9),1.4) for j in range(3)])
        ins=cv2.GaussianBlur(row(m,E[:,None]-s*np.array([[4.,6.,8.]])).min(1)[:,None],(1,9),2.);w=sm((ins-.4)/.5)*sol*(flat*cloth_)[:,None]
        A=v3(z,-6.,-4.);C=v3(cl,4.,7.5);t=sm((5.-d)/2.)[...,None];cloth=cl*(1-t)+C*t;t=sm((d+5.5)/2.)[...,None];ro=z*(1-t)+A*t
        mix=al[...,None]*ro+(1-al[...,None])*cloth;w=(w*(d<30)*(d>-7))[...,None];o=z*(1-w)+mix*w
        # slanted end
        w2=(sol*g['arm']*((1-flat)*cloth_)[:,None]*(d<30)*(m>.02))[...,None];a2=sm(.5-g['d2']/4.)[...,None];o2=a2*z+(1-a2)*cl;o=o*(1-w2)+o2*w2;t=np.clip(G(cv2.dilate((m>.02).astype('f4'),np.ones((5,5),'u1')),.8),0,1)[...,None];o=z*(1-t)+o*t;out[side]=o[side]
    return out
def split(B,D,a):
    d=D-B;n=np.where(np.abs(d).max(2)<1/Q,0,np.maximum(-d/np.maximum(B,1e-6),d/np.maximum(1-B,1e-6)).max(2));A=np.clip(np.ceil(np.maximum(n,a)*Q-1e-3)/Q,0,1)[...,None];P_=np.minimum(np.rint(np.maximum(D-B*(1-A),0)*Q)/Q,A);return np.dstack([P_,A])
def run(i,pool,out,lay=None,dbg=False):
    Y=dict(zip(O+['grain_add','grain_sub'],pool.map(lambda n:rd(n,i),O+['grain_add','grain_sub'])));old=cv2.imread(f'v4_3p/{i:04d}.png')
    D=np.zeros((H,W,3),'f8');st=[]
    for n in O:
        if Y[n][...,3].any():D=D*(1-Y[n][...,3:])+Y[n][...,:3]
        if n in ACT:st.append(D.astype('f4'))
        if n==O[K0-1]:base=D.copy()
    c0=D;pa=Y['actor'][...,3];g=geometry(i,pa)
    if g is None:new,info=old.copy(),'no rope';YN={}
    else:
        x0=int(max(0,g['c'].min()-90));x1=int(min(W,g['c'].max()+90));x0-=x0%2;cr=lambda a:a[:,x0:x1]
        gc=dict(S=[(s_,E-x0,cr(d),d0,fl,cl_) for s_,E,d,d0,fl,cl_ in g['S']],c=g['c']-x0,xx=cr(g['xx'])-x0,**{k:cr(g[k]) for k in('al','m','sol','p','slit','arm','d2')})
        def one(Dk):
            z=untoe(unagx(Dk));n=fix(z,gc).astype('f4');f=lambda q:agx(q*toef(q));return np.clip(Dk+f(n)-f(z),0,1)
        ns=list(pool.map(one,[cr(q) for q in st]));B=cr(base);YN={}
        for n,Dk,o in zip(ACT,ns,st):                                                          # only the columns around the rope are worked on, the rest of every layer is the v4 file
            q=Y[n].astype('f8');q[:,x0:x1]=split(B,Dk.astype('f8'),cr(Y[n])[...,3] if n=='actor' else np.zeros(Dk.shape[:2]));YN[n]=q;y=cr(q);B=B*(1-y[...,3:])+y[...,:3]
        D=B
        for n in O[O.index(ACT[-1])+1:]:y=cr(Y[n]).astype('f8');D=D*(1-y[...,3:])+y[...,:3]
        gr=(Y['grain_add']-Y['grain_sub']);new=old.copy();new[:,x0:x1]=np.clip(np.rint((D+cr(gr))*255),0,255).astype('u1')[...,::-1];chk=np.clip(np.rint((c0+gr)*255),0,255).astype('u1')[...,::-1]
        df=np.abs(new.astype('i4')-old).max(2);ys,xs=np.where(df>1);info=f"rebuild err {int(np.abs(chk.astype('i4')-old).max())} offsets L {g['S'][0][3]:+.1f} R {g['S'][1][3]:+.1f} changed px {len(xs)} max {df.max()} box {(xs.min(),ys.min(),xs.max(),ys.max()) if len(xs) else None}"
    P(out).mkdir(parents=True,exist_ok=True);cv2.imwrite(f'{out}/{i:04d}.png',new,[cv2.IMWRITE_PNG_COMPRESSION,2])
    if lay:
        for n in ACT:
            t=P(f'{lay}/{n}/{cut(i)}/{i:04d}.png')
            if n in YN and YN[n] is not Y[n]:save(t,enc(np.rint(np.clip(YN[n],0,1)*Q).astype('u2')))
            else:save(t,P(f'v4_layers/{n}/{cut(i)}/{i:04d}.png').read_bytes())
    print(i,info,flush=True);return g
if __name__=='__main__':
    with TP(6) as pool:
        if sys.argv[1]=='test':
            for i in map(int,sys.argv[3].split(',')):run(i,pool,sys.argv[2])
        else:
            for i in range(int(sys.argv[2]),int(sys.argv[3])+1):
                if not os.path.exists(f'v4r_3p/{i:04d}.png'):run(i,pool,'v4r_3p','v4r_layers')
