"""Third-person compositor, scene linear.  third_comp.py <frames|a:b> [outdir]   env SAVE=1 writes layers
Order: still 3D plate (projected with the solve) < running falls < fog/shafts < ship < living plants < far swarm < hero leaves < actor, rope, axolotl < hearts < near swarm < lens leaves"""
import sys,os,math,time,numpy as np,cv2 as cv
sys.argv_=sys.argv[:];A=sys.argv[1:];sys.argv=['pov_comp.py','A','72']
E='E:/GreenScreen_3D/AE/early/';sys.path.insert(0,E)
import torch,torch.nn.functional as TF
# ---- layer audit: every optional file the compositor looks for is recorded (found / not found / actually read), nothing is skipped silently
import pathlib as _pl,re as _re,json as _jsn
LYR={};_CUR=[-1];_pe0=_pl.Path.exists;_npl0=np.load;_imr0=cv.imread
def _lk(p):
    s=str(p).replace('\\','/');s=s.split('GreenScreen_3D/')[-1];return _re.sub(r'\d{4}(?=\.\w+$)','####',s)
def _pex(self,*a,**k):
    r=_pe0(self,*a,**k)
    if 'GreenScreen_3D' in str(self).replace('\\','/'):LYR.setdefault(_lk(self),[set(),set(),set()])[0 if r else 1].add(_CUR[0])
    return r
def _npl(f,*a,**k):
    if isinstance(f,(str,_pl.Path)):LYR.setdefault(_lk(f),[set(),set(),set()])[2].add(_CUR[0])
    return _npl0(f,*a,**k)
def _imr(f,*a,**k):
    LYR.setdefault(_lk(f),[set(),set(),set()])[2].add(_CUR[0]);return _imr0(f,*a,**k)
_pl.Path.exists=_pex;np.load=_npl;cv.imread=_imr
def _rng(s):
    s=sorted(x for x in s if x>=0);o=[];
    for x in s:
        if o and x==o[-1][1]+1:o[-1][1]=x
        else:o.append([x,x])
    return ' '.join(f'{a}' if a==b else f'{a}-{b}' for a,b in o) or '-'
def _miss(i):return [k for k,v in LYR.items() if i in v[1]]
def _lyr_report(out,ids):
    ids=list(ids);L=['layer file | read frames | found (probed) | NOT FOUND'];bad=[]
    for k in sorted(LYR):
        f,m,r=LYR[k];st=(-1 in f or -1 in r) and not any(x>=0 for x in f|m|r)
        L.append(f"{k} | {'static' if st and not m else _rng(r)} | {'static' if st and not m else _rng(f)} | {('static MISSING' if -1 in m else '')+' '+_rng(m) if m else '-'}")
        if m:bad.append(f"{'MISSING LAYER' if not f and not r else 'layer with no file in some frames'} {k}: frames {_rng(m)}{' (NEVER FOUND)' if not f and not r else ''}")
    (TH/'logs').mkdir(exist_ok=True);p=TH/'logs'/f"layers_{out.name}_{ids[0]:04d}-{ids[-1]:04d}.txt";open(p,'w',encoding='utf8').write('\n'.join(L+['']+bad))
    _jsn.dump({k:[sorted(x) for x in v] for k,v in LYR.items()},open(str(p)[:-4]+'.json','w'))
    print('\n'.join(bad) if bad else 'ALL LAYER FILES FOUND',flush=True);print('LAYER REPORT',p,flush=True)

src=open(E+'pov_comp.py',encoding='utf8').read().split("coc=lambda")[0]
exec(src.replace("OUT=E/","OUT_=E/"));from pathlib import Path          # shared: T, sm, gauss, disc, fill, noise
E=Path(E);R3=E.parents[1];TH=R3/'AE/third';P3=TH/'plates3';PL=E/'plates'
LUT=T(np.load(E/'agx.npy')).permute(3,0,1,2)[None]
def agx(x):l=((torch.log2(x.clamp(min=2**-13))+13)/19).clamp(0,1)*2-1;return TF.grid_sample(LUT,l.permute(1,2,0)[None,None],align_corners=True,mode='bilinear')[0,:,0]
grey=np.load(E/'agx.npy')[np.arange(65),np.arange(65),np.arange(65)].mean(1);gx=np.exp2(np.linspace(-13,6,65));gx[0]=0;gt=T(np.interp(np.arange(256)/255,grey,gx))
over=lambda b,f:b*(1-f[3:])+f[:3]
def img(d,i):
    f=R3/d/f'{i:04d}.png'
    if not f.exists():return None
    v=cv.imread(str(f),-1);v=(v/257.).round().astype('u1') if v.dtype==np.uint16 else v;return torch.as_tensor(v,device=dev).permute(2,0,1)[[2,1,0,3]]
def disp(d,i):                                   # display-referred CG layer -> scene linear, premultiplied
    v=img(d,i)
    if v is None:return None
    a=v[3:].float()/255;return torch.cat([gt[v[:3].long()]*a,a])
def lin(v):x=v.float()/255;return torch.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)
def npz(p):
    if not p.exists():return None,None,(0,1,0,1)
    q=np.load(p);b=q['border'] if 'border' in q else (0,1,0,1);return T(np.nan_to_num(q['rgba'].astype('f4'))).permute(2,0,1).clamp(0,40),T(np.nan_to_num(q['z'].astype('f4'),posinf=1e4)),b
cam=np.loadtxt(R3/'Camera/camera_360.csv',skiprows=1,delimiter=',');HM=cam[:,-9:].reshape(-1,3,3);trk=np.loadtxt(R3/'Relight/track.csv',skiprows=1,delimiter=',')
LT=np.load(E/'life_T.npz');B3=np.load(E/'barrel3d.npz');XY=B3['xy'];VIS=B3['vis'];DIR=B3['dir'];TILT=B3['tilt'];FO=cam[:,10];CAMT=LT['cam'];fire=[int(b) for b in LT['hb']]
yy,xx=torch.meshgrid(torch.arange(H,device=dev,dtype=torch.float32),torch.arange(W,device=dev,dtype=torch.float32),indexing='ij')
FOGC=T([.0032,.0225,.052])[:,None,None];SL=[noise(512,1024,c,40+k) for k,c in enumerate((5,7,9))]
def wide(i,t=None):
    """pixel of frame i -> pixel of the f180 frame"""
    M=T(np.linalg.inv(HM[i]));q=M[2,0]*xx+M[2,1]*yy+M[2,2];return (M[0,0]*xx+M[0,1]*yy+M[0,2])/q,(M[1,0]*xx+M[1,1]*yy+M[1,2])/q
def load_still():
    c,z,_=npz(P3/'still_0180.npz');c=c[:3];z=z.clamp(max=120)[None,None];o=0;tot=0
    for u,v,d in((0,7,3.),(7,14,6.),(14,24,9.),(24,999,13.)):
        k=gauss(((z>=u)&(z<v)).float(),d/3);o=o+disc(c[None],d)*k;tot=tot+k
    return (o/tot.clamp(min=1e-3)).half()
def drift(u,v,i,k,dens):
    """fog bank fixed to the forest, drifting with its own two speeds"""
    n=0
    for j,(sp,vs,sc) in enumerate(((1.1,.10,2600.),(-.62,.34,1500.))):n=n+TF.grid_sample(SL[(k+j)%3],torch.stack([((u+sp*(1+.6*k)*i+900*k)/sc)%4-2,(v+vs*i)/(sc*.55)-.5+.3*k],-1)[None],padding_mode='reflection',align_corners=False)[0,0]*(1 if j==0 else .7)
    return (sm(.40+1.5*n)*dens)[None]
def shafts(u,v,i):
    z=0
    for k,(sc,sp,g) in enumerate(((1900.,.55,1.),(1150.,-.9,.6))):
        q=u-.45*v;n=TF.grid_sample(SL[k],torch.stack([((q+sp*i)/sc+.6*k)%4-2,torch.full_like(q,.2*k-.3+.0010*i)],-1)[None],padding_mode='reflection',align_corners=False)[0,0]
        z=z+g*sm((n-.05)*2.6)*(1-.75*sm((v-250)/800.))*(.8+.2*math.sin(.05*i+2*k))
    return z[None]
def blob(x,y,r,rx=None):return torch.exp(-((xx-x)/(rx or r))**2-((yy-y)/r)**2)
def mz(t):
    """muzzle at a sub-frame time, only between frames where it is really seen"""
    i=int(math.floor(t));f=t-i;j=min(i+1,359);return XY[i]*(1-f)+XY[j]*f if VIS[i] and VIS[j] and np.hypot(*(XY[i]-XY[j]))<260 else XY[int(np.clip(round(t),0,359))]
def shape(a):
    """soft body volume from the matte: normals for near lights"""
    h=0
    for s,w in((6,.5),(18,.8),(46,1.)):h=h+w*s*gauss(a[None,None],s)[0,0]
    gx_=TF.pad(h[:,2:]-h[:,:-2],(1,1))*.5;gy=TF.pad(h[2:]-h[:-2],(0,0,1,1))*.5;n=torch.stack([-gx_*2.2,-gy*2.2,torch.ones_like(h)]);return n/n.norm(dim=0,keepdim=True)
def point(N,x,y,z,r,wrap=.25):
    """near light at screen x,y and z px in front of the body; inverse square with its own size"""
    L=torch.stack([x-xx,y-yy,torch.full_like(xx,z)]);d=L.norm(dim=0);return (((N*L).sum(0)/d+wrap)/(1+wrap)).clamp(min=0)*(r*r/(d*d+.12*r*r))
def flicker(i):
    k=0
    for b in fire:
        if 0<=i-b<3:k=max(k,[1.,.34,.10][i-b]*(1 if VIS[b] else 0))
    return k
def axo(i):
    """layer, light centre, light level, temporary flag"""
    if AXV4 and AXCUT(i) and AXV4R[0]<=i<=AXV4R[1] and not 288<=i<=324:q=disp('Leap/v3/rgba',i);t='axo v4'
    elif 138<=i<200:q=disp('AE/creature',i);t='grip'
    elif 200<=i<208:q=disp('Flight/rgba',i);t='flight TEMP'
    elif 208<=i<260:
        v3=(R3/'AE/leap_v3_ready.txt').exists() and (R3/f'Leap/v3/rgba/{i:04d}.png').exists();q=disp('Leap/v3/rgba' if v3 else 'Leap/v2/rgba',i);t='leap' if v3 else 'leap v2 TEMP'
    elif AXV4 and AXCUT(i) and AXV4R[0]<=i<=AXV4R[1]:q=disp('Leap/v3/rgba',i);t='axo v4'
    elif 288<=i<=324:q=disp('AE/actReturn',i);t='ride';q=q if q is not None else disp('Flight/rgba',i);t='ride TEMP'
    else:return None,None,0,''
    if q is None:return None,None,0,t
    a=q[3];core=(a>.5).float();s=core.sum()
    if s<60:return q,None,0,t
    c=(float((core*xx).sum()/s),float((core*yy).sum()/s),float(s.sqrt()));return q,c,min(1.,float(s)/60000)**.35,t
def relight_axo(q,bgl,u,v):
    """lower self glow: belly stays translucent, back and gills fall into the forest light, falls edge from the right"""
    a=q[3:];c=q[:3]/a.clamp(min=1e-3);y=c.mean(0,keepdim=True);solid=sm((a-.35)/.5);dy=gauss(y[None],14)[0];belly=sm((dy-.36)/.6)
    ed=(a-gauss(torch.roll(a,(5,-9),(1,2))[None],5)[0]).clamp(0,1)
    c2=c*T([.21,.135,.21])[:,None,None]*(.36+.72*belly)+(y/.6).clamp(max=1.2)*T([.004,.020,.030])[:,None,None];c2=c2+(y+.05)*ed*T([.35,.85,1.25])[:,None,None]*1.1
    # soft glow halo baked in the old layer is held back to a quarter
    k=a*solid+a*(1-solid)*.22;return torch.cat([c2*k,k])
def fallpos(i):
    q=HM[i]@np.array([1311.,330.,1.]);return q[0]/q[2],q[1]/q[2]
# ---- geometry of the set, the lamps of the background (AE/bgq/lights.csv), cast shadows, light that changes with time ----
SHON=not os.environ.get('NOSH');RLON=not os.environ.get('NORL')
ACT_D=2.35;CAMO=T([0.,-2.3,0.]);C2W=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
def qrot(q):
    w,x,y,z=q;return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
LAMP=dict(AmberKey=dict(p=(-2.61,-1.16,.44),d=(.9032,.4014,-.1523),c=(1.,.556,.378),s=1.7),MoonKey_3P=dict(p=(8,27,21),d=(-.2641,-.6602,-.7031),c=(.36,.7,1.),s=.1),SoftMoon_3P=dict(p=(5,14,22),d=(-.2142,-.257,-.9424),c=(.32,.68,1.),s=.7))
_lf=R3/'AE/bgq/lights.csv'
if _lf.exists():
    import csv as _csv
    for r_ in _csv.DictReader(open(_lf,encoding='utf-8-sig')):
        try:LAMP[r_['name']]=dict(p=tuple(float(r_[k]) for k in 'xyz'),d=tuple(float(r_['dir_'+k]) for k in 'xyz'),c=(float(r_['col_r']),float(r_['col_g']),float(r_['col_b'])),s=float(r_['size_m']),t=r_['type'])
        except Exception:pass
KEYP=T(LAMP['AmberKey']['p']);KEYS=LAMP['AmberKey']['s'];MOOND=T(LAMP['MoonKey_3P']['d']);MOOND=MOOND/MOOND.norm();SOFTD=T(LAMP['SoftMoon_3P']['d']);SOFTD=SOFTD/SOFTD.norm()
EV=np.loadtxt(R3/'AE/events.csv',delimiter=',',skiprows=1) if (R3/'AE/events.csv').exists() else None
SHOTS=[(int(r_[0]),float(r_[8])) for r_ in EV if r_[7]>0] if EV is not None else [(b,.7) for b in sorted(set(fire))]
def flick2(i,anyv=False):
    if 256<=i<=259 and R4['ON']:return 0.
    """muzzle light on the actor and the leaves: frame of the shot full, the next one a third, then gone (AE/events.csv)"""
    k=0
    for b,p in SHOTS:
        if 0<=i-b<3 and (anyv or VIS[min(b,359)]):k=max(k,[1.,.34,.08][i-b]*(.6+.8*p))                      # anyv: the muzzle may be outside the frame, its light still reaches him
    return k
def rays(i):
    """world ray through every pixel of frame i; its camera-axis part is 1, so point = CAMO + ray*depth"""
    f=float(FO[i]);Rw=T(C2W@qrot(cam[i,12:16]));d=torch.stack([(xx-959.5)/f,(539.5-yy)/f,-torch.ones_like(xx)]);return torch.einsum('ab,bhw->ahw',Rw,d),Rw,f
def ray1(R,x,y):
    return R[1]@T([(x-959.5)/R[2],(539.5-y)/R[2],-1.])
def wproj(Pw,Rw,f):
    c=torch.einsum('ba,bhw->ahw',Rw,Pw-CAMO[:,None,None]);z=(-c[2]).clamp(min=1e-3);return 959.5+f*c[0]/z,539.5-f*c[1]/z
PSIG=(2.,9.,32.,100.)
def pyr(a):
    """a matte at four softnesses: penumbras widen with the distance between caster and receiver"""
    o=[]
    for s in PSIG:
        if s<20:o.append(gauss(a[None,None],s)[0,0])
        else:q=TF.avg_pool2d(a[None,None],8);o.append(TF.interpolate(gauss(q,s/8),size=a.shape[-2:],mode='bilinear',align_corners=False)[0,0])
    return torch.stack(o)[None]
def cast(R,PY,z,Lpos=None,Ldir=None,size=.1,card=ACT_D):
    """how much of one lamp the card (matte pyramid PY standing at camera depth `card`) hides, at every pixel of a layer whose depth is z (metres).
    Lpos: lamp with a place and a size in metres. Ldir: direction a sun travels, size in radians. Near receivers: dark and sharp; far ones: wide and faint"""
    ray,Rw,f=R;z=z.clamp(.3,80.) if torch.is_tensor(z) else torch.full_like(xx,float(z));Pw=CAMO[:,None,None]+ray*z
    Lv=(Lpos[:,None,None]-Pw) if Lpos is not None else (-Ldir[:,None,None]).expand_as(Pw)
    fw=-Rw[:,2];den=(Lv*fw[:,None,None]).sum(0);den=torch.where(den.abs()<1e-4,torch.full_like(den,1e-4),den);t=(card-z)/den
    ok=((t>1e-4)&(t<(1. if Lpos is not None else 1e6))).float();Hh=Pw+t.clamp(0,1e6)*Lv;xh,yh=wproj(Hh,Rw,f);dist=t.clamp(min=0)*Lv.norm(dim=0)
    ang=(size/(Lv.norm(dim=0)-dist).clamp(min=.3)) if Lpos is not None else size;pen=(ang*dist*f/card*.5).clamp(PSIG[0],PSIG[-1])      # blur radius in pixels of the card
    g=torch.stack([(xh+.5)/W*2-1,(yh+.5)/H*2-1],-1)[None];S=TF.grid_sample(PY,g,mode='bilinear',padding_mode='zeros',align_corners=False)[0]
    lv=torch.zeros_like(pen);o=S[0]
    for k in range(1,len(PSIG)):w=((pen.log()-math.log(PSIG[k-1]))/(math.log(PSIG[k])-math.log(PSIG[k-1]))).clamp(0,1);o=o*(1-w)+S[k]*w
    return o*ok*(PSIG[0]/pen).clamp(min=.12)**.35                       # a wide penumbra is also a weaker shadow
def lspace(Pw,d):
    """coordinates of world points on the plane across a light direction (metres): a pattern drawn there falls along the light and bends over relief"""
    e1=torch.linalg.cross(d,T([0.,0.,1.]));e1=e1/e1.norm();e2=torch.linalg.cross(d,e1);return (Pw*e1[:,None,None]).sum(0),(Pw*e2[:,None,None]).sum(0)
def gobo(g1,g2,i,k,scale,speed):
    """leaf shadows: a world-fixed pattern across the light, sliding slowly with the wind"""
    return drift(g1*scale,g2*scale,i*speed,k,1.)[0]
def ripple(i,cx_=None):
    """glow of the plants answering each shot: starts at the muzzle and runs outward, fading"""
    g=torch.zeros_like(xx)
    for b,p in SHOTS:
        dt=i-b
        if 0<=dt<12 and VIS[min(b,359)]:x,y=XY[min(b,359)];d=((xx-x)**2+(yy-y)**2).sqrt();g=g+torch.exp(-((d-150.*dt-60)/170.)**2)*math.exp(-dt/4.5)*(.6+.8*p)
    return g

def scened(i):
    """depth of the forest without the actor, metres, per frame (AE/depth). Leaves nearer than the actor throw shadows on him; what is deeper receives his"""
    f=R3/'AE/depth'/f'{i:04d}.npy';return T(np.nan_to_num(np.load(f).astype('f4'),posinf=900.)) if f.exists() else None
def sss(RY,D,A,Lpos=None,Ldir=None,reach=.6,steps=14,bias=.035,thick=.30):
    """self shadow on the relief of the actor (D: camera depth in metres, A: matte): march from every surface point toward the lamp and see whether the body itself is in the way"""
    ray,Rw,f=RY;Pw=CAMO[:,None,None]+ray*D
    if Lpos is not None:Lv=Lpos[:,None,None]-Pw;ln=Lv.norm(dim=0);Lh=Lv/ln.clamp(min=1e-3);rc=(ln*.92).clamp(max=reach)
    else:Lh=(-Ldir)[:,None,None].expand_as(Pw);rc=torch.full_like(D,reach)
    DA=torch.stack([D,A])[None];occ=torch.zeros_like(D)
    for k in range(steps):
        Q=Pw+Lh*(rc*((k+1)/steps)**1.5);c=torch.einsum('ba,bhw->ahw',Rw,Q-CAMO[:,None,None]);zq=(-c[2]).clamp(min=1e-3);g=torch.stack([(959.5+f*c[0]/zq+.5)/W*2-1,(539.5-f*c[1]/zq+.5)/H*2-1],-1)[None]
        S=TF.grid_sample(DA,g,mode='bilinear',padding_mode='zeros',align_corners=False)[0];dl=zq-S[0];occ=torch.maximum(occ,sm((dl-bias)/.04)*(1-sm((dl-thick)/.1))*sm((S[1]-.5)/.4)*(1-.35*k/steps))
    return occ

def plamp(Pa,N,Rw,Pl,r0,wrap=.3):
    """a small lamp at world point Pl on surface points Pa with normals N (x right, y down, z to the lens): inverse square from its own size r0 (metres), facing term with a little wrap"""
    Lw=Pl[:,None,None]-Pa;d=Lw.norm(dim=0).clamp(min=1e-3);c=torch.einsum('ba,bhw->ahw',Rw,Lw);nl=(N[0]*c[0]-N[1]*c[1]+N[2]*c[2])/d;return ((nl+wrap)/(1+wrap)).clamp(min=0)*(r0*r0/(d*d+r0*r0))

# ---- layer table: AE/third/layers.csv can point any CG layer folder of the original code to a newer one (assemble.py passes it as LAYERMAP)
import json as _json
LMAP=_json.loads(os.environ.get('LAYERMAP','{}'));_img0=img;PREM=[x for x in os.environ.get('PREMULT','').split(',') if x]
AXFIN=os.environ.get('AXFIN');AXFINF=set();AXV4=os.environ.get('AXV4');AXV4R=[int(x) for x in os.environ.get('AXV4R','0:324').split(':')]
AXCUT=lambda i:0<=i<=71 or 100<=i<=259 or 288<=i<=324
END4=os.environ.get('END4','Ride/end_v4/out1080/rgba') if AXV4 else ''
ENDF=lambda i:bool(END4) and 330<=i<=359
_EM={}
def endm(i):
    if i not in _EM:
        v=cv.imread(str(R3/Path(END4).parent/'matte'/f'{i:04d}.png'),-1)
        if v is None:raise FileNotFoundError(f'ending matte {i}')
        _EM.clear();_EM[i]=T((v if v.ndim==2 else v[...,0]).astype('f4')/65535)[None]
    return _EM[i]
def axd(i):
    if ENDF(i):
        if not (R3/END4/f'{i:04d}.png').exists():raise FileNotFoundError(f'ending frame {i} is missing')
        return END4
    if AXV4 and AXV4R[0]<=i<=AXV4R[1] and AXCUT(i):
        if not (R3/AXV4/f'{i:04d}.png').exists() and os.environ.get('AXV4MISS'):return AXFIN          # look samples only
        if not (R3/AXV4/f'{i:04d}.png').exists():raise FileNotFoundError(f'axolotl v4 frame {i} is missing: the old one is not used instead')
        return AXV4
    return AXFIN
def img(d,i):
    if AXFIN and LMAP.get(d,d)=='Leap/v3/preview_rgba' and (R3/axd(i)/f'{i:04d}.png').exists():AXFINF.add(i);return _img0(axd(i),i)      # the finished 1080p axolotl (straight, own glow inside) wherever it exists, the clay preview elsewhere
    v=_img0(LMAP.get(d,d),i)
    if v is not None and LMAP.get(d,d) in PREM:v=torch.cat([(v[:3].float()*255/v[3:].float().clamp(min=1)).round().clamp(0,255).to(torch.uint8),v[3:]])     # a premultiplied 8 bit layer -> straight, as disp() expects
    if v is not None and tuple(v.shape[-2:])!=(H,W):v=TF.interpolate(v[None].float(),size=(H,W),mode='bilinear',align_corners=False)[0].round().clamp(0,255).to(torch.uint8)     # a preview layer smaller than the frame
    return v

# ---- new wide background plate of the background team (AE/bgq/deliver/wide): own matrix, air, depth, display curve. BGW=folder relative to the project
BGW=os.environ.get('BGW');HW=np.loadtxt(R3/BGW/'T_wide_homography.csv',skiprows=1,delimiter=',')[:,1:].reshape(-1,3,3) if BGW else None
def wideN(i,t=0.):
    """pixel of frame i -> pixel of the new wide plate (the background team's matrix), t: shutter time in frames"""
    j=min(359,max(0,i+(1 if t>0 else -1)));f=abs(t);M=T(HW[i]*(1-f)+HW[j]*f);q=M[2,0]*xx+M[2,1]*yy+M[2,2];return torch.stack([((M[0,0]*xx+M[0,1]*yy+M[0,2])/q+.5)/4128*2-1,((M[1,0]*xx+M[1,1]*yy+M[1,2])/q+.5)/1512*2-1],-1)[None]
def toeN(x):
    """the background team's display transform (air.agx: toe + lift, exposure 1.6) written as a scene value for this comp's agx(x*EXPO): the plate then shows exactly like T_wide_preview.png"""
    x=x.clamp(min=0);return (x*(x+.0016)/(x+.0034)+T([.00045,.0012,.0019])[:,None,None])*(1.6/EXPO)
def load_wide():
    q=np.load(R3/BGW/'T_wide_bg.npz');c=T(np.nan_to_num(q['rgba'].astype('f4')[...,:3])).permute(2,0,1);g=T(np.load(R3/BGW/'T_wide_air.npz')['rgb'].astype('f4')).permute(2,0,1)
    g=g*float(os.environ.get('AIRG','.85'))
    if (R3/BGW/'T_wide_emit.npz').exists():
        e=T(np.load(R3/BGW/'T_wide_emit.npz')['rgb'].astype('f4')).permute(2,0,1)*float(os.environ.get('EMG','.5'));ye=(e*LWc).sum(0,keepdim=True);e=e/(1+ye/float(os.environ.get('EMK','.30')));g=g+disc(e[None],1.6)[0]      # lanterns and glow of the plate: pressed so they do not burn to white bulbs behind his head
    global STZ;STZ=T(np.nan_to_num(q['z'].astype('f4'),posinf=900.))[None,None]
    BD=float(os.environ.get('BGDOF','1'))
    if BD>0:          # the same lens as the old still: focus on the actor at 2.35 m, the forest behind goes soft with its depth
        o=0;tot=0
        for u,v,d in((0,7.5,max(3.*BD,4.5)),(7.5,14,6.*BD),(14,24,9.*BD),(24,999,13.*BD)):
            k=gauss(((STZ>=u)&(STZ<v)).float(),max(d/3,.5));o=o+disc(c[None],max(d,1.))*k;tot=tot+k
        c=(o/tot.clamp(min=1e-3))[0]
    return torch.cat([c,g])[None].half()
_ls0=load_still
def load_still():return load_wide() if BGW else _ls0()
# ---- axolotl preview layer: AXL scales its light on actor and forest (0 for a clay preview without self glow)
_axo0=axo
def axo(i):
    if ENDF(i):
        q=disp('Leap/v3/rgba',i);k_=((q[3]*endm(i)[0])>.5).float();n_=float(k_.sum());c=(float((k_*xx).sum()/n_),float((k_*yy).sum()/n_),n_**.5) if n_>=60 else None;return q,c,(min(1.,n_/60000)**.35 if c else 0)*float(os.environ.get('AXL','1')),'axo end v4'
    q,c,l,t=_axo0(i);return q,c,l*float(os.environ.get('AXL','1')),t
# ---- where the approved axolotl is in depth (its owner's table): contact shadows are strong where it touches him, gone when it is far in front
_axf=R3/'Leap/v3/axo_light.csv';AXD={int(r[0]):float(r[6]) for r in np.loadtxt(_axf,skiprows=1,delimiter=',')} if _axf.exists() and not os.environ.get('NOAXD') else {}

if AXV4:
    for i_ in range(AXV4R[0],AXV4R[1]+1):AXD.pop(i_,None)
    AXD.update({int(r[0]):float(r[6]) for r in np.loadtxt(R3/'Leap/v4/axo_light4.csv',skiprows=1,delimiter=',') if AXV4R[0]<=int(r[0])<=AXV4R[1]})          # owner's table of the v4 animal; the depth layer only where the table has no row
    def axdepth(i):
        if ENDF(i) and i not in AXD:
            v=cv.imread(str(R3/Path(END4).parent/'depth'/f'{i:04d}.png'),-1);v=v if v.ndim==2 else v[...,0];v=v[(v>0)&(endm(i)[0].cpu().numpy()>.6)]
            if v.size>200:AXD[i]=float(np.median(v))/1e4
            return
        if i in AXD or not (AXCUT(i) and AXV4R[0]<=i<=AXV4R[1]):return
        v=cv.imread(str(R3/Path(AXV4).parent/'depth'/f'{i:04d}.png'),-1)
        if v is not None:
            v=(v if v.ndim==2 else v[...,0]);v=v[v>0]
            if v.size>200:AXD[i]=float(np.median(v))/1e4
else:
    def axdepth(i):pass
# ---- finished axolotl (out1080): its own sRGB colour through this comp's display transform, owner's shadow and spill
def gI(d):q=d.clamp(0,1)*255;f=q.floor().long().clamp(0,254);return gt[f]*(1-(q-f))+gt[f+1]*(q-f)
def axfin(i,ax):
    """the scene value that agx(x*EXPO) shows as the layer's own colour (the grey-axis table alone turns its teal pale green); halo as a display Normal layer (alpha^2.2), body opaque"""
    v=_img0(axd(i),i);d=v[:3].float()/255;kn_=float(os.environ.get('AXKN','.80'));d=torch.where(d>kn_,kn_+(d-kn_)/(1+(d-kn_)/.15),d);a=ax[3:];t=gI(d);s=t/EXPO          # values near 255 sit on the steep end of the inverse curve: a soft knee keeps the mouth and crown from flat clipped patches
    for _ in range(10):s=(s*(t/gI(agx(s*EXPO)).clamp(min=1e-5)).clamp(.6,1.6)).clamp(0,40)
    s=torch.minimum(s,t/EXPO*float(os.environ.get('AXMAX','3.')))          # colours the display curve cannot show (hot pink of the mouth) must not run away into a flat clipped patch
    fb=R3/Path(axd(i)).parent/'body'/f'{i:04d}.png';vb=cv.imread(str(fb),-1) if fb.exists() else None
    a2=torch.maximum(T(vb[...,3].astype('f4')/65535)[None],a**2.2).clamp(max=1) if vb is not None else torch.where(a>.97,a,a**2.2)      # the body with its motion blur keeps its own alpha; only the halo outside it is thinned
    return torch.cat([s*a2,a2])
def axaux(i):
    r=[]
    for k in('shadow','spill'):
        f=R3/Path(axd(i)).parent/k/f'{i:04d}.png';v=cv.imread(str(f),-1) if f.exists() else None
        r.append(None if v is None else T(np.ascontiguousarray(v[...,::-1]).astype('f4')/65535).permute(2,0,1))
    return r
def dlay(d,i):
    """a display-referred 8-bit straight layer as the scene value that agx shows in its own colour; soft alpha as a display Normal layer (alpha^2.2)"""
    v=_img0(d,i)
    if v is None:return None
    d_=v[:3].float()/255 if v.dtype==torch.uint8 else v[:3];t=gI(d_);s=t/EXPO
    for _ in range(10):s=(s*(t/gI(agx(s*EXPO)).clamp(min=1e-5)).clamp(.6,1.6)).clamp(0,40)
    a=(v[3:].float()/255 if v.dtype==torch.uint8 else v[3:]);a=torch.where(a>.97,a,a**2.2)
    return torch.cat([s*a,a])
def dover(z,rgb,a):
    """a display-referred straight layer laid on the picture exactly like a Normal layer at 100 % on the graded image: display = display_below*(1-a)+rgb*a, written back as the scene value that shows it"""
    D=agx(z*EXPO)*(1-a)+rgb*a;s=z*(1-a)+gI(rgb)/EXPO*a;t=gI(D)
    er_=lambda q_:(agx(q_*EXPO)-D).abs().max(0,keepdim=True)[0]
    if R4['ON']:s1_=(z*(t/gI(agx(z*EXPO)).clamp(min=1e-5)).clamp(.25,4.)).clamp(0,16);s=torch.where(er_(s1_)<er_(s),s1_,s);sb_=s;eb_=er_(s)
    for _ in range(12):
        s=(s*(t/gI(agx(s*EXPO)).clamp(min=1e-5)).clamp(.5,2.)).clamp(0,16)
        if R4['ON']:e_=er_(s);m_=e_<eb_;sb_=torch.where(m_,s,sb_);eb_=torch.where(m_,e_,eb_)
    return torch.where(a>0,sb_ if R4['ON'] else s,z)
def axover(z,i,axr):
    if i not in AXFINF or os.environ.get('AXLIN'):return over(z,axr)
    v=_img0(axd(i),i).float()/255;d=v[:3];a=v[3:];v4_=AXV4 and axd(i) in(AXV4,END4);gk=float(os.environ.get('AXGLOW','.45' if v4_ else '1.'))*R4['ON']
    if gk<=0:return dover(z,d,a)
    l=torch.where(d<.04045,d/12.92,((d+.055)/1.055)**2.4);y=(l*LWc).sum(0,keepdim=True);co=sm((a-.6)/.35);ym=gauss((y*co)[None],9.)[0]/gauss(co[None],9.)[0].clamp(min=.05);th=sm((ym-.045)/.11);warm=sm((l[0:1]-l[1:2]*1.5)/(.35*l[1:2]+1e-3))          # th: thin, light parts (belly, throat, tail); crown and mouth keep their colour
    e=(y*.55+ym*.45)*th*(1-.8*warm)*co*V3(.60,1.12,.84)*gk;l=l*(1+.18*gk*co)+e*.95;l=l/(1+(l-.55).clamp(min=0));d2=torch.where(l<.0031308,l*12.92,1.055*l.clamp(min=1e-7)**(1/2.4)-.055).clamp(0,1)
    m=(y*co*(1-.7*warm)).clamp(max=.25 if v4_ else .4)*(endm(i) if ENDF(i) else 1.)*V3(.34,1.,.70);h=gauss(m[None],16.)[0]*.10+gauss(m[None],52.)[0]*.14+gauss(m[None],130.)[0]*.05;z=z+h*gk*(1-co*.8)*(1-.85*PAG[0] if PAG else 1.)          # his glow hangs in the air and on the forest; on the actor light only comes from relight4, by direction
    if v4_:pk_=d.max(0,keepdim=True)[0];d=d*(1-R4['AXK']*sm((pk_-.60)/.28)*sm((d[1:2]-d[0:1]*1.08)/.08)*(endm(i) if ENDF(i) else 1.))
    return dover(z,d if v4_ else d2,a)          # the v4 skin already glows from inside: only the light in the air around him is added
def wishret(i,sc=None):
    """return hearts, shrunk about their own centre and with a soft edge until the new glass hearts arrive"""
    f=R3/'AE/wish_ret'/f'{i:04d}.png'
    if not f.exists():return None
    sc=float(os.environ.get('WISHS','.6')) if sc is None else sc;v=cv.imread(str(f),-1).astype('f4')/255;al=v[...,3]
    if al.sum()<1:return None
    yy_,xx_=np.mgrid[0:al.shape[0],0:al.shape[1]];w_=al**2;cx=float((xx_*w_).sum()/w_.sum());cy=float((yy_*w_).sum()/w_.sum())
    p=v.copy();p[...,:3]*=p[...,3:];p=cv.warpAffine(p,np.float32([[sc,0,(1-sc)*cx],[0,sc,(1-sc)*cy]]),(al.shape[1],al.shape[0]),flags=cv.INTER_AREA);p=cv.GaussianBlur(p,(0,0),1.1)
    a=p[...,3:];rgb=p[...,:3]/np.maximum(a,1e-4)
    return T(np.ascontiguousarray(rgb[...,::-1])).permute(2,0,1),T(a).permute(2,0,1)

LV2=Path(os.environ.get('LIFEV2','E:/GreenScreen_3D/AE/life/v2/plates/T'));LV3=Path(os.environ.get('LIFEV3','E:/GreenScreen_3D/AE/life/v3/plates/T'))
LAIR={k:float(os.environ.get('L'+k.upper(),d)) for k,d in dict(hazeB=.5,hazeF=1.,flyB=1.,seedF=1.,dustF=1.,hazeM=1.,hazeN=1.,seedN=1.,flyF=1.,dustN=1.,flyL=1.).items()}
_lc=[]
def _lcm():
    if not _lc:
        sys.dont_write_bytecode=True;sys.path.insert(0,'E:/GreenScreen_3D/AE/life');import life_comp;_lc.append(life_comp)   # read only: the particle owner's own light table for the shots
    return _lc[0]
def _l2(n,i):
    p=LV2/n/'npz'/f'{n}_{i:04d}.npz'
    if not os.environ.get('NOLV3') and ((n in('flyB','flyF','flyL') and 299<=i<=340) or (n in('seedF','seedN') and (38<=i<=62 or 290<=i<=330))):          # v3 replacement bundles (passed 07:0x): whole bundles only, or the order around the actor breaks
        p3_=LV3/n/'npz'/f'{n}_{i:04d}.npz';p=p3_ if p3_.exists() else p
    if LAIR[n]<=0 or not p.exists():return None
    q=np.load(p);c=np.nan_to_num(q['rgba'].astype('f4'))
    if c.max()<=0:return None
    if 'glow' in q.files:
        L=_lcm()
        if any(-1<i-b<30 for b,_ in L.shots('T')):c[...,:3]+=np.nan_to_num(q['glow'].astype('f4'))*L.flash_gain('T',i,L.fill(np.nan_to_num(q['dist'].astype('f4')),c[...,3]))[...,None]
    return c*LAIR[n]
GOLDFLY={int(k):v for k,v in _json.load(open(TH/'v4_goldfly.json')).items()}
def life2(i):
    """particles v2, third person: eleven layers, scene linear premultiplied, back to front hazeB hazeF flyB seedF dustF hazeM | actor | hazeN seedN flyF dustN flyL"""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:r=list(ex.map(lambda n:_l2(n,i),list(LAIR)))
    d_={n:(None if c is None else T(c).permute(2,0,1).clamp(0,40)) for n,c in zip(LAIR,r)};b_=GOLDFLY.get(i) if R4['ON'] and not os.environ.get('KEEPGOLD') else None
    if b_ and d_.get('flyF') is not None:x_,y_,w_,h_=b_;d_['flyF'][:,max(y_-14,0):y_+h_+14,max(x_-14,0):x_+w_+14]=0          # the golden butterfly on the rope lies over the tail of the new axolotl
    return d_
def dadd(z,l):
    """a display-referred Add layer: display = display_below + l, written back as the scene value that shows it"""
    t=gI((agx(z*EXPO)+l).clamp(0,1));s=z+gI(l)/EXPO
    for _ in range(12):s=(s*(t/gI(agx(s*EXPO)).clamp(min=1e-5)).clamp(.5,2.)).clamp(0,16)
    return torch.where(l.amax(0,keepdim=True)>0,s,z)
def wishglass(i):
    """glass hearts of the return (owner: Normal 100 % above the axolotl, already small, display colour) and their pink light (Add, between axolotl and heart)"""
    def rd(d):
        f=R3/'AE/wish_glass'/d/f'{i:04d}.png'
        if not f.exists():return None
        v=cv.imread(str(f),-1);v=v.astype('f4')/(65535. if v.dtype==np.uint16 else 255.);return v
    h=rd('heart');l=rd('light')
    h=None if h is None or h[...,3].max()<=0 else (T(h[...,2::-1].copy()).permute(2,0,1),T(h[...,3].copy())[None])
    l=None if l is None or l[...,:3].max()<=0 else T(l[...,2::-1].copy()).permute(2,0,1)
    return h,l

# ---- final round: the crown vanish light (AE/wish) as a small warm light instead of a Normal sticker, and the lit windows of the ship ----
_CRW={}
def _crown_tab():
    if _CRW:return _CRW
    C=[];E=[];yy_,xx_=np.mgrid[0:H,0:W]
    for k in range(190,210):
        f=R3/'AE/wish'/f'{k:04d}.png';v=cv.imread(str(f),-1) if f.exists() else None
        if v is None or v[...,3].max()<8:C.append((np.nan,np.nan));E.append(0.);continue
        a=(v[...,3].astype('f4')/255)**2;C.append((float((xx_*a).sum()/a.sum()),float((yy_*a).sum()/a.sum())));E.append(float((v[...,:3].max(2)/255.*v[...,3]/255.).sum()))
    C=np.array(C);ok=~np.isnan(C[:,0]);ix=np.arange(20)
    for j in (0,1):C[:,j]=np.interp(ix,ix[ok],C[ok,j]);C[:,j]=np.convolve(np.pad(C[:,j],2,mode='edge'),np.ones(5)/5,'valid')
    _CRW['c']=C;_CRW['e']=np.array(E)/max(max(E),1e-6);return _CRW
def crown(i,z,pa):
    """the layer is gold with a white core; read as light (sRGB -> linear, added), 45 % about its own centre, its faint wide veil falls off faster (no disc), pink sparks to gold, and the light lands on the hair, the hand and the rope beside it"""
    f=R3/'AE/wish'/f'{i:04d}.png'
    if not f.exists():return None
    tb=_crown_tab();cx,cy=tb['c'][i-190];e=float(tb['e'][i-190]);sc=float(os.environ.get('CRS','1.')) if i<196 else float(os.environ.get('CRS2','.8'))
    v=cv.imread(str(f),-1).astype('f4')/255;a=v[...,3:];c=np.ascontiguousarray(v[...,2::-1])
    mx=c.max(2,keepdims=True);pk=np.clip((np.minimum(c[...,0:1],c[...,2:3])-c[...,1:2])/np.maximum(mx,1e-3)*4,0,1);c=c*(1-pk)+mx*np.float32([1.,.74,.32])*pk
    l=np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4);p=l*a**float(os.environ.get('CRP','1.6'))
    p=cv.GaussianBlur(p,(0,0),.45/sc);p=cv.warpAffine(p,np.float32([[sc,0,(1-sc)*cx],[0,sc,(1-sc)*cy]]),(W,H),flags=cv.INTER_LINEAR)
    L=T(np.ascontiguousarray(p)).permute(2,0,1)*float(os.environ.get('CRG','3.5'))*(1. if i<196 else float(os.environ.get('CRG2','2.')))
    fall=1/(1+((xx-float(cx))**2+(yy-float(cy))**2)/float(os.environ.get('CRR','260'))**2);zl=(z*LWc).sum(0,keepdim=True)
    z=z+pa*fall[None]*e*V3(1.,.66,.30)*(float(os.environ.get('CRKM','2.2'))*zl+float(os.environ.get('CRKA','.008')))
    return z+L+gauss(L[None],6)[0]*.5+gauss(L[None],24)[0]*.25+(gauss(L[None],60)[0]*float(os.environ.get('CRBL','.3')) if e>.8 else 0.)      # the wide soft bloom only in the two frames of the peak
def shipwin(i,ship):
    """the lights of the ship. The render is display-referred and every channel was sent back through the tone curve on its own: near white that turns a hair of colour into a factor of ten, so warm panes and white lamps both came out as flat coral.
    Here the lit parts are taken out of the hull before it is blurred and put back as light: brightness from the tone curve of the luminance with a soft knee (the bars and the falloff of the render survive), colour of the flower lamps for the warm panes, brighter in the middle than at the frame, a weak glow around"""
    v=img('Raid/third',i)
    if v is None or os.environ.get('OLDSHIP'):return ship,None
    a=v[3:].float()/255;d=v[:3].float()/255;yd=(d*LWc).sum(0,keepdim=True);wr=d[0:1]-d[2:3]
    lit0=torch.maximum(sm((yd-.45)/.2)*sm((wr+.06)/.1),sm((yd-.22)/.15)*sm((wr-.25)/.15))*a                               # bright and not cyan: panes and lamps
    if float(lit0.sum())<4:return ship,None
    body=fog(gain(disc(torch.cat([gt[v[:3].long()].clamp(max=float(os.environ.get('SWBC','1.2')))*a*(1-lit0),a])[None],4.)[0],(.42,.46,.55)),.42)
    cap=float(os.environ.get('SWCAP','3.'));Y=gI(yd.clamp(0,1));Y=torch.where(Y<1,Y,1+(cap-1)*(1-torch.exp(-(Y-1).clamp(min=0)/(cap-1))))
    c=V3(*[float(x) for x in os.environ.get('SWC','1.,.40,.08').split(',')]);s=float(os.environ.get('SWSAT','1.'));c=c*s+(c*LWc).sum()*(1-s)
    t=.45+.55*sm((wr-.16)/.2);col=c*t+(c*LWc).sum()*V3(.95,1.,1.08)*(1-t)  # warm panes: lamp orange; white lamps: only a little of it
    wm=disc(lit0[None],4.)[0];ins=sm((gauss(wm[None],float(os.environ.get('SWE','5')))[0]-.35)/.5)
    w=disc((Y*col*lit0)[None],4.)[0]*float(os.environ.get('SWG','1.4'))*(.4+.6*ins);w=w*(1-.42)+(FOGC*1.6)*.42*wm
    M=gauss(TF.max_pool2d(lit0[None],25,1,12),6.)[0].clamp(0,1)                 # only at the lit panes and lamps: everywhere else the ship (hull, blue light shafts) is exactly the layer as it was before this function (v2b). The clamp of the hull had turned the blue shafts teal with hard edges
    return ship*(1-M)+torch.cat([body[:3]+w,body[3:]])*M,gauss(w[None],float(os.environ.get('SWB','16')))[0]*float(os.environ.get('SWGL','.3'))

HEARTS=os.environ.get('HEARTS','AE/early/hearts3p')          # muzzle hearts of the third-person cuts (a frame without a heart has no file); HEARTS=AE/early/hearts3p_mb swaps in the motion-blurred set
HEARTS2=os.environ.get('HEARTS2','AE/early/hearts3p_mb');HEARTSW=int(os.environ.get('HEARTSW','48'));HV2='hearts3p_v2' in HEARTS2;HVG=float(os.environ.get('HVG','.55'))      # from f48 the motion-blurred set (before it the muzzle is at the edge of the frame and the blurred set turns into a pink lump)

P=dict(EA=.36,ES=.36,WBC=(.50,.80,1.06),WBS=(.93,.80,.69),AMBADD=.70,SOFT=0.,RIM=.10,WRAP=.05,MOON=1.8,SIDE=2.0,FILL=.46,TINT=.78,TINTS=.10,KEYC=.86,FLAT=.62,SSAT=.80,ROLL=7.,NEUT=.64,KEEP=1.,KG=.64,KGS=1.5,KSAT=1.0,KSATC=.78,KSATG=.32,HLS=.35,BEAMK=4.,RIM2=.03,GSH=1.0,KGG=.62,CON=1.7,FLR=.07,FLG=1.2,WRAPS=1.0,KSZ=.5,WBSK=(1.0,.82,.70),AMBS=.75,HLM=.2,AIRS=.5,HF=1.0,CLIPS=1.,LIFT=1.1,GSHL=2.6,HAIRK=.6,HAMB=.35,HRIM=.6,HY3=.24,HFLAT=.8,HLIFT=.62,GIR=.9,GCRV=.6,GFLR=.75,GHB=1.6,CLSAT=.72,CLV=.82,GST=1.,CST=.85,CSTE=.75,GSTW=1.,CDW=10.,STN=1.,KGC=.36,CDS=.85,HBAND=.12,GDS=.75,LAN=.45,AIRA=.5,BLK=1.1,REDS=.55,GMID=.55,CDK=.08,EAR=.5,MEDGE=1.,HAIR2=1.,HY=.09,SKNEE=.4,GKNEE=3.0,EZY=60.,GTOP=0.,GBG=.4,FOS=.28,FOV=0.,FOT=.42,FOY=.5,SCAP=1.,SCM=.03,SCR=18.,SPK=.15,GCC=.35,GGAM=.9,GNT=1.15,GCON=.6,GDET=0.,CLR=(.93,1.,1.),FLD=.4,SKB=0.,GWA=.9,GWB=1.2,GWK=1.,GWC=(1.16,.97,.80),FOB=6.,SCN=.01,SCU=2.2,SCR2=40.,SKR=1.5,SKS=1.,SKL=4.,SKX=1.6,SKG=1.05,CKL=.8,CKT=.5,FOSH=.8,FOH=1.,FOHS=.55,FOHV=.12,XOW=((244,257),(295,298)),XOT=.45,XOK=.85,XOV=.4,HMG=.35,HMT=.6,HMS=.7,HMV=.55,FHK=1.12,FHS=.22,FOVH=.3)
for k_ in list(P):
    if k_ in os.environ:P[k_]=eval(os.environ[k_])
V3=lambda *x:T(x)[:,None,None]
LWc=T([.2126,.7152,.0722])[:,None,None]
def matte(a0_,key=False):
    """old roto: keyer veil off, half a pixel in, edge as wide as the lens blur of the plate. CorridorKey matte: used as it is (hair fuzz, fibres, motion blur)"""
    if key:return ((a0_-.006)/.985).clamp(0,1)
    a=((a0_-.10)/.88).clamp(0,1);return sm((gauss(a[None,None],1.0)[0,0]-.28)/.64)
# ======== v4 relight. One light for the whole actor: skin, hair, cloth and metal are the same photographed surface under the same lamps, no region has a grade of its own.
# Works on the plate in its own picture values (scene linear of sRGB) and is written back through the inverse of this comp's display curve, so contrast and texture on screen are those of the plate.
R4=dict(ON=1,E=.74,EN=.70,EC=.84,EH=.66,EG=.74,KF=.38,EY=.085,GB0=.34,GBK=.30,GBS=.42,GBKS=.26,KD=.55,KDG=.74,NEU=.85,CT=1.20,CTG=1.38,PV=.055,ROPE=1.,KB=26.,RGF=.62,TC=(.84,1.03,1.10),TW=.40,TWS=.20,DIRC=.55,ENVR=260.,RIM=5.2,GP=2.1,HR=.24,RCAP=.06,SPEC=.55,DIFF=.8,WARM=1.,MINT=44.,GOLD=4.,MK=.35,MH=.35,HG=14,KS=.78,GRV=1.,GRC=.11,CLK=.80,FHG=.70,NEARC=.9,RPL=1.6,AXK=.10,FMK=.86,KC=.93,KWM=.28,MR=.085,MW=.0,MD=.46,MCAP=.075,MGUN=.35,MS=.9,FL=1.,AIR=.03,WR=.10,GOBO=.16,SH=.35,HL=.55,KNEE=.20,SAT=1.06,GLS=.85)
for k_ in list(R4):
    if 'R4'+k_ in os.environ:R4[k_]=eval(os.environ['R4'+k_])
_F4={}
def facelev(i):
    """median level of the face in the plate, smoothed inside each cut (v4_face.csv): exposure follows it without steps"""
    if not _F4:
        f=TH/'v4_face.csv'
        if f.exists():
            for r in np.loadtxt(f,delimiter=',',skiprows=1):_F4[int(r[0])]=float(r[2])
    return _F4.get(i)
def dinv(t):
    """picture value (linear of sRGB) -> scene value that agx(x*EXPO) shows as exactly that"""
    d=torch.where(t<.0031308,t*12.92,1.055*t.clamp(min=1e-7)**(1/2.4)-.055).clamp(0,.97);g=gI(d);s=g/EXPO
    for _ in range(10):s=(s*(g/gI(agx(s*EXPO)).clamp(min=1e-5)).clamp(.6,1.6)).clamp(0,12)
    return s
import sys as _sj;_sj.path.insert(0,str(TH/'parts'));from jawkeys import jaw as JAW,hand as HANDK
from handkeys import hand2 as HAND2
from facekeys import face as FACE
import softface as SF
def softface(i,qs,pa):
    """qs: actor stages, the last one is the finished actor; every stage gets the light gain read on that one"""
    w0=SF.weight(i)
    if w0<=0:return qs
    k_=float(os.environ.get('SFK','.85'));E=lambda p,e:sm((1-(((xx-p[0])/p[2])**2+((yy-p[1])/p[3])**2)**.5)/e)[None]
    A=pa.clamp(0,1);l=torch.log((agx((qs[-1][:3]/A.clamp(min=.05)*EXPO).clamp(min=0)).clamp(0,1)**2.2*LWc).sum(0,keepdim=True)+.0015)
    def flat(s1,s2,k):f=lambda s_:gauss((l*A)[None],s_)[0]/gauss(A[None],s_)[0].clamp(min=.02);return (f(s2)-f(s1))*k
    g=flat(3.5,26.,.72)*E(SF.at(SF.T_,i),.45)*float(np.interp(i,[5,9],[0,1]))+flat(2.5,30.,.55).clamp(max=0)*E(SF.at(SF.S_,i),.45)+flat(8.,45.,.6).clamp(max=0)*E(SF.at(SF.F_,i),.45)
    g=torch.exp((g*A*k_*w0).clamp(-1.1,.8));wn=E(SF.at(SF.N_,i),.7)*.85*w0;o=[]
    for q in qs:
        c=q[:3]*g;ex=(c[1:2]-(.62*c[2:]+.38*c[:1])).clamp(min=0);y=(c*LWc).sum(0,keepdim=True).clamp(min=1e-6);c2=torch.cat([c[:1],c[1:2]-ex*.9,c[2:]])*(1-.12*sm(ex/y*2.));o.append(torch.cat([c*(1-wn)+c2*wn,q[3:]]))
    return o
# muzzle x,y, slope of the barrel, where the solid rifle begins (x), lower limit (y), light
BAR_={115:(208.,668.,-.10,400.,800.,.22),116:(266.,455.,.09,455.,545.,.24)}
def bar115(i,q,lit):
    x0,y0,s_,xe,ye,bk=BAR_[i];A=q[3:];r=sm((xe-xx)/70.)[None]*sm((ye-yy)/40.)[None];A2=A+(A.clamp(0,1)**float(os.environ.get('BARA','.42'))-A)*r;c=q[:3]/A.clamp(min=.02)*A2
    if lit:
        yc=y0+s_*(xx-x0);d_=((xx-x0)**2+((yy-yc)*.6)**2)**.5;t=.22+.78*torch.exp(-((yy-yc+14)/20.)**2);c=c+V3(1.,.22,.50)*bk*float(os.environ.get('BARK','1'))*(r*A2)*(t*torch.exp(-d_/95.))[None]
    return torch.cat([c,A2])
def skinkeep(i,sk,A,ex,ey):
    # skin is the face and neck, the arm on the rope and the hand on the rifle. A patch that hangs on none of them is amber cloth (flank and hip of f62), not skin
    f=TH/'weapon_v4/mask'/f'{i:04d}.png'
    if i>=260 or not f.exists():return None
    q=2;k=((sk*A)[0,::q,::q]>.35).cpu().numpy().astype('u1');k=cv.morphologyEx(k,cv.MORPH_OPEN,np.ones((5,5),'u1'));n,l,st,_=cv.connectedComponentsWithStats(k)
    if n<2:return None
    m=cv.imread(str(f),-1);m=m if m.ndim==2 else m[...,0];d=cv.distanceTransform((m[::q,::q]<=m.max()*.5).astype('u1'),cv.DIST_L2,5)*q if m.max()>0 else np.full(k.shape,9999.,'f4')
    Y,X=np.mgrid[0:k.shape[0],0:k.shape[1]]*q;hd=(((X-ex)/150)**2+((Y-ey+10)/200)**2)<1;up=Y<ey-20;ok=[0]
    for j in range(1,n):
        c_=l==j
        if (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4 or np.percentile(d[c_],3)<22:ok.append(j)
    bad=(k>0)&~np.isin(l,ok)
    F_={}
    if 1:
        pf=cv.imread(str(TH/'platef'/f'{i:04d}.png'));pf=cv.resize(pf,(k.shape[1],k.shape[0]),interpolation=cv.INTER_AREA).astype('f4')/255;pf=np.where(pf<.04045,pf/12.92,((pf+.055)/1.055)**2.4)+.002;lb_=np.log(pf.mean(2));tx=np.abs(lb_-cv.GaussianBlur(lb_,(0,0),3))
        for j in range(1,n):
            c_=l==j
            if st[j,4]<100 or (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4:continue
            co=cv.morphologyEx(c_.astype('u1'),cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(35,35)));m_=np.median(pf[c_],0);F_[j]=(float(np.log(m_[1]/m_[0])),int(st[j,4]*4),c_,int(co.sum()*4))
            if os.environ.get('DBGL'):print('COMP',i,int(X[c_].mean()),int(Y[c_].mean()),int(st[j,4]*4),int(co.sum()*4),round(float(np.percentile(d[c_],3)),1),round(float(np.log(m_[1]/m_[0])),3),round(float(np.log(m_[2]/m_[1])),3),round(float(tx[c_].mean()),4),flush=True)
    # of all patches at the rifle one is the hand: the largest with the green/blue ratio of skin (.0-.4). Orange fittings of the rifle have .5-.8, they are metal
    # the hand is one thick blob (12000 px and more), the hem of the jacket has none: chosen by size alone the hem won in f157-159 and the hand went grey
    B_=[j for j in F_ if j in ok and F_[j][0]<.62 and F_[j][3]>3000];H_=[j for j in F_ if j in ok and F_[j][0]<.42 and F_[j][1]>1500]
    if B_ or H_:
        h_=max(B_,key=lambda j:F_[j][3]) if B_ else max(H_,key=lambda j:F_[j][1]);nr=cv.distanceTransform((~F_[h_][2]).astype('u1'),cv.DIST_L2,5)*q
        for j in F_:
            if j in ok and j!=h_ and not (F_[j][0]<.42 and (nr[F_[j][2]].min()<60 if not B_ else nr[F_[j][2]].min()<40 and F_[j][1]<6000)):ok.remove(j);bad|=l==j
    # the ragged jacket beside the grip is thin and hangs on the hand (f115-119). The hand is one thick blob: what is thin and further than 30 px from that blob goes
    for j in ok[1:]:
        c_=(l==j)
        if (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4:continue
        co=cv.morphologyEx(c_.astype('u1'),cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(35,35)))
        if co.sum()*4>5000:bad|=c_&(cv.dilate(co,cv.getStructuringElement(cv.MORPH_ELLIPSE,(31,31)))==0)
    P_=HAND2(i)
    if P_ is not None:          # f231-244, f255: near the rifle only the outline read on the plate is skin
        P_=P_[::q,::q]>.4;hu=np.zeros(k.shape,bool)
        for j in range(1,n):
            c_=l==j
            if (c_&hd).sum()*4>300 or (c_&up).sum()*4>.35*st[j,4]*4:hu|=c_
        bad=(k>0)&~hu&~P_
    if os.environ.get('DBGL'):print('SKIN',i,'dropped',int(bad.sum()*4),[(int(st[j,0]*q),int(st[j,1]*q),int(st[j,4]*4)) for j in range(1,n) if j not in ok and st[j,4]>60],flush=True)
    if not bad.any():return None
    b=cv.dilate(bad.astype('u1'),np.ones((13,13),'u1'));g=cv.dilate((np.isin(l,ok[1:])&~bad).astype('u1'),np.ones((5,5),'u1')) if len(ok)>1 else b*0;g=g if P_ is None else np.maximum(b*0,cv.dilate(((hu|P_)&(k>0)&~bad).astype('u1'),np.ones((5,5),'u1')));b=cv.resize(cv.GaussianBlur((b&(1-g)).astype('f4'),(0,0),2.),(W,H))
    return 1-T(b)[None]
def riflemask(i):
    # the rifle's own mask, 24 px wider: amber cloth beside the rifle looks like amber metal to the colour test and was left out of the cloth rule
    f=TH/'weapon_v4/mask'/f'{i:04d}.png'
    if not f.exists():return None
    m=cv.imread(str(f),-1);m=m if m.ndim==2 else m[...,0]
    if m.max()==0:return torch.zeros(1,H,W,device=dev)
    return T(np.clip((30-cv.distanceTransform((m<=m.max()*.5).astype('u1'),cv.DIST_L2,5))/12,0,1).astype('f4'))[None]
def knuckle(i,sk,A,c):
    # f166-227 (f116-122 stay as they were: there the orange beside the fingers is metal and cloth): the lamp burns orange pools on the knuckles of the hand at the grip. They fail the colour test of skin and went grey like metal. Orange that touches the hand blob (30 px, not the rifle) is skin
    f=TH/'weapon_v4/mask'/f'{i:04d}.png'
    if not 165<=i<260 or os.environ.get('NOKN') or not f.exists():return None
    wr=torch.log((c[0:1]+.004)/(c[1:2]+.004));gb=torch.log((c[1:2]+.004)/(c[2:3]+.004));q=2;m=cv.imread(str(f),-1);m=(m if m.ndim==2 else m[...,0]).astype('f4')
    if m.max()==0:return None
    m=m/m.max();w=(m[::q,::q]>.4);k=((sk*A)[0,::q,::q]>.35).cpu().numpy().astype('u1');co=cv.morphologyEx(k,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)));n,l,st,_=cv.connectedComponentsWithStats(co);d=cv.distanceTransform((~w).astype('u1'),cv.DIST_L2,5);b=None
    for j in range(1,n):
        if st[j,4]>700:
            v=float(np.percentile(d[l==j],5));b=min(b,(v,j)) if b else (v,j)
    if b is None or b[0]>15:return None
    nr=cv.distanceTransform((l!=b[1]).astype('u1'),cv.DIST_L2,5);cx=float(_[b[1]][0]);lf=np.clip((cx+6-np.arange(k.shape[1]))/12,0,1)[None]*np.clip((st[b[1],1]+st[b[1],3]-3-np.arange(k.shape[0]))/4,0,1)[:,None]          # only the finger side: straps and tags right of the hand stay cloth, the guard below it stays metal
    rg=T((np.clip((17-nr)/4,0,1)*lf*(1-np.clip(cv.GaussianBlur(w.astype('f4'),(0,0),1.)*1.5,0,1))).astype('f4'))[None,None]
    o=(sm((gb-.45)/.25)*sm((wr-.12)/.12)*sm((A-.5)/.3))[None];o=TF.avg_pool2d(gauss(o,1.2),2)*rg;g=TF.avg_pool2d(sk[None],2);s0=g
    for _ in range(12):g=torch.maximum(g,TF.max_pool2d(g,5,1,2)*sm((o-.2)/.3))
    return gauss(TF.interpolate(g,size=(H,W),mode='bilinear',align_corners=False),1.2)[0].clamp(0,1)
def kpool(i):return min(1.,max(0.,(i-163)/6.))*min(1.,max(0.,(206-i)/6.)) if 160<=i<260 else min(1.,max(0.,(i-328)/8.)) if i>=288 else 0.
def headpool(i,sk,A,c,ex,ey):
    # f330-359: the burnt lamp pool on the temple fails the colour test of skin (a grey patch between ear and brow). Orange inside the head that touches the skin of the face is skin
    kw=kpool(i)
    if i<288 or kw<=0 or os.environ.get('NOKN'):return None
    wr=torch.log((c[0:1]+.004)/(c[1:2]+.004));gb=torch.log((c[1:2]+.004)/(c[2:3]+.004));rg=sm((1-((xx-ex)/185)**2-((yy-ey+110)/200)**2)/.2)[None]
    o=(sm((gb-.50)/.25)*sm((wr-.12)/.12)*sm((A-.6)/.3)*rg)[None];o=TF.avg_pool2d(gauss(o,1.2),2);g=TF.avg_pool2d(sk[None],2)*1.;g=g*(TF.interpolate(rg[None],scale_factor=.5)>.2)
    for _ in range(24):g=torch.maximum(g,TF.max_pool2d(g,5,1,2)*sm((o-.2)/.3))
    return gauss(TF.interpolate(g,size=(H,W),mode='bilinear',align_corners=False),1.6)[0].clamp(0,1)*kw
def _retry(f):
    import time
    def g(p,data):
        for k in range(40):
            try:return f(p,data)
            except PermissionError:
                if k==39:raise
                time.sleep(.25)
    return g
def relight4(i,c,a,bg,N,dz,RY,skin,hairU,gun,head,ex,ey,S,L,k,axc,axl,AO,shS,shM,move,beam,ka,DIR):
    Q=R4;A=a[None];sk=skin.reshape(1,H,W);gn=gun.reshape(1,H,W);lum=lambda t:(t*LWc).sum(0,keepdim=True)
    lp=lambda t,s_,w=A:gauss((t*w)[None],s_)[0]/gauss(w[None],s_)[0].clamp(min=.02)
    c=c.clamp(min=0)
    # the skin mask holds only part of the hand on the grip: it grows over the warm pixels beside it, so one hand has one treatment
    sk0=sk;wr_=torch.log((c[0:1]+.004)/(c[1:2]+.004));gb_=torch.log((c[1:2]+.004)/(c[2:3]+.004));wm_=(sm((wr_-.26)/.16)*(1-sm((gb_-.75)/.4)*(1-sk))*sm((A-.5)/.3)*(1-hairU.reshape(1,H,W))*sm((((xx-ex)**2+(yy-ey)**2).sqrt()[None]-230)/60.))[None];wr_=None;wm_=TF.avg_pool2d(gauss(wm_,2.),2);g0=TF.avg_pool2d(sk[None],2)
    for _ in range(Q['HG']):g0=torch.maximum(g0,TF.max_pool2d(g0,9,1,4)*sm((wm_-.35)/.3))
    _=None
    sk=torch.maximum(sk,gauss(TF.interpolate(g0,size=(H,W),mode='bilinear',align_corners=False),2.)[0]).clamp(0,1);kp_=skinkeep(i,sk,A,ex,ey)
    if GV and kp_ is not None:kp_=GV.keep(i,kp_,a)          # the hand on the rope and the bare skin in the hole of the sleeve always stay skin
    if kp_ is not None:sk=sk*kp_;sk0=sk0*kp_;skin=skin*kp_.reshape(skin.shape)
    kp_=knuckle(i,sk,A,c)
    if kp_ is not None:sk=torch.maximum(sk,kp_)
    kp_=headpool(i,sk,A,c,ex,ey)
    if kp_ is not None:sk=torch.maximum(sk,kp_)
    kp_=None;L['r4_skin']=sk[0]
    # a piece of clear plastic on the rifle shows the green screen: dark glass, not a white block
    pf=cv.imread(str(TH/'platef'/f'{i:04d}.png'))
    r_=ge=None
    if pf is not None:
        r_=T(pf.astype('f4')/255).permute(2,0,1)[[2,1,0]];ge=gauss(sm((r_[1:2]-torch.maximum(r_[0:1],r_[2:3])-.10)/.12)[None]*sm((gauss(A[None],2.)-.55)/.2)*sm(gauss(TF.max_pool2d(gn[None],41,1,20),6.)*2.),1.2)[0]*(1-sk);c=c*(1-Q['GLS']*ge)
    pf=None
    # 1. the studio key. It is a lamp on the left, like the flower lanterns of the forest, but it was exposed far too hot and yellow: red clips first. Green still holds the relief there.
    e_=.004;gb=torch.log((c[1:2]+e_)/(c[2:3]+e_));lim_=Q['GB0']+(Q['GBS']-Q['GB0'])*sk;ks_=Q['GBK']+(Q['GBKS']-Q['GBK'])*sk
    K=sm((gb-lim_)/1.3);Kw=(lp(K,Q['KB'])*.6+lp(K,8.)*.4).clamp(0,1)                                                # amount of key: a smooth map, continuous over the hairline, the brow and the collar
    x_=(gb-lim_).clamp(min=0);gb2=torch.where(gb>lim_,lim_+ks_*(1-torch.exp(-x_/1.0)),gb);ks_=lim_=None;B2=((c[1:2]+e_)*torch.exp(-gb2)-e_).clamp(min=0)
    clip=sm((c[0:1]-.55)/.4);R2=torch.maximum(c[0:1],c[1:2]*math.exp(Q['RGF'])*K+c[0:1]*(1-K));c1=torch.cat([R2,c[1:2],torch.maximum(B2,c[2:3])]);Y0=lum(c);Y1=lum(c1)
    Yk=Y0*(1-clip*K)+(c[1:2]*1.15)*clip*K;clip=None;c1=c1*(Yk/Y1.clamp(min=1e-5))                                             # where red is clipped the level follows green
    c1=c1*(1-(Q['KD']+(Q['KDG']-Q['KD'])*(1-sk))*Kw);yk_=lum(c1);c1=c1*(lp(yk_,34.)/yk_.clamp(min=1e-5)).clamp(.3,1.6)**(Q['KF']*Kw);yk_=None                                                                         # and the whole pool of light sinks together, core and falloff
    # skin and hair: the lamp pool sinks into the skin beside it. Its colour goes to that skin's colour, its level is pressed by one monotone curve (nothing turns darker than its neighbours, so no seam), pores and wrinkles come back from green
    wA=A*sm((A-.6)/.35);hs=torch.maximum(sk,sm(head*2.).reshape(1,H,W));gG=lambda t,s_:gauss((t*wA)[None],s_)[0]/gauss(wA[None],s_)[0].clamp(min=.02);red=torch.log((c[0:1]+e_)/(c[1:2]+e_))
    ye_=((xx-ex)/120)**2+((yy-ey)/90)**2;gt_=sm((Y0-.32)/.12)*sm((.16-gb)/.10)*sm((.24-red)/.10)*sm((1.2-ye_)/.3).reshape(1,H,W);ye_=None;gt_=(gauss(gt_[None],.6)[0]*1.2).clamp(0,1)*wA      # catchlights of the eyes: a neutral mirror of the lamp, they never take the colour of skin
    lit=sm((gG(gb,1.6)-.28)/.75);cl2=sm((c[0:1]-.45)/.35)*lit;li_=gauss(TF.max_pool2d((lit*wA)[None],25,1,12),5.)[0].clamp(0,1);yk=Y0*(1-cl2)+c[1:2]*1.22*cl2;cs=c*(yk/Y0.clamp(min=1e-5));g_=sk*(1-lit)**3*wA*sm((yk-.010)/.02);wg=gauss(g_[None],36.)[0];gS=lambda t:gauss((t*g_)[None],36.)[0]/wg.clamp(min=1e-4);ok=sm(wg/.05)
    ly=torch.log(yk+.003);lr=gS(ly);chs=gS(cs/yk.clamp(min=1e-5));chs=chs/lum(chs).clamp(min=1e-3);f_=gG(ly,4.);l2=f_-(f_-lr).clamp(min=0)*Q['KS']*li_*ok+(ly-f_)*(1-.25*cl2);
    if i>=288:          # return cut: the burnt pool lay on a wrinkled temple, two slanting grooves stay black there. Only where the pool was: relief comes down to the amount of the skin beside it, both ways, without blur
        pl_=(lit*wA)[None];pl_=-TF.max_pool2d(-TF.max_pool2d(pl_,23,1,11),23,1,11);kg=(gauss(pl_,1.6)[0]*1.5).clamp(0,1)*ok*Q['GRV']*(1. if i<=289 else max(.30,1-.35*(i-289)))      # the pool with its grooves closed: does not grow over the brow or the hairline
        lb=gG(l2,7.);dt=l2-lb;cap=Q['GRC'];l3=lb+(lr-lb).clamp(min=0)*.5+cap*torch.tanh(dt/cap)      # relief of the pool is limited softly to the relief of plain skin, fine pores (below the limit) stay
        if os.environ.get('DBGG') and i==288:
            for px_,py_ in((1150,402),(1143,418),(1134,434),(1135,405),(1155,425),(1175,430),(1140,462)):print('GRV',px_,py_,*[round(float(t.reshape(1,H,W)[0,py_,px_]),3) for t in(lit,pl_,hairU,ok,kg,ly,l2,lb,lr,l3)])
        l2=l2*(1-kg)+l3*kg
    cap=dt=kg=l3=lb=pl_=None
    y2_=(torch.exp(l2)-.003).clamp(min=0);qr_=sm((gG(gb,1.6)-.24)/.50);q_=Q['KC']*torch.maximum(qr_,li_)*ok*(1-.75*sm((red-.95)/.25)*(1-sm((gb-.04)/.14)))*sm((red-.05)/.2)*(1-gt_)
    cs=y2_*(cs/yk.clamp(min=1e-5)*(1-q_)+chs*q_)*(1+Q['KWM']*gG(lit,20.)*V3(1.30,1.,.62));c1=c1*(1-hs)+cs*hs
    yn=lum(c1);c1=c1+(yn-c1)*Q['NEU']*(1-.85*sm((red-.85)/.25)*(1-sm((gb-.7)/.4))*(1-gn))*(1-torch.maximum(sk,sm(head*2.).reshape(1,H,W)))*sm((gb-.22)/.45)                            # leather and metal have no colour of their own: the hot key leaves warm silver on them, not copper
    # cloth: jacket, flank and sleeve are one dark navy suit in every shot. What the amber studio lamp left on them (red AND green over blue) goes to that navy, by one rule for the whole film. Red cord, tassels and stitches (red over green, green not over blue), skin, hair and rifle are left alone
    hU_=hairU.reshape(1,H,W);nsk_=sm(gauss(TF.max_pool2d(sk[None],9,1,4),2.5)[0]*1.5);cr_=sm((red-gb-.60)/.4)*sm((red-1.10)/.35);gm_=riflemask(i);gc_=gn if gm_ is None else gn*gm_;gm_=None;yn=lum(c1);wc_=Q['CLK']*(1-nsk_)*(1-gc_)*(1-hU_)*(1-cr_)*sm((torch.log((c1[0:1]+e_)/(c1[2:]+e_))+.05)/.5);e_=None;tg_=V3(.97,.98,1.16);tg_=tg_/lum(tg_);c1=c1*(1-wc_)+yn*tg_*wc_*(1-.10*wc_);tg_=None;L['r4_cloth']=wc_[0]
    if os.environ.get('DBGCL'):
        for px_,py_ in eval(os.environ['DBGCL']):print('CLOTH',px_,py_,dict(zip(('skin','gun','rifle','hair','cord','red','gb','w'),[round(float((t if torch.is_tensor(t) else torch.zeros(1,H,W,device=dev)).reshape(1,H,W)[0,py_,px_]),2) for t in(nsk_,gn,gc_,hU_,cr_,red,gb,wc_)])),flush=True)
    cr_=gb=gc_=hU_=nsk_=px_=py_=wc_=None
    nr_=1-sm((red-.62)/.25);out_=sm(((((xx-ex)/150)**2+((yy-ey+10)/185)**2)**.5-.86)/.18).reshape(1,H,W)          # red things (tongue, lips) and the shine of the forehead are not marker and not bounce
    cl_=-TF.max_pool2d(-TF.max_pool2d(sk0[None],41,1,20),41,1,20)[0];nb=((1-gt_)*cl_*nr_*out_*sm((c1[2:]-c1[1:2]*1.08)/(.14*c1[1:2]+2e-4)))[None];nb=gauss(TF.max_pool2d(nb,5,1,2),1.5)[0];ys_=lum(c1);gs_=sk*(1-nb);ch_=gauss((c1*gs_)[None],14.)[0]/gauss((ys_*gs_)[None],14.)[0].clamp(min=1e-5);c1=c1*(1-nb)+ys_*ch_*nb      # blue marker on the neck (a hole inside the skin): takes the colour of the skin around it
    nk=(1-gt_)*(.35+.65*out_)*nr_*sm(gauss(TF.max_pool2d(sk[None],61,1,30),14.)[0]*1.5)*sm((c1[0:1]-c1[1:2]*1.03)/(.10*c1[1:2]+1e-4));gt_=None;c1=torch.cat([c1[:2],c1[2:]*(1-nk)+torch.minimum(c1[2:],c1[1:2]*.93)*nk])      # violet bounce on the neck: brown skin again
    # 2. exposure of the shot and the sweat: a wide soft shoulder, the relief under it stays
    fl_=facelev(i);El_=Q['E']*(min(1.06,(Q['EY']/max(fl_,.02))**Q['EN']) if fl_ else 1.)*min(1.2,max(.85,(S['Ym']/.065)**.25));c1=c1*El_*(sk+(1-sk)*(Q['EC']*(1-hairU.reshape(1,H,W))+Q['EH']*hairU.reshape(1,H,W)))*(1-(1-Q['EG'])*gn*(1-sk))
    y=lum(c1);kn=Q['KNEE'];y2=torch.where(y>kn,kn+(y-kn)/(1+(y-kn)/(kn*1.6)),y);kn=None;c1=c1*(y2/y.clamp(min=1e-6))
    y=lum(c1);yl=lp(y,16.);lp=None;hl=((y-yl*1.12).clamp(min=0)*sk);y_h=y.clamp(min=1e-6)
    # 3. what the forest of this frame sends from the direction each surface faces (blurred background looked up along the normal; it pans and changes with the shot)
    b8=TF.avg_pool2d(bg[None],8);b8=gauss(b8,7.)*.6+gauss(b8,20.)*.4;gr=torch.stack([(xx/(W-1)*2-1)+N[0]*Q['ENVR']*2/W,(yy/(H-1)*2-1)+N[1]*Q['ENVR']*2/H],-1)[None]
    env=TF.grid_sample(b8,gr,mode='bilinear',padding_mode='border',align_corners=True)[0];env=gauss(env[None],6.)[0];ye=lum(env).clamp(min=1e-5);ec=env/ye;ref=max(S['Ym'],1e-4);le=(ye/ref).clamp(.15,3.)
    cool=V3(*Q['TC']);cool=cool/lum(cool)
    tint=1+(ec*.4+cool*.6-1)*(Q['TW']+(Q['TWS']-Q['TW'])*sk);tint=tint/lum(tint)
    sh_=1-sm((y/yl.clamp(min=1e-5)-.55)/.7)                                                                              # shadows take more of the ambient colour than lit skin
    form=(.62+.38*N[2].clamp(0,1))*(1+Q['DIRC']*(le-1).clamp(-.6,.9)*(1-N[2].clamp(0,1)).clamp(min=.15))
    form=form/((form*A).sum()/A.sum().clamp(min=1));gob=1+Q['GOBO']*(move.reshape(1,H,W)-.7).clamp(-.7,.9)*(1-Kw)
    m=(1-Kw)*(tint*(1-.25*sh_)+cool*.25*sh_*1.0)*form*gob*(1-Q['SH']*(.6*shS+.4*shM).reshape(1,H,W)*(1-Kw))+Kw*V3(1.03,1.,.93)*(1-.45*ka.reshape(1,H,W));cool=None
    o=c1*m*(1-.30*AO.reshape(1,H,W));c1=None
    hx=hl*El_*0+hl;o=o-o*(hx/y_h)*(1-Kw)*Q['HL']+hx*(1-Kw)*Q['HL']*(ec*.55+.45)*.8;y_h=None                                                    # sweat mirrors the lamps, not the skin colour
    yo=lum(o);o=yo+(o-yo)*Q['SAT'];o=o*((yo+.002)/Q['PV']).clamp(.05,3.)**(Q['CT']-1+(Q['CTG']-Q['CT'])*gn*(1-sk));yo=None
    # 4. light from behind and beside him, added: moon and falls on the right and above, lanterns wherever they hang. Broad, by the normal; it starts inside the outline and never draws one
    al=(o/lum(o).clamp(min=1e-5)).clamp(0,2.6)*(.30+.70*(y/yl.clamp(min=1e-5)).clamp(0,2.))                                          # skin / cloth colour with the relief of the plate
    a0=.55*sk+.40*(1-sk)*(1-hairU.reshape(1,H,W))+.30*hairU.reshape(1,H,W);ins=.18+.82*sm((1-gauss(A[None],30.)[0])/.32);gz=(1-N[2].clamp(0,1));LM=S['RIMD'] if 'RIMD' in S else (.62,-.42,-.35)
    nl=((N[0]*LM[0]+N[1]*LM[1]+N[2]*LM[2]+.30)/1.30).clamp(min=0)[None];LM=None;hU=hairU.reshape(1,H,W);side=gz[None]**Q['GP']*(le.clamp(max=2.6))*(ec*.5+V3(.42,.80,1.12)/.74*.5)*ref
    mc=V3(.42,.80,1.12);mo=nl**1.2*gz[None]**1.2*2.*ref*(.75+.5*move.reshape(1,H,W))*(1-.7*shM.reshape(1,H,W));ref=None
    rel=(y/yl.clamp(min=1e-5)).clamp(0,2.5);y=yl=None;hq=1-hU+hU*rel.clamp(max=2.)**1.6          # back light runs up to the last pixel of the outline (it used to start 4 px inside: a dark line with a pale band behind it), and cannot reach into the collar, where the body closes the sky
    add=(side*1.1+mc*mo*1.25)*Q['RIM']*ins*(1-(1-Q['HR'])*hU)*(Q['DIFF']*al*a0*hq+Q['SPEC']*rel**1.5*.22*gz[None]*(1-.7*hU));gz=hq=mc=None;add=add/(1+lum(add)/Q['RCAP']);o=o+add*(1-.6*Kw);L['r4_rim']=lum(add)[0]
    del li_,qr_,sk0,wA,hs,gG,lit,cl2,yk,cs,g_,wg,gS,ok,ly,lr,chs,f_,l2,y2_,q_,gb_,wm_,g0,x_,gb2,B2,R2,Yk,Y0,Y1,K,ge,r_,cl_,nb,nk,nr_,out_,ys_,gs_,ch_,red,yn,y2,hl,hx,b8,gr,env,ec,tint,sh_,form,gob,m,nl,side,mo,add,le,ye;torch.cuda.empty_cache()
    # 5. small lamps close to him
    if axc is not None and axl>0 or (axc is not None and i in AXFINF):
        f=RY[2];px=lambda x,y_,d:CAMO+ray1(RY,x,y_)*d;Pa=CAMO[:,None,None]+RY[0]*dz;s_=axc[2];da=AXD.get(i,ACT_D-.15);da=min(max(da,ACT_D-.6),ACT_D+.1)
        body=plamp(Pa,N,RY[1],px(axc[0],axc[1]+.15*s_,da),Q['MR'],Q['MW'])[None];crw=plamp(Pa,N,RY[1],px(axc[0],axc[1]-.55*s_,da-.02),.075,.30)[None]
        sA=gauss(sss(RY,dz,a,Lpos=px(axc[0],axc[1],da),reach=.8)[None,None],3.)[0];body=body*(1-Q['MS']*sA);rg_=sm((Q['MD']-(Pa-px(axc[0],axc[1],da)[:,None,None]).norm(dim=0))/(.7*Q['MD']))[None];body=body*rg_;crw=crw*rg_;w_=1.;fg_=(1-Q['FMK']*float(np.interp(i,[0,20,27],[1,1,0]))*torch.maximum(sm(1.60-((((xx-ex-5)/130)**2+((yy-ey-45)/165)**2)**.5)),.82*sm(1.75-((((xx-ex+100)/85)**2+((yy-ey-85)/75)**2)**.5))).reshape(1,H,W)) if i<27 else (1.-torch.maximum(float(os.environ.get('FKF','.45'))*T(FACE(i))[None],float(os.environ.get('FKS','.62'))*kpool(i)*gauss((sk*sm(head*2.6).reshape(1,H,W))[None],5.)[0]) if 100<=i<=231 else 1.);body=body*fg_;kp=(sm((.52-(Pa-px(axc[0],axc[1],da)[:,None,None]).norm(dim=0))/.34)[None]*Kw*(1-.5*sA)*fg_).clamp(0,1);o=o*(1-Q['MK']*kp);ym=lum(o);fh_=(gauss(hU[None],2.5)[0]*1.6).clamp(0,1)*sm(head*2.).reshape(1,H,W);wm=(Q['MH']*kp*(1-Q['FHG']*fh_)).clamp(0,1);body=body*(1-Q['FHG']*fh_);nc_=1+Q['NEARC']*sm((.30-(Pa-px(axc[0],axc[1],da)[:,None,None]).norm(dim=0))/.22)[None]*(1-(gauss(TF.max_pool2d(sk[None],13,1,6),16.)[0]*1.25).clamp(0,1))*(1-sk)*(1-gn)*(1-hU);o=o*(1-wm)+ym*V3(.66,1.06,.84)*wm;am=al*(1-.60*sk)+.60*sk*(.45+.55*rel);ad=(am*a0*(1-(1-Q['MGUN'])*gn)+.06*rel**2)*(1-.6*hU)*ins*(body*V3(.34,1.,.72)*.050*Q['MINT']+crw*V3(1.,.56,.20)*.060*Q['GOLD']);ad=ad*rel.clamp(max=1.6)**(.5+.6*gn);o=o+ad/(1+lum(ad)/Q['MCAP'])*w_*nc_;L['r4_axo']=(body+crw)[0]
    Pa=ad=am=body=crw=da=f=fg_=fh_=gn=hU=ins=kp=nc_=px=rel=rg_=sA=w_=wm=ym=None
    if 'flash' in L:o=o+al*a0*L['flash'][None]*V3(1.25,.10,.45)*.9*Q['FL']
    a0=al=None
    # 6. the air of the place in front of him and the forest behind bleeding over soft edges (hair, fur, sleeve)
    wi=sm((-TF.max_pool2d(-A[None],5,1,2)-.90)/.08);oi=gauss(o[None]*wi,1.8)[0]/gauss(wi,1.8)[0].clamp(min=1e-3);ew=(1-wi[0])*sm(gauss(wi,1.8)[0]/.04);wi=None;o=o*(1-ew)+(oi*(.5+.5*(lum(o)/lum(oi).clamp(min=1e-5)).clamp(.7,1.5)))*ew;ew=oi=None          # last 2-3 px: colour of the head just inside, not the dark mix of the matte
    amb=gauss(bg[None],90)[0];o=dinv(o.clamp(0,1.));o=o*(1-Q['AIR'])+amb*Q['AIR'];amb=None
    ed=((1-gauss(A[None],2.2)[0])*1.7).clamp(0,1)*A;o=o*(1-.35*ed*Q['WR']/.16)+gauss(bg[None],7.)[0]*ed*Q['WR']*2.2;Q=ed=None
    L['r4_key']=Kw[0];Kw=None
    if os.environ.get('DBGL'):q=lum(o)[(sk*A)>.6];print('R4',i,'face plate',fl_,'gain',round(El_,3),'scene skin median',round(float(q.median()),4) if q.numel()>100 else None,'Ym',round(S['Ym'],4),flush=True)
    El_=fl_=lum=q=sk=None
    return o

_PC={}
def plate(i):
    """the actor: CorridorKey 2 cutout of the green plate when it exists (AE/third/ck, 16 bit straight, despilled), the old roto otherwise"""
    if i in _PC:return _PC[i]
    f=Path(os.environ.get('KEY_DIR',str(TH/'ck')))/f'{i:04d}.png'
    if f.exists() and not os.environ.get('OLDKEY'):
        v=T(cv.imread(str(f),-1).astype('f4')/65535).permute(2,0,1)[[2,1,0,3]];x=v[:3];x=torch.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4);pf=TH/'platef'/f'{i:04d}.png'
        if pf.exists() and not os.environ.get('CKEDGE'):
            # the key's own colour is bright and dithered in the last 6 px (a checkered light band on every outline): there the camera pixel is used, and the mixed pixels take the colour of the solid ones beside them
            a_=v[3];p_=T(cv.imread(str(pf)).astype('f4')/255).permute(2,0,1)[[2,1,0]];p_=torch.where(p_<.04045,p_/12.92,((p_+.055)/1.055)**2.4);p_=torch.stack([p_[0],torch.minimum(p_[1],torch.maximum(p_[0],p_[2])),p_[2]])
            cw=sm((gauss(a_[None,None],3.)[0]-.975)/.02);s_=sm(((-TF.max_pool2d(-a_[None,None],5,1,2))[0]-.90)/.09);e1=gauss((p_*s_)[None],2.)[0];w1=gauss(s_[None],2.)[0];e2=gauss((p_*s_)[None],7.)[0];w2=gauss(s_[None],7.)[0].clamp(min=1e-4);k1=sm(w1/.08)
            ext=(e1/w1.clamp(min=1e-4))*k1+(e2/w2)*(1-k1);kf_=1-(1-sm(w2/.03))*gunblur(i);ext=ext*kf_+torch.stack([x[0],torch.minimum(x[1],(x[0]+x[2])*.55),x[2]])*(1-kf_);xe=p_*s_+ext*(1-s_);x=x*cw+xe*(1-cw)
        r=(v[3],x,True)
    else:q=img('AE/stable/roto',i);r=(q[3].float()/255,lin(q[:3]),False)
    _PC.clear();_PC[i]=r;return r
YREF=float(os.environ.get('YREF','0.0236'))          # ring level of the plates this grade was set on; another background scales the actor by its own level
def gunblur(i):
    # 1 around the rifle (its mask and the motion blur beside it, 56 px), 0 elsewhere: arms, rope and hair keep the old edge
    f=TH/'weapon_v4/mask'/f'{i:04d}.png'
    if not (100<=i<=259 and f.exists()):return 0.
    m=cv.imread(str(f),-1);m=m if m.ndim==2 else m[...,0];d=cv.distanceTransform((m<=m.max()*.5).astype('u1'),cv.DIST_L2,5) if m.max()>0 else None
    return 0. if d is None else T(np.clip((60-d)/16,0,1).astype('f4'))[None]
PT={}
def probe(i,bg,a):
    """what the background says around the actor: light from each side (blurred plate, looked up beside every pixel), ring level Ym, ring colour Cm, ring black Cb, fine contrast"""
    b=TF.avg_pool2d(bg[None],8);b=gauss(b,9.);hh,ww=b.shape[-2:]
    def sh(dx,dy):
        dx,dy=int(round(dx/8)),int(round(dy/8));q=TF.pad(b,(abs(dx),abs(dx),abs(dy),abs(dy)),mode='replicate');q=q[:,:,abs(dy)+dy:abs(dy)+dy+hh,abs(dx)+dx:abs(dx)+dx+ww];return TF.interpolate(q,size=(H,W),mode='bilinear',align_corners=False)[0]
    E=(sh(-260,0),sh(260,0),sh(0,-230),sh(0,230),sh(0,0))
    al=TF.avg_pool2d(a[None,None],8);ring=(gauss(al,22.)*(1-sm(gauss(al,3.)*3)))[0,0];ring=ring/ring.sum().clamp(min=1e-6)
    bl=TF.avg_pool2d(bg[None],8)[0];yl=(bl*LWc).sum(0);m=ring>ring.max()*.15;v=yl[m]
    if v.numel()<50:m=torch.ones_like(m);v=yl[m]
    q15=torch.quantile(v,.15);dk=m&(yl<=q15);Cb=bl[:,dk].mean(1);Cm=(bl*ring).sum((1,2));Ym=float((Cm*LWc[:,0,0]).sum());yf=(bg*LWc).sum(0,keepdim=True);hf=float(((yf-gauss(yf[None],1.6)[0]).abs()[0][::4,::4]*TF.interpolate(ring[None,None],size=(H//4,W//4),mode='bilinear')[0,0]).sum()/TF.interpolate(ring[None,None],size=(H//4,W//4),mode='bilinear').sum()/max(Ym,1e-5))
    S=dict(Ym=Ym,Cm=Cm.cpu().numpy().tolist(),Cb=Cb.cpu().numpy().tolist(),hf=hf);PT[i]=dict(S)
    t=PROBE.get(str(i),S) if PROBE else S                                    # smoothed over time when the table exists: no step from frame to frame
    return dict(E=E,Ym=t['Ym'],Cm=T(t['Cm'])[:,None,None],Cb=T(t['Cb'])[:,None,None],gain=(t['Ym']/YREF)**GAINP,hf=t['hf'])
import json
PROBE=json.load(open(TH/'probe.json')) if (TH/'probe.json').exists() and not os.environ.get('NOPROBE') else {}
GAINP=float(os.environ.get('GAINP','.8'))
GV=WV=None
if os.environ.get('GRIP4'):sys.path.insert(0,str(TH/'grip_v4'));import grip_v4 as GV
if os.environ.get('WEAP4'):sys.path.insert(0,str(TH/'weapon_v4'));import weapon_v4 as WV;import importlib.util as _iu;_sp=_iu.spec_from_file_location('weapon_v4_tab',str(TH/'weapon_v4/tabshade_test2/weapon_v4.py'));WVB=_iu.module_from_spec(_sp);_sp.loader.exec_module(WVB)
PAG=[]
_GP={}
def gunprox(j):
    """the neighbourhood of the rifle in frame j (the same colour test as in actor, before its component filter), cached; None outside the third-person cuts"""
    if j in _GP:return _GP[j]
    f=Path(os.environ.get('KEY_DIR',str(TH/'ck')))/f'{j:04d}.png'
    if not (0<=j<360) or not f.exists() or j>=int(os.environ.get('GUNEND','260')):return None
    v=T(cv.imread(str(f),-1).astype('f4')/65535).permute(2,0,1)[[2,1,0,3]];c=v[:3];c=torch.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4);a=v[3]
    R,G,B=c[0],c[1],c[2];lim=(R.clamp(min=1e-5)**.42*B.clamp(min=1e-5)**.58)*1.28;c=torch.stack([R,torch.minimum(G,torch.maximum(lim,R*.62)),B])
    ex,ey=trk[j,3:5];head=torch.exp(-(((xx-ex)/135)**2+((yy-ey-10)/165)**2)**1.6)
    lg0=torch.log(c+.004);rg0,gb0=lg0[0]-lg0[1],lg0[1]-lg0[2];y0_=(c*LWc).sum(0);ly0=torch.log(y0_+.004);tex0=gauss((ly0-gauss(ly0[None,None],2.)[0,0]).abs()[None,None],6.)[0,0]
    sk2=sm((rg0-gb0-.26)/.2)*sm((rg0-.12)/.18)*sm((y0_-.012)/.02)*sm((.10-tex0)/.035)*a;sk2=sm((gauss(sk2[None,None],5.)[0,0]-.30)/.3)
    org=sm((gb0-.30)/.3)*sm((rg0+gb0-.9)/.5)*a*(1-sk2);gry=sm((.16-(rg0-.09).abs())/.08)*sm((.16-(gb0-.09).abs())/.08)*sm((y0_-.006)/.01)*a*(1-sk2)
    gun=(torch.maximum(sm((gauss(org[None,None],22.)[0,0]-.16)/.22),sm((gauss(gry[None,None],10.)[0,0]-.45)/.25))*(1-sk2)*(1-sm(head*2.5)))[None]
    g=gauss(TF.max_pool2d(gun[None],161,1,80),12.)[0]
    for k in [k for k in _GP if abs(k-j)>6]:del _GP[k]
    _GP[j]=g;return g
def actor(i,axc,axl,bg,glowmap,u,v,nof=False):
    a0_,c,ISK=plate(i);a=matte(a0_,ISK)
    # edge colour from the inside, so no screen residue is mixed into blurred borders
    s=sm((a0_-(.30 if ISK else .90))/(.45 if ISK else .09))[None];a0_=None;g3=gauss(s[None],3.)[0];g9=gauss(s[None],9.)[0];e3=gauss((c*s)[None],3.)[0]/g3.clamp(min=1e-3);e9=gauss((c*s)[None],9.)[0]/g9.clamp(min=1e-3);e=torch.where(g3>.08,e3,e9);e3=e9=g3=None;w=(1-s)*sm(g9/.02);g9=s=None;c=c*(1-w)+e*w;e=None
    R,G,B=c[0],c[1],c[2];lim=(R.clamp(min=1e-5)**.42*B.clamp(min=1e-5)**.58)*1.28;c=torch.stack([R,torch.minimum(G,torch.maximum(lim,R*.62)),B]);B=G=R=lim=None
    ex,ey=trk[i,3:5];head=torch.exp(-(((xx-ex)/135)**2+((yy-ey-10)/165)**2)**1.6)
    hs=gauss(head[None,None],25)[0,0].clamp(0,1)*(0 if ISK else 1);ISK=None;a=a*(1-hs)+gauss(a[None,None],1.3)[0,0]*hs;hs=None
    # cloth and gun through the same lens as the forest; face and eyes keep the plate detail
    y00=(c*LWc).sum(0,keepdim=True)                                                # the plate as shot: its detail under 2.5 px goes back on at the end, untouched
    lg0=torch.log(c+.004);rg0,gb0=lg0[0]-lg0[1],lg0[1]-lg0[2];y0_=(c*LWc).sum(0)
    ly0=torch.log(y0_+.004);tex0=gauss((ly0-gauss(ly0[None,None],2.)[0,0]).abs()[None,None],6.)[0,0];ly0=None                           # skin is smooth; brown fur and embroidery have the same hue but twice the texture
    hb_=(sm((xx-850)/20.)*sm((1090-xx)/20.)*sm((yy-630)/20.)*sm((830-yy)/20.)) if i in (114,115) else 0.      # f114-115: the smeared hand on the grip is lit more orange than in the frames around it and fell just under the skin test (red-green minus green-blue .27 against .26), so it was taken for rifle metal and went black for one frame. The test is eased inside the box of the hand in these two frames only
    sk2=sm((rg0-gb0-.26+.16*hb_)/.2)*sm((rg0-.12)/.18)*sm((y0_-.012)/.02)*sm((.10-tex0)/.035)*a;hb_=None;sk2=sm((gauss(sk2[None,None],5.)[0,0]-.30)/.3)                  # skin: red over green much more than green over blue (orange-lit metal has both)
    org=sm((gb0-.30)/.3)*sm((rg0+gb0-.9)/.5)*a*(1-sk2);gry=sm((.16-(rg0-.09).abs())/.08)*sm((.16-(gb0-.09).abs())/.08)*sm((y0_-.006)/.01)*a*(1-sk2);gb0=y0_=None;gun=(torch.maximum(sm((gauss(org[None,None],22.)[0,0]-.16)/.22),sm((gauss(gry[None,None],10.)[0,0]-.45)/.25))*(1-sk2)*(1-sm(head*2.5)))[None]*(1. if i<int(os.environ.get('GUNEND','260')) else 0.);gry=org=None                # gun: the neighbourhood of orange-lit metal, dark faces included
    soft=(1-gauss(head[None,None],18)[0]*1.15).clamp(0,1)*(1-gun)*(1-.6*sk2[None]);c=(c*(1-soft)+gauss(c[None],P['SOFT'])[0]*soft) if P['SOFT']>0 else c;soft=None
    y=(c*LWc).sum(0,keepdim=True);lg=torch.log(c+.004);rg,gb,rb=lg[0]-lg[1],lg[1]-lg[2],lg[0]-lg[2]
    # skin by its own hue, continuous (no islands, no thresholds that flip between frames)
    sp_=sm((rb-.30)/.30)*sm((y[0]-.012)/.03)*a;dens=gauss(sp_[None,None],11.)[0,0];bm=gauss((sm((-rb-.02)/.12)*sm((dens-.34)/.2)*sm(gauss(head[None,None],45.)[0,0]*6))[None,None],1.6)[0,0];dens=None;bm=sm(bm*2.2)[None]*(0. if i>=288 and R4['ON'] else 1.);bm=bm*(1-gauss(sm((y-.28)/.10)[None],.6)[0]) if R4['ON'] else bm
    wf=(sp_[None]*(1-bm));sp_=None;cf=gauss((c*wf)[None],11.)[0]/gauss(wf[None],11.)[0].clamp(min=.02);wf=None;c=c*(1-bm)+cf*bm;cf=None;y=(c*LWc).sum(0,keepdim=True);lg=torch.log(c+.004);rg,gb,rb=lg[0]-lg[1],lg[1]-lg[2],lg[0]-lg[2];lg=None
    # skin = the face only, as one closed smooth region (sheen, eyes, teeth, hairline inside it). Hands cannot be told from key-lit cloth by colour:
    # both go through the cloth path and keep a part of their own hue, so nothing flips between frames
    face=sm((gauss((sm((rb-.30)/.30)*sm((y[0]-.012)/.03)*a)[None,None],16.)[0,0]-.20)/.22)*sm(head*1.6)
    skin=torch.maximum(gauss(face[None,None],3.)[0,0],gauss(sk2[None,None],1.5)[0,0]).clamp(0,1)
    if not os.environ.get('SKALL'):                # skin is the head and the hands; orange-lit cloth has the same hue and was relit as skin (brown patches with hard edges)
        gpx_=gauss(TF.max_pool2d(gun[None],161,1,80),12.)[0]                  # where the rifle is: this frame and two frames either side (in a frame smeared by motion the rifle test finds nothing, and the hand on the grip was then shaded as cloth for that one frame)
        for j_ in (i-2,i-1,i+1,i+2):
            g_=gunprox(j_)
            if g_ is not None:gpx_=torch.maximum(gpx_,g_)
        if 219<=i<=241:gpx_=gpx_*sm((xx-580)/30.)                   # f219-241: the jacket left of the grip (x 470-575, y 800-890) is lit orange and sat inside the neighbourhood of the rifle, so it was kept as hand skin (orange patches). The hand is right of x 640 in all these frames (measured on v3_3p)
        hp0=torch.exp(-(((xx-ex)/150)**2+((yy-ey+20)/170)**2)**2.);pr0=torch.maximum(torch.maximum(sm(hp0*2.2),(gauss(TF.max_pool2d(sm((gauss(skin[None,None],11.)-.6)/.2),41,1,20),6.)[0,0]*gpx_[0]*(1. if i<260 else 0.)).clamp(0,1)),(sm((85-yy)/30) if 335<=i<=359 else sm((200-yy)/60)));skin=skin*gauss(pr0[None,None],4.)[0,0].clamp(0,1)     # f336-359: the raised hand is above y 50, and the orange-lit sleeve edge at y 100-160 was kept as skin by the top zone
        if i>=288 and P['SKB']>-900:skin=skin*sm((ey+float(np.interp(i,[288,295,297,300,321,326,334,345,359],[112,108,104,95,90,68,62,50,50]))+P['SKB']-yy)/18.)*sm((ex+float(np.interp(i,[288,298,304],[135,135,500]))-xx)/20.)   # head bowed: the collar fur under the chin is not skin
    hp0=j_=pr0=None
    jw_=JAW(i) if i<100 else FACE(i)      # f100-231: the dark side of the face, facekeys.py. f0-20: the jaw in deep shadow was cloth for the skin test: the axolotl lit it twice as bright as the cheek above, with a level line between them
    if jw_ is not None:skin=torch.maximum(skin,T(jw_)*a)
    hk_=HANDK(i)
    if hk_ is not None:skin=torch.maximum(skin,T(hk_)*sm((rg0-.08)/.08)*a)
    hk_=None
    hk_=HAND2(i)
    if hk_ is not None:skin=torch.maximum(skin,T(hk_)*sm((rg0-.08)/.08)*a)
    hk_=None
    if i==62:skin=torch.maximum(skin,gauss((sm((1.-((xx-1101)/30.)**2-((yy-1022)/88.)**2)/.35)*sm((rg0-.10)/.12)*a)[None,None],2.)[0,0])      # f62: the trigger hand is smeared and half green, it fell under the skin test for one frame and went grey between f60 and f63
    rg0=None
    if GV:skin=GV.skin_in(i,skin,a)
    hair2=gauss((sm(torch.exp(-(((xx-ex)/270)**2+((yy-ey-10)/250)**2)**1.6)*2.2)[None]*sm((P['HY']-gauss(y00[None],2.5)[0])/.06)*sm((ey+60-yy)/40)[None]*a[None])[None],6.)[0]*P['HAIR2']
    hair3=sm(torch.exp(-(((xx-ex)/270)**2+((yy-ey-10)/250)**2)**1.6)*2.2)[None]*sm((P['HY3']-gauss(y00[None],2.5)[0])/.08)*sm((ey+60-yy)/40)[None]*a[None]*(1-skin[None])*P['HAIR2'];hairU=(gauss(torch.maximum(torch.maximum((sm(head*2.2)*(1-skin)*sm((ey+70-yy)/40)*a)[None],hair2),hair3)[None],5.)[0]*a[None]).clamp(0,1);hair3=None          # all of the hair, back of the head included (the tracked point sits on the face)
    if jw_ is not None:hairU=hairU*(1-T(jw_)[None])          # the dark cheek and brow were hair down to a level line at ey+60: no mint above it, all of it below
    jw_=None
    if float(gun.max())>.5 and not os.environ.get('NOGCC'):
        import cv2 as _cv,numpy as _np;lb_=_cv.connectedComponentsWithStats((gun[0]>.3).cpu().numpy().astype('uint8'),connectivity=8);ar_=lb_[2][1:,4]
        if len(ar_)>1:kp_=torch.from_numpy(_np.isin(lb_[1],_np.where(ar_>=P['GCC']*ar_.max())[0]+1).astype('float32')).to(gun.device);gun=gun*(gauss(kp_[None,None],5.)[0,0]*2.).clamp(0,1)[None]      # an orange-lit sleeve far from the rifle is not gun metal: keep the rifle's own pieces only
    ar_=kp_=lb_=None
    gun=gun*(1-hairU)                              # dark neutral hair outside the face ellipse was taken for gun metal: that was the black patch on the crown
    # the studio key is orange. In the forest the key is the moon: on cloth and metal it turns to white light, on skin it sinks to the fill level
    # true orange (key on grey metal, rope) goes fully to white light; red-brown (hands, key on navy) keeps a part of its hue
    wk=sm((rb-.12)/.75)*(P['NEUT']+(1-P['NEUT'])*sm((gb-.18)/.30));KP=P['KEEP'];wk=wk*(1-KP);cn=c*(1-wk)+y*wk;kw=gauss(sm((rb-.4)/.8)[None,None],5.)[0];cn=cn*(1-P['KEYC']*(1-KP)*kw);cn=y+(cn-y)*(1-(1-P['KSATC'])*KP*kw);go=gauss((sm((gb-.10)/.22)*sm((rb-.5)/.5))[None,None],3.)[0]*KP;yg=(cn*LWc).sum(0,keepdim=True);cn=yg+(cn-yg)*(1-(1-P['KSATG'])*go);yg=None;go=torch.maximum(go,gun*sm((rb-.3)/.5)[None]);go=None;yk=(cn*LWc).sum(0,keepdim=True);cn=cn/(1+P['ROLL']*(1-.75*KP)*(1-.8*gun)*(yk-.04).clamp(min=0))
    # the warm key on cloth is a light, not a pixel colour: the orange is divided out of every warm cloth pixel (brown fibre stays brown, not orange paint)
    # and comes back through a low-frequency light map KL. Real red (embroidery) keeps its own colour
    cl_=((1-skin)*(1-gun[0])*a)[None];red_=(sm((rg-.90)/.25)*sm((.25-gb)/.2))[None];rg=None;wS=P['STN']*cl_*(1-red_);kwp=sm((rb[None]-.25)/.6);ycn=(cn*LWc).sum(0,keepdim=True)
    alb=cn/(1+kwp*(V3(1.45,1.,.60)-1));alb=alb*ycn/(alb*LWc).sum(0,keepdim=True).clamp(min=1e-5);alb=ycn+(alb-ycn)*(1-.45*kwp);ycn=None;cn=cn*(1-wS)+alb*wS;alb=None
    KL=(gauss((kw*cl_)[None],26.)[0]/gauss(cl_[None],26.)[0].clamp(min=.02)).clamp(0,1)
    # face: the key is a smooth light map, not a per-pixel mask. Its colour is divided out (skin stays brown, eyes and teeth stay white),
    # then the large light-and-shade of the studio is pressed to one fill level, wrinkles and eyes keep their contrast
    w_=sm((rb-.30)/.30)*a;kx=sm((rb-.92)/.62);kxs=(gauss((kx*w_)[None,None],14.)[0]/gauss(w_[None,None],14.)[0].clamp(min=.02)).clamp(0,1)
    cs=c/(1+kxs*(1-KP)*(V3(1.42,1.,.55)-1));ys=(cs*LWc).sum(0,keepdim=True);fm=(skin*a)[None]
    Ls=gauss((ys*fm)[None],16.)[0]/gauss(fm[None],16.)[0].clamp(min=.02);cs=cs*(.105/Ls.clamp(min=.03))**(P['FLAT']*(1-KP));Ls=None;ys=(cs*LWc).sum(0,keepdim=True);cs=cs/(1+2.4*(1-.6*KP)*(ys-.13).clamp(min=0))
    l2=torch.log(cs+.004);m2=l2.mean(0,keepdim=True);x2=(l2[0:1]-l2[2:3]-.80).clamp(min=0)*(1-KP);cs=(torch.exp(m2+(l2-m2)*((P['SSAT']*(1-KP)+P['KSAT']*KP)/(1+1.3*x2)))-.004).clamp(min=0);l2=m2=x2=None     # what is left of the orange in the hottest sweat: continuous, no edge
    cs=torch.cat([cs[:2],torch.minimum(cs[2:],cs[:1]*.95)]) if KP<.5 else cs
    if KP>.5:
        ys=(cs*LWc).sum(0,keepdim=True);yb_=gauss((ys*fm)[None],14.)[0]/gauss(fm[None],14.)[0].clamp(min=.02);ex_=(ys-yb_*1.2).clamp(min=0);cs=cs*(1-P['HLS']*ex_/ys.clamp(min=1e-4));hk=sm(ex_/.05)
        ys=(cs*LWc).sum(0,keepdim=True);cs=ys*V3(1.12,.98,.86)*hk*P['HLM']+cs*(1-P['HLM']*hk);ys=(cs*LWc).sum(0,keepdim=True);cs=cs/(1+1.3*(ys-.11).clamp(min=0))                                                                                  # studio kicker sheen is not bluer than the skin under it
    ex_=fm=hk=yb_=None
    if os.environ.get('DBG'):
        d=TH/'dbg';d.mkdir(exist_ok=True);x0=int(min(max(ex-200,0),1520));y0=int(min(max(ey-190,0),700));cr=lambda t:(t[...,y0:y0+380,x0:x0+400].clamp(0,1)**.4545*255).byte().cpu().numpy()
        cv.imwrite(str(d/f'{i:04d}_kx.png'),np.hstack([cr(kx),cr(skin),cr(wk),cr(ys[0]*4),cr(y[0]*2)]));cv.imwrite(str(d/f'{i:04d}_cs.png'),np.hstack([cr(c*2).transpose(1,2,0)[:,:,::-1],cr(cs*4).transpose(1,2,0)[:,:,::-1],cr(cn*4).transpose(1,2,0)[:,:,::-1]]))
    cr=kx=wk=ys=None
    # ---- surface normals of the plate (MoGe-2, AE/third/normals). x right, y down, z toward the lens. Without a file: soft volume from the matte
    nf=TH/'normals'/f'{i:04d}.npz'
    dz=torch.full_like(xx,ACT_D)
    if nf.exists():
        Z_=np.load(nf);dd=TF.interpolate(T(np.nan_to_num(Z_['d'].astype('f4'),nan=0,posinf=0))[None,None],size=(H,W),mode='bilinear',align_corners=False)[0,0];mk_=(a>.6)&(dd>0)
        if int(mk_.sum())>500:md=dd[mk_].median();dz=torch.where(dd>0,ACT_D*dd/md,torch.full_like(dd,ACT_D)).clamp(ACT_D-.45,ACT_D+.45);dz=gauss(dz[None,None],2.5)[0,0]      # relief of the body in metres around the card
        nn=T(Z_['n'].astype('f4')/127).permute(2,0,1)[None];nn=gauss(nn,1.2);N=TF.interpolate(nn,size=(H,W),mode='bilinear',align_corners=False)[0]*V3(1,1,-1);N=N/N.norm(dim=0,keepdim=True).clamp(min=1e-3)
    else:N=shape(a)
    Z_=dd=md=mk_=nf=nn=None
    # ---- the light is read from the forest that is behind him in this frame: what lies to his right lights his right side, and so on.
    # Nothing here is tied to one background: black, level, colour and direction all come from the plate that was put in
    S=probe(i,bg,a);El,Er,Eu,Ed,Ec=S['E'];Ym=S['Ym'];Cm=S['Cm'];Cb=S['Cb']
    wd=lambda L,w=.35:((N[0]*L[0]+N[1]*L[1]+N[2]*L[2]+w)/(1+w)).clamp(min=0)
    RY=rays(i);Pa=CAMO[:,None,None]+RY[0]*dz;Rw=RY[1]
    def ncv(d):c_=Rw.T@d;return (float(c_[0]),float(-c_[1]),float(c_[2]))             # world direction -> the axes of the normals (x right, y down, z to the lens)
    AO=shS=shM=ka=torch.zeros_like(xx);SD=scened(i) if not BGW else None;hm_=gauss(head[None,None],12.)[0].clamp(0,1);hm_=None;y1_=(c*LWc).sum(0,keepdim=True);rimk=torch.ones_like(y1_);y1_=None
    if SHON:
        AO=sm((dz-gauss(dz[None,None],9.)[0,0]-.006)/.03)*a                                                                  # d. creases and contact lines: where the surface lies deeper than what is around it
        shS=gauss(sss(RY,dz,a,Ldir=SOFTD,reach=.45)[None,None],2.5)[0,0];shM=gauss(sss(RY,dz,a,Ldir=MOOND,reach=.6)[None,None],1.5)[0,0]     # c. his own body between a surface and the sky light / the moon
        if SD is not None:
            lfm=sm((ACT_D-.12-SD)/.1)                                                                                         # a. leaves nearer to the lens than he is, on the lamp side: their shadow falls on him and moves when they move
            if float(lfm.mean())>.002:ka=cast(RY,pyr(lfm),dz,Lpos=KEYP,size=P['KSZ'],card=float(SD[lfm>.5].median()))*a
    SD=lfm=None
    LMOON=ncv(-MOOND);LKEY=ncv((KEYP-T([0.,.05,0.]))/(KEYP-T([0.,.05,0.])).norm())
    g1,g2=lspace(Pa,MOOND);leaf=gobo(g1,g2,i,1,3360.,1.6);g1=g2=None;beam=gauss(shafts(u,v,i)[None],7)[0,0]                                       # leaf shadows fall along the moonlight and bend over the body
    ga1,ga2=lspace(Pa,T(LAMP['AmberKey']['d']));gk_=gobo(ga1,ga2,22*np.sin(i*2*np.pi/52)+10*np.sin(i*2*np.pi/23+1.3),2,2400.,1.1);ga1=ga2=None;shim=(.70+.60*sm((gk_-.30)/.4)) if RLON else 1.;shim=shim*(1-.7*ka)                              # the amber key comes through leaves: it wavers a little
    move=(.22+1.15*leaf)*(1-.30*sm((yy-760)/300.))+.9*beam
    if not RLON:move=torch.ones_like(move);beam=beam*0
    moon=(V3(.34,.68,1.0)/.565*Ym*P['MOON']*wd(LMOON,.15)[None]*move+V3(.34,.68,1.0)/.565*Ym*P['BEAMK']*beam*wd(LMOON,.5)[None])*(1-.8*shM);LMOON=None
    ew_=(1-P['MEDGE'])+P['MEDGE']*sm((gauss(a[None,None],5.)[0]-.58)/.40)       # the normals of the last pixels before the outline tilt to the sky and catch the whole moon: a light band (+8 L* on the crown); the moon fades in over 6 px
    side_=Er*wd((.83,0,-.55))[None]+El*wd((-.83,0,-.55))[None];El=Er=None;ys_=(side_*LWc).sum(0,keepdim=True);yk2=P['SKNEE']*Ym;side_=side_*(torch.where(ys_>yk2,yk2+(ys_-yk2)/(1+(ys_-yk2)/yk2),ys_)/ys_.clamp(min=1e-6));yk2=ys_=None;irr=(side_*P['SIDE']+Eu*wd((0,-.85,-.5))[None]*(.55+.6*move)*(1-.7*shS)+Ed*wd((0,.92,-.38))[None]*.8+moon*ew_+(Cm*.55+Ec*.45)*wd((0,0,1.),.7)[None]*P['FILL'])/Ym;Ec=Ed=ew_=None
    kkc=(KP*gauss(kw[None],6.)[0]).clamp(0,1);kw=None;kks=(KP*gauss(kxs[None],16.)[0]).clamp(0,1);kxs=None;fr=(1-N[2].clamp(0,1))**2*(1-.5*head)*(1-hairU[0]*(1-((1-gauss(a[None,None],4.)[0,0])*2.2).clamp(0,1)*P['HRIM']))*(1+.8*KP*N[0].clamp(min=0))*(1. if RLON else 0.)*(1-.85*(kkc*(1-skin)+kks*skin)[0])*rimk[0];sy_=(side_*LWc).sum(0,keepdim=True)/Ym
    if not RLON:irr=((irr*a).sum((1,2),keepdim=True)/a.sum().clamp(min=1)).expand_as(irr)                                                # relight off: one flat grade, no direction
    irr=irr+(side_*(.35+1.1*sy_.clamp(max=2.5))+(moon+Eu*wd((0,-.85,-.5))[None])*.5)/Ym*fr[None]*P['RIM'];Eu=fr=moon=side_=wd=None                                 # rim: strong where the forest beside that edge is bright, none where it is dark                                  # grazing surfaces take more of the back light: the rim follows the real folds
    hairm=hairU;band_=((1-gauss(a[None,None],4.)[0])*2.2).clamp(0,1);irr=irr*(1-.55*AO)          # hair: dark brown / black as shot; the moon only in the 6-10 px inside the outline
    if RLON:im_=(irr*a).sum((1,2),keepdim=True)/a.sum().clamp(min=1);irr=im_+(irr-im_)*P['CON'];fl_=.20*im_;irr=.5*((irr+fl_)+torch.sqrt((irr-fl_)**2+(.18*im_)**2))+im_*.12                                   # same amount of forest light as the flat grade, spread by direction: lit sides brighter, turned-away sides darker
    fl_=im_=None
    irr=irr*(1-(1-P['HAIRK'])*hairm*(1-P['HBAND']*band_));band_=None          # hair after the contrast step: it is dark, not cut to black
    iy=(irr*LWc).sum(0,keepdim=True);ic=iy+(irr-iy)*P['TINT']*(1-.6*hairm)*(1-.55*kwp*wS);kwp=None;isk=iy+(irr-iy)*P['TINTS'];isk=gauss((isk*a[None])[None],6.)[0]/gauss(a[None,None],6.)[0].clamp(min=.05)
    hd_=sm((rb-.45)/.4)*(1-sm((gb-.18)/.30))*.8;gb=None                                                                                           # hands and other red-brown take less of the tint, a little lower
    hd_=hd_*(1-KP);g_=P['EA']*S['gain'];tc_=(irr/iy.clamp(min=1e-4)).clamp(0,3.);gl_=P['KGG']*shim*(kkc+(1-kkc)*(.40+.60*tc_)*.78*P['GSH']*(.7+.3*(iy/iy.mean().clamp(min=1e-3)).clamp(.5,1.6)));tc_=None;kkc2=torch.maximum(kkc*(1-wS)+KL*KP*wS,red_*cl_);KL=None;cloth=cn*g_*(((ic*(1-hd_)+(iy+(irr-iy)*.38)*.8*hd_)*(1-kkc2)+(P['KG']*(1-wS)+P['KGC']*wS)*shim*kkc2*(1+(V3(1.07,1.,.92)-1)*wS))*(1-gun)+gl_*gun);gl_=ic=irr=kkc2=wS=None;wbs=V3(*P['WBS'])*(1-KP)+V3(*P['WBSK'])*KP;KP=None
    ygc=(cn*LWc).sum(0,keepdim=True);ygm=(ygc*gun).sum()/gun.sum().clamp(min=1.);cloth=cloth*((ygc/ygm.clamp(min=1e-4)).clamp(.12,5.)**P['GCON']*gun+(1-gun));ygc=ygm=None        # gun: dark metal with bright edges, not one apricot level
    yg_=(cloth*LWc).sum(0,keepdim=True);gt_=P['GSHL']*(yg_*gun).sum()/gun.sum().clamp(min=1.);ex_g=(yg_-gt_).clamp(min=0);cloth=cloth*(1-gun+gun*(gt_+ex_g/(1+ex_g/gt_.clamp(min=1e-4)))/yg_.clamp(min=gt_).clamp(min=1e-6));ex_g=gt_=None       # gun highlights roll off above 1.5x its own mean: no chalky patches
    yg_=(cloth*LWc).sum(0,keepdim=True);cloth=cloth*((yg_/gauss(yg_[None],3.)[0].clamp(min=1e-5)).clamp(.3,3.)**P['GDET']*gun+(1-gun))*(1-(1-V3(*P['CLR']))*(1-kkc)*(1-gun));yg_=None
    sk=cs*P['ES']*S['gain']*(wbs*(.45+.55*isk/isk.mean().clamp(min=1e-3)*.9)*(1-kks)+P['KGS']*shim*kks);cs=isk=shim=wbs=None
    # neck and ear in the studio kicker lie outside the face region and would turn to blue paint: next to the face, lit skin keeps a skin hue
    nz=(sm((gauss(face[None,None],14.)[0,0]-.08)/.2)*sm((y[0]-.022)/.03)*(1-skin))[None];face=None;cy=(cloth*LWc).sum(0,keepdim=True);cloth=cloth*(1-.8*nz)+cy*V3(1.12,.96,.84)*.8*nz;cy=nz=None
    out=cloth*(1-skin)+sk*skin;cloth=sk=None
    # ambient of the forest in the shadows: his blacks sit on the blacks measured around him
    occ=sm(gauss(y[None],6)[0]/.03)*.6+.4;y=None
    kk_=(kkc*(1-skin)+kks*skin);out=out+Cb*P['AMBADD']*occ*(1-P['HAMB']*hairm)*(1-P['AMBS']*skin)*(1-.7*kk_)+V3(.0016,.0011,.0010)*skin*S['gain'];kk_=occ=None
    yk=(cn*LWc).sum(0,keepdim=True);cn=None;fab=yk/(1+3.2*yk);yk=None;albc=(V3(.9,1.,1.05)*(1-skin)+V3(1.5,.86,.68)*skin)*(.018+.42*fab)
    # forest behind him wraps into the last pixels of the contour
    inner=((1-gauss(a[None,None],P['WRAPS'])[0,0])*1.5).clamp(0,1)*a;out=out+gauss(bg[None],10)[0]*inner[None]*rimk*P['WRAP']*(0. if os.environ.get('NOLW') else 1.);L={'m_wrap':inner}
    if os.environ.get('NOLW'):P['RIM2']=0.             # light wrap: the brightness right behind the contour bleeds 2-3 px inward; nothing in front of dark forest
    # rim of the forest: the few pixels inside the contour take the light of what is right behind that edge. Bright forest (falls, shafts, glowing plants): clear cyan rim; dark forest: none
    if RLON:
        bgb=gauss(bg[None],14.)[0];by_=(bgb*LWc).sum(0,keepdim=True)/Ym;ed_=((1-gauss(a[None,None],1.6)[0])*1.6).clamp(0,1)*a[None]
        out=out+bgb*ed_*rimk*P['RIM2']*(by_.clamp(max=4.)**1.3)*(.35+.65*fab/fab.mean().clamp(min=1e-4)).clamp(max=2.)*(1-.6*(kkc*(1-skin)+kks*skin))
    bgb=by_=ed_=fab=rimk=None
    out=out+albc*glowmap*2.6
    if BGW and P['LAN']>0:          # the orange flower lanterns of the new plate (plate px 2020,480, about 7 m): a soft warm back light from wherever they are in this frame; colour on skin, brightness only on cloth
        u_=np.linalg.solve(HW[i],np.array([2020.,480.,1.]));sx_,sy_=float(u_[0]/u_[2]),float(u_[1]/u_[2]);r_=RY[0][:,H//2,W//2]+(RY[0][:,H//2,W//2+1]-RY[0][:,H//2,W//2])*(sx_-W//2)+(RY[0][:,H//2+1,W//2]-RY[0][:,H//2,W//2])*(sy_-H//2)
        Pl2=CAMO+r_*7.;gl=plamp(Pa,N,Rw,Pl2,2.2,.5)*sm((gauss(a[None,None],6.)[0,0]-.78)/.2)*(1-.9*sm(head*2.2))*(1-gun[0]);out=out+albc*gl*(V3(1.,.50,.18)*skin+V3(.62,.55,.50)*(1-skin))*P['LAN'];L['lan']=gl
    Pl2=gl=sx_=sy_=u_=None
    if RLON and axc is not None and axl>0:
        g=point(N,axc[0],axc[1],55.+.2*axc[2],.75*axc[2]+30,.05)*axl;Pl_=CAMO+RY[0][:,int(min(max(axc[1],0),H-1)),int(min(max(axc[0],0),W-1))]*(ACT_D-.14);sA=gauss(sss(RY,dz,a,Lpos=Pl_,reach=1.2)[None,None],2.)[0,0] if SHON else 0;L['m_e_axolight']=sA*a;g=g*(1-.35*skin)*(1-.85*sA);out=out+albc*g*V3(.14,1.05,.62)*2.2;L['axo']=g
    Pl_=sA=None
    k=flick2(i,True) if RLON else 0
    if not nof and (k>0):
        D=DIR[i];m=XY[i]+np.array([D[0],-D[1]])*30;mx_,my_=int(min(max(m[0],0),W-1)),int(min(max(m[1],0),H-1));bx_,by_2=int(min(max(XY[i][0]-D[0]*25,0),W-1)),int(min(max(XY[i][1]+D[1]*25,0),H-1));wn_=(slice(max(by_2-45,0),by_2+45),slice(max(bx_-45,0),bx_+45));mk2=a[wn_]>.5;dm_=float(dz[wn_][mk2].median()) if int(mk2.sum())>40 else ACT_D-.3;out_=max(0.,-m[0],m[0]-(W-1),-m[1],m[1]-(H-1));Pm_=CAMO+ray1(RY,m[0],m[1])*(dm_-.06*max(0,D[2])-out_*dm_/RY[2]*D[2]/max((D[0]**2+D[1]**2)**.5,.2));sF=gauss(sss(RY,dz,a,Lpos=Pm_,reach=1.6,steps=20,bias=.05)[None,None],2.)[0,0] if SHON else 0;L['m_f_flash']=sF*a;L['Pm']=Pm_;g=plamp(Pa,N,Rw,Pm_,P['FLR'],-.25)*sm((P['FLD']-(Pa-Pm_[:,None,None]).norm(dim=0))/(.6*P['FLD']))*k*(1-.9*sF)*P['FLG'];L['m_f_light']=g*a;inner=torch.exp(-((xx-XY[i][0])**2+(yy-XY[i][1])**2)/30.**2)*k;out=out+albc*(g*2.6+inner*.9)*V3(1.3,.075,.42);L['flash']=g
    D=Pa=Pm_=albc=bx_=by_2=dm_=g=inner=m=mk2=mx_=my_=out_=sF=None
    # the air between lens and body: same haze as the depth he hangs in
    amb=gauss(bg[None],110)[0];k=AIRK*P['AIRA']*(1-.7*gun[0])*(.75+.5*leaf)*(1-.20*head)*(1+1.5*(dz-ACT_D)).clamp(.5,1.7)*(1-P['AIRS']*skin)*(1-.5*hairm[0]);leaf=None;out=out*(1-k)+(amb*.6+Cm*.4)*k;amb=None
    ya_=float(((out*LWc).sum(0)*a).sum()/a.sum().clamp(min=1));lf_=min(1.3,max(1.,P['LIFT']*Ym/max(ya_,1e-5)))**.8;out=out*lf_;L['lift']=lf_
    yq0=(out*LWc).sum(0);sel=yq0[a>.9]
    if sel.numel()>500:
        sel=sel[::max(1,sel.numel()//200000)];p3=float(torch.quantile(sel,.04));tb=float((Cb.reshape(3)*LWc.reshape(3)).sum())*P['BLK']
        if p3>tb:tb=max(tb,.55*p3);d_=p3-tb;ya2=float(sel.mean());y_=yq0[None].clamp(min=1e-6);yn_=torch.where(y_>=p3,y_-d_,tb*(y_/p3)**(p3/tb));out=out*torch.maximum(yn_/y_,torch.full_like(y_,.4))*min(1.1,ya2/max(ya2-d_,1e-5))       # his darkest 4 % sat above the forest's black beside him: a veil. It comes off, the mean stays
        L['blk']=(p3,tb)
    Cb=d_=p3=sel=tb=y_=ya2=yn_=yq0=None
    _cb=[int(v) for v in os.environ['DBGC'].split(',')] if os.environ.get('DBGC') else None;_c=(lambda n,t:print('DBGC',n,[round(float(v),4) for v in t[:,_cb[1]:_cb[3],_cb[0]:_cb[2]].mean((1,2))])) if _cb else (lambda n,t:None);_c('relit',out)
    yh_=(out*LWc).sum(0,keepdim=True);wh_=hairU*sm((gauss(a[None,None],3.)[0]-.6)/.3);lh_=gauss((yh_*wh_)[None],9.)[0]/gauss(wh_[None],9.)[0].clamp(min=.02);th_=(yh_*wh_).sum()/wh_.sum().clamp(min=1.);wh_=None;out=out*(1-hairU)+out*((th_/lh_.clamp(min=1e-6)).clamp(.3,5.)**P['HFLAT'])*P['HLIFT']*hairU
    yq=(out*LWc).sum(0,keepdim=True);hp_=torch.exp(-(((xx-ex)/150)**2+((yy-ey+20)/170)**2)**2.);prior=torch.maximum(torch.maximum(sm(hp_*2.2)[None],(gauss(TF.max_pool2d(sm((gauss(skin[None,None],11.)-.6)/.2),41,1,20),6.)[0]*gpx_*(1. if i<260 else 0.)).clamp(0,1)),(sm((200-yy)/60))[None]);gpx_=None;clq=(a[None]*(1-gun)*(1-skin*prior)).clamp(0,1);rp_=red_*sm((.5-gauss(red_[None],8.)[0])/.2);ez_=sm((ey+P['EZY']-yy)/40.);wq=(clq*(1-rp_)*(1-sm(hp_*2.2)[None]*sm((.09-tex0)/.03)[None]*(1-skin)*ez_[None])*sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)+.05)/.3)*P['CDS']).clamp(0,1);out0_=out;out0_=None
    if os.environ.get('DBGQ'):
        _w=lambda n,t:cv.imwrite(f'E:/GreenScreen_3D/AE/third/dbgq/{i:04d}_{n}.png',(t.reshape(H,W).clamp(0,1)*255).byte().cpu().numpy())
        _w('hairU',hairU);_w('yh',yh_*8);_w('lh',lh_*8);_w('yq',yq*8);_w('kkc',kkc);print('th',float(th_),flush=True);_w('hairm',hairm);_w('hair2',hair2);_w('head',sm(head*2.2));_w('y00',y00*4);_w('tex0',tex0*6);_w('wq',wq);_w('prior',prior);_w('skin',skin);_w('gun',gun);_w('clq',clq);_w('rp',rp_);_w('rb',sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)+.05)/.3))
    hair2=lh_=prior=th_=yh_=None
    _c('prepost',out);_c('wq',wq.expand(3,-1,-1));_c('plate',c0 if 'c0' in dir() else out)
    we_=(sm(hp_*2.2)*(1-skin)*sm((.09-tex0)/.03)*sm((rb-.25)/.2)*a*ez_)[None]*P['EAR'];ez_=rb=tex0=None;wn_=(clq*(1-wq)*(1-rp_)).clamp(0,1);cr_=gauss((out*wn_)[None],30.)[0]/gauss((yq*wn_)[None],30.)[0].clamp(min=1e-6);cg_=(out*wn_).sum((1,2),keepdim=True)/(yq*wn_).sum().clamp(min=1e-6);kc_=sm(gauss(wn_[None],30.)[0]/.05);wn_=None;cr_=cr_*kc_+cg_*(1-kc_);cg_=kc_=None;wqs=((gauss(wq[None],P['CDW'])[0]*1.7).clamp(0,1)*clq*(1-rp_)).clamp(0,1);wq=None;out=out*(1-wqs)+yq*cr_*(1-P['CDK'])*wqs;cr_=wqs=None;yq=(out*LWc).sum(0,keepdim=True);cv_=(clq*(1-rp_)*(1-hairU)).clamp(0,1);out=out*(1-cv_)+(yq+(out-yq)*P['CLSAT'])*P['CLV']*cv_;yq=(out*LWc).sum(0,keepdim=True);cp_=gauss(y00[None],1.)[0];b0_=(torch.exp(lg0[2])-.004).clamp(min=0).reshape(1,H,W);rb0_=(lg0[0]-lg0[2]).reshape(1,H,W);nw_=cv_*sm((.3-rb0_)/.3);kb_=(cp_*nw_).sum()/(b0_*nw_).sum().clamp(min=1e-6);kw_=sm((rb0_-P['CKT'])/.6)*P['CKL']*(1. if float(nw_.sum())>500 else 0.);nw_=None;cp_=cp_*(1-kw_)+torch.minimum(cp_,gauss(b0_[None],1.)[0]*kb_)*kw_;b0_=kb_=None;cs_=cv_.sum().clamp(min=1.);cl2_=(cp_/((cp_*cv_).sum()/cs_).clamp(min=1e-5)).clamp(.08,8.)**P['CSTE'];cp_=None;cl2_=cl2_/((cl2_*cv_).sum()/cs_).clamp(min=1e-5);cy_=(yq*cv_).sum()/cs_;out=out*(1-cv_)+out*((cy_*cl2_/yq.clamp(min=1e-6)).clamp(.12,8.)**P['CST'])*cv_;cl2_=cv_=cy_=None;yq=(out*LWc).sum(0,keepdim=True);out=out*(1-we_)+yq*V3(1.30,.90,.74)*we_;we_=None;rr_=(rp_*cl_).clamp(0,1);cl_=rp_=None;out=out*(1-rr_)+(yq+(out-yq)*P['REDS'])*.9*rr_;rr_=None;mg_=sm(((torch.minimum(out[0:1],out[2:3])-out[1:2])/(out.sum(0,keepdim=True)+1e-6)-.015)/.08);wq2=((clq*(1-red_)+gun).clamp(0,1)*mg_*.85);clq=mg_=red_=None;out=out*(1-wq2)+yq*V3(.90,1.,1.12)*wq2;wq2=None;wg=(gun*P['GDS']).clamp(0,1);ygm2=(yq*gun).sum()/gun.sum().clamp(min=1.);out=out*(1-gun)+out*(P['GMID']+(1-P['GMID'])*sm((yq/ygm2.clamp(min=1e-5)-1.6)/2.4))*gun;ygm2=None;yq=(out*LWc).sum(0,keepdim=True);gp_=gauss(y00[None],1.)[0];gs_=gun.sum().clamp(min=1.);rl_=(gp_/((gp_*gun).sum()/gs_).clamp(min=1e-5)).clamp(.12,7.)**P['GST'];rl_=rl_*(gauss(iy[None],1.5)[0]/((iy*gun).sum()/gs_).clamp(min=1e-6)).clamp(.3,3.2)**P['GIR'];iy=None;rl_=rl_/((rl_*gun).sum()/gs_).clamp(min=1e-5);gy_=(yq*gun).sum()/gs_;gs_=None;gw_=(gun*P['GSTW']).clamp(0,1);gq_=rl_[gun>.6];gq_=float(torch.quantile(gq_[::max(1,gq_.numel()//100000)],.88)) if gq_.numel()>200 else 1e9;nh_=sm((gp_/gauss(gp_[None],6.)[0].clamp(min=1e-5)-P['GNT'])/.35)*sm((rl_/gq_-.5)/.5);gp_=gq_=None;out=out*(1-gw_)+out*(gy_*rl_/yq.clamp(min=1e-6)).clamp(.15,6.)*(1+P['GHB']*nh_)*gw_;gw_=rl_=None;yq=(out*LWc).sum(0,keepdim=True);gm_=yq[gun>.6];gm_=float(torch.quantile(gm_[::max(1,gm_.numel()//100000)],.5)) if gm_.numel()>200 else 1.;out=out*(1-gun)+out*((yq/max(gm_,1e-6)).clamp(min=1.)**((P['GGAM']-1.)*(1-nh_)))*gun;gm_=None;yq=(out*LWc).sum(0,keepdim=True);g7_=yq[gun>.6];g7_=float(torch.quantile(g7_[::max(1,g7_.numel()//100000)],.70)) if g7_.numel()>200 else 1e9;out=out*(1-gun)+out*(1-P['GTOP']*sm((yq/max(g7_,1e-6)-1.)/.5)*(1-nh_))*gun;g7_=nh_=None;yq=(out*LWc).sum(0,keepdim=True);g9_=yq[gun>.6];g9_=float(torch.quantile(g9_[::max(1,g9_.numel()//100000)],.92)) if g9_.numel()>200 else 1.;out=out*(1-gun)+out*((yq/g9_).clamp(max=1.)**P['GCRV']).clamp(min=P['GFLR'])*gun;g9_=None;yq=(out*LWc).sum(0,keepdim=True);yk_=P['GKNEE']*Ym;ygk=torch.where(yq>yk_,yk_+(yq-yk_)/(1+(yq-yk_)/yk_),yq);yk_=None;out=out*(1-gun)+out*(ygk/yq.clamp(min=1e-6))*gun;ygk=None;yq=(out*LWc).sum(0,keepdim=True);gh_=torch.maximum(sm((yq/gy_.clamp(min=1e-5)-1.8)/2.5)*.55,sm((yq/gy_.clamp(min=1e-5)-P['GWA'])/P['GWB'])*sm((rb0_-.5)/.6)*P['GWK']);gy_=None;gt3_=V3(.84,1.,1.10)*(1-P['GBG'])+(Cm/(Cm*LWc).sum().clamp(min=1e-6))*P['GBG'];out=out*(1-wg)+yq*(gt3_*(1-gh_)+V3(*P['GWC'])*gh_)*wg;gh_=gt3_=wg=None;yq=(out*LWc).sum(0,keepdim=True);fo_=(torch.maximum(skin.reshape(1,H,W),hairU.reshape(1,H,W))*a.reshape(1,H,W)*sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)-P['FOT'])/.25)*torch.maximum(sm((yq/Ym-P['FOY'])/.6),((1-sm(hp_*2.2))*sm((yy-240)/40.)).reshape(1,H,W)*P['FOH'])).clamp(0,1);fo_=(gauss(fo_[None],P['FOB'])[0]*torch.maximum(skin.reshape(1,H,W),hairU.reshape(1,H,W))*a.reshape(1,H,W)).clamp(0,1);tz_=(sm((260-yy)/60)*(1-sm(hp_*2.2))).reshape(1,H,W)*(1. if i>=300 else 0.);hz_=((1-sm(hp_*2.2))*sm((yy-240)/40.)).reshape(1,H,W)*(1-tz_);fs_=P['FOS']+(P['FOSH']-P['FOS'])*tz_+(P['FOHS']-P['FOS'])*hz_;fv_=P['FOV']+(P['FOVH']-P['FOV'])*tz_+(P['FOHV']-P['FOV'])*hz_;hz_=tz_=None;xw_=max([max(0.,min(1.,(i-a_+2)/2.,(b_-i+2)/2.)) for a_,b_ in P['XOW']]);a_=b_=None;xo_=sm(((out[0:1]-out[2:3])/(out[0:1]+out[2:3]+1e-6)-P['XOT'])/.15)*xw_;out=out*(1-fo_)+(yq+(out-yq)*(1-fs_))*(1-fv_)*fo_;fs_=fv_=None
    if xw_>0:                                          # f244-257 hairline band, f295-298 forehead: the stage lamp left a strong orange band. Not desaturated (that turns grey): its colour is replaced by the colour of his own skin outside the band and it is dimmed
        y2_=(out*LWc).sum(0,keepdim=True);wk_=(skin.reshape(1,H,W)*a.reshape(1,H,W)*(1-fo_)).clamp(0,1);cs_=(out*wk_).sum((1,2),keepdim=True)/(y2_*wk_).sum().clamp(min=1e-6);x2_=(gauss((xo_*fo_)[None],3.)[0]*P['XOK']).clamp(0,1);out=out*(1-x2_)+y2_*cs_*(1-P['XOV'])*x2_
    cs_=fo_=wk_=x2_=xo_=xw_=None
    if 17<=i<=71 or 286<=i<=306:                       # f20-47: the hand under the rifle stood out bright apricot beside a brown face. f288-299: a pale patch in the middle of the forehead. Both are measured against the median of his face in the same frame
        y2_=(out*LWc).sum(0,keepdim=True);hd_=sm(hp_*2.2).reshape(1,H,W);fk_=(skin.reshape(1,H,W)*a.reshape(1,H,W)*hd_).clamp(0,1);yv_=y2_[fk_>.6]
        if yv_.numel()>800:
            cf_=(out*fk_).sum((1,2),keepdim=True)/(y2_*fk_).sum().clamp(min=1e-6);yf_=float(torch.quantile(yv_[::max(1,yv_.numel()//100000)],.5))
            if i<=71:
                kwo_=max(0.,min(1.,(i-18)/2.,(49-i)/2.));kw_=max(0.,min(1.,(i-16)/2.,(73-i)/2.));hk_=(skin.reshape(1,H,W)*a.reshape(1,H,W)*(1-hd_)*sm((yy-240)/40.).reshape(1,H,W)).clamp(0,1);g_=(sm((yy-780)/50.)*sm((xx-960)/60.)).reshape(1,H,W);r_=(y2_/max(yf_,1e-6)).clamp(min=1e-4);w_=(sm((r_-1.)/.3)*hk_*kwo_).clamp(0,1);o1_=out*(1-w_)+yf_*r_**P['HMG']*cf_*w_;w_=(hk_*kw_).clamp(0,1);cm_=(out/y2_.clamp(min=1e-6))*(1-P['HMT'])+cf_*P['HMT'];cm_=cm_/(cm_*LWc).sum(0,keepdim=True).clamp(min=1e-6);cm_=1+(cm_-1)*P['HMS'];out=o1_*(1-g_)+(out*(1-w_)+y2_*P['HMV']*cm_*w_)*g_      # v3d: colour only. Hue moved towards the face, saturation -30 percent, every pixel of the hand darker by the same factor so the shading between the fingers stays (v3c pressed only the bright parts and flattened it)      # hand: where it is brighter than the face it is brought down towards the face (ratio to the power .35) in the colour of the face, its own shading kept
            else:
                kw_=max(0.,min(1.,(i-286)/2.,(307-i)/7.));r_=(y2_/max(yf_,1e-6)).clamp(min=1e-4);w_=(sm((r_-P['FHK'])/.25)*fk_*kw_).clamp(0,1);out=out*(1-w_)+yf_*P['FHK']*(r_/P['FHK'])**P['FHS']*cf_*w_      # forehead: only what is much brighter than the median is pressed towards it, in the colour of the face
    cf_=cm_=fk_=hd_=hk_=hp_=kw_=kwo_=o1_=r_=w_=y2_=yf_=yv_=None
    sk_=skin.reshape(1,H,W)*a.reshape(1,H,W)
    if P['SCAP']>0 and float(sk_.sum())>500:          # skin is never brighter than the plate showed it (+3 L*), measured through both display curves at 18 px: the relight may shade him, not bleach him
        GWc=T([.299,.587,.114])[:,None,None];srf=lambda t:torch.where(t<.0031308,t*12.92,1.055*t.clamp(min=1e-6)**(1/2.4)-.055);lp_=lambda t:gauss((t*sk_)[None],P['SCR'])[0]/gauss(sk_[None],P['SCR'])[0].clamp(min=.02)
        Dp=lp_(srf(y00.reshape(1,H,W)));k_=torch.ones_like(Dp)
        for _ in range(5):Dc=lp_((agx(out*k_*EXPO)*GWc).sum(0,keepdim=True));k_=(k_*((Dp+P['SCM'])/Dc.clamp(min=1e-4))**2.2).clamp(.3,1.)
        k_=1-(1-k_)*P['SCAP'];out=out*(1-sk_)+out*k_*sk_;_c('cap',out)
        yq=(out*LWc).sum(0,keepdim=True);sv_=yq[sk_>.6]
        if sv_.numel()>500:          # the brightest skin faces are pressed a little, with a wide soft edge: no hard pale patch on the temple
            sv_=sv_[::max(1,sv_.numel()//100000)];q8=float(torch.quantile(sv_,.80));q98=float(torch.quantile(sv_,.985));pm_=gauss((sm((yq-q8)/max(q98-q8,1e-6))*sk_)[None],12.)[0];out=out*(1-P['SPK']*pm_)           # he is never more than a stop under the forest right around him
        lq_=lambda t:gauss((t*sk_)[None],P['SCR2'])[0]/gauss(sk_[None],P['SCR2'])[0].clamp(min=.02);Dq=lq_(srf(y00.reshape(1,H,W)))
        for _ in range(3):Dc=lq_((agx(out*EXPO)*GWc).sum(0,keepdim=True));out=out*(1-sk_)+out*(((Dq-P['SCN'])/Dc.clamp(min=1e-4)).clamp(min=1e-3)**2.2).clamp(1.,P['SCU'])*sk_          # and at 40 px the face is not darker than the plate showed it (-SCN): the lit side keeps its level, the lanterns are in the picture
    Dc=Dp=Dq=GWc=_=k_=lp_=lq_=pm_=q8=q98=srf=sv_=None
    if os.environ.get('DBGL'):print('actor mean',round(ya_,4),'ring',round(Ym,4),'ratio',round(ya_/Ym,3),'lift',round(lf_,3))
    Ym=lf_=ya_=None
    _c('post',out)
    if os.environ.get('DBGQ'):_w('ypost',(out*LWc).sum(0)*8);_w('yflat',yq*8)
    yq=None
    if GV:c=GV.unkey(i,c,a,[float(x) for x in Cm.reshape(3)])
    Cm=x=None
    if R4['ON']:out=relight4(i,c,a,bg,N,dz,RY,skin,hairU,gun,head,ex,ey,S,L,k,axc,axl,AO,shS,shM,move,beam,ka,DIR)
    elif P['HF']>0:
        # relight changes the low frequencies only: the detail under 2.5 px is the plate's, scaled with the light (same relative contrast on screen as in the plate).
        # g_ = slope of the plate's display curve over the slope of this comp's display curve at that level, so the ratio holds after the grade, not only in scene values
        wA=a[None];lo_=lambda t:gauss((t*wA)[None],2.5)[0]/gauss(wA[None],2.5)[0].clamp(min=.05);yo=(out*LWc).sum(0,keepdim=True);yl0=lo_(y00).clamp(min=1e-5);ol=lo_(out).clamp(min=1e-6)
        GW=T([.299,.587,.114])[:,None,None];dg=lambda t:torch.log((agx(t*EXPO)*GW).sum(0,keepdim=True).clamp(min=1e-4));s_o=((dg(ol*1.08)-dg(ol/1.08))/(2*np.log(1.08))).clamp(min=.15)
        sr=lambda t:torch.where(t<.0031308,t*12.92,1.055*t.clamp(min=1e-6)**(1/2.4)-.055);s_p=(torch.log(sr(yl0*1.08))-torch.log(sr(yl0/1.08)))/(2*np.log(1.08));g_=(s_p/s_o).clamp(.35,1.6)*P['HF']*(.80+.20*sm((yl0-.006)/.02));g_=g_*(1-sk_)+g_.clamp(max=P['SKX'])*P['SKG']*sk_
        ein=sm((gauss(a[None,None],1.3)[0]-.90)/.08)*(1-bm)*(1-sm((gauss(y00[None],1.2)[0]-.45)/.25))                                   # not in the last 2 px of the contour (no stair dots on the head arc), not on the blue marker spots
        out=out*(((y00+.0015)/(yl0+.0015))**g_/((yo+.0015)/(lo_(yo)+.0015)).clamp(min=.2)).clamp(.25,4.)**ein;cmk_=sm((gauss(y00[None],1.2)[0]-.45)/.25)*a[None]*P['CLIPS'];out=out*(1-cmk_)+lo_(out)*cmk_;kx_=(sm((gauss(rb0_[None],1.5)[0]-P['SKR'])/.7)*sm((gauss(torch.exp(lg0[0]).reshape(1,1,H,W),1.5)[0]-.45)/.3)*sk_*P['SKS']).clamp(0,1);lo4=lambda t:gauss((t*wA)[None],P['SKL'])[0]/gauss(wA[None],P['SKL'])[0].clamp(min=.05);out=out*(1-kx_)+lo4(out)*kx_;L['hfg']=g_[0]          # where the plate is clipped there is no texture to keep, only speckle: the highlight is smooth
    beam=bm=cmk_=dg=ein=ex=ey=g_=hairU=k=kx_=lg0=lo4=lo_=ol=rb0_=s_o=s_p=sr=yl0=yo=None
    L['hair']=hairm[0];hairm=None;L['headm']=sm(head*2.)*a;L['dz']=dz;dz=None;L['m_a_leaf']=ka;ka=None;L['m_a_canopy']=((1-sm((gk_-.30)/.4))*.46*(kkc*(1-skin)+kks*skin)[0]*a) if RLON else torch.zeros_like(xx);gk_=None;L['m_c_sky']=shS*a;shS=None;L['m_c_moon']=shM*a;shM=None;L['m_d_contact']=AO;AO=None;L['skin']=skin;L['gun']=gun[0];L['sk2']=sk2;sk2=None;L['move']=move;move=None;L['S']=S;S=None;L['kk']=(kkc*(1-skin)+kks*skin)[0];kkc=kks=None;L['RY']=RY;RY=None;L['LKEY']=LKEY;LKEY=None
    if WV and i<260:
        if not (TH/'weapon_v4/mask'/f'{i:04d}.png').exists() and not os.environ.get('W4MISS'):raise FileNotFoundError(f'rifle mask {i} is missing: the colour of the rifle would jump')
        out=(WVB if 161<=i<=223 else WV).weapon(i,out,c,a,gun,skin,y00,N,L=L)
    c=gun=skin=y00=None
    _c('end',out);_c=None
    if os.environ.get('DBGQ'):_w('yend',(out*LWc).sum(0)*8)
    _w=None
    q_=torch.cat([out*a,a[None]]);a=out=None
    return ((WVB if 161<=i<=223 else WV).link(i,q_) if WV and i<260 else q_),head,N,L

AIRK=float(os.environ.get('AIRK','.10'))
def bore(i,t=None):
    """1 inside the bore or in front of the muzzle plane, 0 behind the rim. Soft by the shutter of this frame"""
    m=0
    for s in(-.17,0,.17):
        x,y=mz(i+s);d=DIR[i][:2]*[1,-1];d=d/np.hypot(*d);p=(xx-x)*d[0]+(yy-y)*d[1];q=-(xx-x)*d[1]+(yy-y)*d[0];mi=max(4.,17.*math.sin(math.radians(TILT[i])));el=torch.sqrt((p/mi)**2+(q/17.)**2);m=m+torch.maximum(sm((1.05-el)*4),sm((p-.0)/3.5)*sm((el-.6)*3))/3
    return m
def proj(i,X):p=CAMT[i][:3,:3].T@X;return np.array([960+FO[i]*p[0]/-p[2],540-FO[i]*p[1]/-p[2],max(.05,-p[2])])
def ray(i,u,v,z=5.):return CAMT[i][:3,:3]@np.array([(u-960)*z/FO[i],-(v-540)*z/FO[i],-z])
def muzzle(i):
    """fl: light only, smk: thin smoke. Every shot has its own angle, size, spark set"""
    fl=np.zeros((H,W,3),'f4');smk=np.zeros((H//2,W//2),'f4')
    def box(x0,x1,y0,y1,s=1):return int(max(0,min(x0,W//s))),int(min(W//s,max(0,x1))),int(max(0,min(y0,H//s))),int(min(H//s,max(0,y1)))
    for b in fire:
        a=i-b
        if not 0<=a<=12 or not VIS[b]:continue
        g=np.random.default_rng(300+b);mu=ray(b,*XY[b]);ax=CAMT[b][:3,:3]@DIR[b];s1=np.cross(ax,[0,1.,0]);s1/=np.linalg.norm(s1);s2=np.cross(ax,s1)
        if a<=3:
            for n in range(int(g.integers(5,14))):
                th=g.uniform(0,6.28);cone=g.uniform(.05,.6);v=ax*g.uniform(.07,.30)+(s1*math.cos(th)+s2*math.sin(th))*cone*.20;lf=g.uniform(.6,3.4);ag=a+g.uniform(0,.9)
                if ag>lf:continue
                w1,w2=g.uniform(1.6,3.6,2);p1,p2=g.uniform(0,6.28,2);cu=g.uniform(.006,.024);dr=g.uniform(.9,1.9)
                f=lambda t:mu+ax*.02+v*(1-math.exp(-dr*t))/dr*1.1+(s1*math.sin(w1*t+p1)+s2*math.sin(w2*t+p2)-s1*math.sin(p1)-s2*math.sin(p2))*cu-np.array([0,.010,0])*t*t
                X=np.array([proj(i,f(q)) for q in np.linspace(max(0,ag-.42*g.uniform(.35,.95)),ag+.17,6)]);wd=(.7+1.7*g.random()**3)*5/X[-1,2];k=(1-ag/lf)**1.4*(.08+1.1*g.random()**3);c=np.array([1.,.09+.24*(1-ag/lf)**2,.20+.16*(1-ag/lf)]);X=X[:,:2]
                if np.hypot(*(X[-1]-X[0]))<7:continue
                x0,x1,y0,y1=box(X[:,0].min()-9,X[:,0].max()+10,X[:,1].min()-9,X[:,1].max()+10)
                if x1<=x0 or y1<=y0:continue
                Y,Xg=np.mgrid[y0:y1,x0:x1];best=0
                for m in range(5):
                    d=X[m+1]-X[m];q=np.clip(((Xg-X[m,0])*d[0]+(Y-X[m,1])*d[1])/max(1e-3,d@d),0,1);uu=(m+q)/5;best=np.maximum(best,np.exp(-(np.hypot(Xg-X[m,0]-q*d[0],Y-X[m,1]-q*d[1])/(wd*(.25+.75*uu)))**2)*(.06+.94*uu**1.5))
                fl[y0:y1,x0:x1]+=(best*k)[...,None]*c
        g=np.random.default_rng(800+b)
        for n in range(5):
            ag=a+.25*n;X=mu+ax*(.04+.16*(1-math.exp(-ag*.5)))+np.array([.012*math.sin(ag*.6+n),.010*ag,0])+g.normal(size=3)*.012*ag**.7;p=proj(i,X);rad=(.020+.014*ag)*FO[i]/p[2]/2;k=.10*min(1,(ag+.2)/1.2)*math.exp(-ag/4.5);x0,x1,y0,y1=box(p[0]/2-3*rad,p[0]/2+3*rad,p[1]/2-3*rad,p[1]/2+3*rad,2)
            if x1<=x0 or y1<=y0:continue
            Y,X_=np.mgrid[y0:y1,x0:x1];d2=((X_-p[0]/2)**2+(Y-p[1]/2)**2)/rad**2;smk[y0:y1,x0:x1]+=k*np.exp(-d2)*(.62+.38*np.sin(X_/rad*2.3+n+ag*.5)*np.sin(Y/rad*2.9-ag*.7+b))
    core=torch.zeros(H,W,device=dev);k=flicker(i)
    if k>0 and VIS[i]:
        g=np.random.default_rng(i);an=g.uniform(0,3.14);q=g.uniform(.6,1.25);n=5
        for s in np.linspace(-.17,.17,n):
            x,y=mz(i+s);d=DIR[i][:2]*[1,-1];d=d/np.hypot(*d);x,y=x+3*d[0],y+3*d[1];r2=(xx-x)**2+(yy-y)**2;u=(xx-x)*math.cos(an)+(yy-y)*math.sin(an);v=-(xx-x)*math.sin(an)+(yy-y)*math.cos(an);core+=k*(.34*torch.exp(-r2/(10*q)**2)+.030*torch.exp(-r2/(58.)**2))/n
    return T(fl).permute(2,0,1),core[None]*T([1.,.07,.42])[:,None,None],up(T(np.clip(smk,0,.5))[None,None])[0]
up=lambda x:TF.interpolate(x,size=(H,W),mode='bilinear',align_corners=False)
fog=lambda q,k,c=None:torch.cat([q[:3]*(1-k)+(FOGC*1.6)*k*q[3:],q[3:]])
gain=lambda q,g:torch.cat([q[:3]*T(g)[:,None,None],q[3:]])
LIFE=Path(os.environ.get('LIFE_DIR',str(PL)));AIR={k:float(os.environ.get(k.upper(),1.)) for k in('hazeF','hazeM','hazeN','dustF','dustN')}
def air3(z,name,i):
    q,_,_=npz(LIFE/f'T_{name}_{i:04d}.npz');return z if q is None or AIR[name]<=0 else over(z,q*AIR[name])
def lifep(n,i):f=LIFE/f'T_{n}_{i:04d}.npz';return f if f.exists() else PL/f'T_{n}_{i:04d}.npz'
SHUT=np.linspace(-.25,.25,7)
import json as _js;
def _leafback():
    if os.environ.get('NOLEAFBACK'):return set()
    b=os.environ.get('BGSEQ','').strip('/')
    if b in('','AE/bgq/deliver/T_seq_b'):return set(_js.load(open(TH/'sq_leafback.json')))
    t_=TH/f"sq_leafback_{b.split('T_seq_')[-1]}.json";q=_js.load(open(t_ if t_.exists() else TH/'sq_leafback_v4.json'))
    if q['src']!=b:raise SystemExit(f"sq_leafback_v4.json was made for {q['src']}, not {b}: run leafback_v4.py {b}")
    global LBCUT;LBCUT=q['cuts'];return set(q['back'])
LBCUT=None;LEAFBACK=_leafback()
def wide_t(i,t):
    j=min(359,max(0,i+(1 if t>0 else -1)));f=abs(t);Hm=HM[i]/HM[i][2,2]*(1-f)+HM[j]/HM[j][2,2]*f;M=T(np.linalg.inv(Hm));q=M[2,0]*xx+M[2,1]*yy+M[2,2];return (M[0,0]*xx+M[0,1]*yy+M[0,2])/q,(M[1,0]*xx+M[1,1]*yy+M[1,2])/q
LEAFG=float(os.environ.get('LEAFG','.62'));LEAFK=float(os.environ.get('LEAFK','2.2'));NEARBEAM=float(os.environ.get('NEARBEAM','.7'))
def shift(m,dx,dy):
    dx,dy=int(round(dx)),int(round(dy));q=torch.roll(m,(dy,dx),(-2,-1))
    if dy>0:q[...,:dy,:]=0
    if dy<0:q[...,dy:,:]=0
    if dx>0:q[...,:,:dx]=0
    if dx<0:q[...,:,dx:]=0
    return q
STZ=None
class _Nul(dict):
    def __setitem__(s,k,v):pass
def frame(i,ST,out,save=False):
    SPM=[0.]
    def look(z,m=0.):
        z=z+gauss(z[None].clamp(max=6),16)[0]*.026
        r2=((xx-960)/1150)**2+((yy-540)/760)**2;z=z*(1-.22*sm((r2-.35)/1.2))
        yz_=(z*LWc).sum(0,keepdim=True);sd_=float(os.environ.get('SHD','.008'));yz_=gauss(yz_[None],float(os.environ.get('SHDS','3.')))[0];gz_=z*((yz_+1e-5)/(yz_+sd_))**.5*(1+(V3(.93,.99,1.07)-1)*(sd_*4/(yz_+sd_*4)));mz_=1-m;z=z*(1-mz_)+gz_*mz_
        wcut=float(os.environ.get('CUTB','1'))*max(0.,min(1.,(310-i)/22.)) if i>=288 else 0.;zc_=z*V3(1+.045*wcut,1.,1-.085*wcut)*(1-float(os.environ.get('CUTD','.22'))*wcut);z=z*(1-mz_)+zc_*mz_                            # cut from first-person B: the first second of the return leans to its colour, then goes back
        return agx(z*EXPO).clamp(0,1)
    SPL=None
    if os.environ.get('SPLIT'):
        if str(R3/'AE/aep_v4') not in sys.path:sys.path.insert(0,str(R3/'AE/aep_v4'))
        import split_v4 as _sv;_sv._save0=getattr(_sv,'_save0',_sv.save);_sv.save=_retry(_sv._save0);from split_v4 import Split;SPL=Split(i,TH/os.environ['SPLIT'],look)
    def put(n,z,a=None):
        if SPL is not None:SPL.put(n,z,a,m=SPM[0])
    LO={} if save else _Nul();u,v=wide(i);pa0=matte(*plate(i)[::2])[None];fx_,_=fallpos(i);sd=-1. if fx_>float((pa0[0]*xx).sum()/pa0.sum().clamp(min=1)) else 1.;fx_=None
    z=0;SHU=SHUT if not BGW else [];BGS=os.environ.get('BGSEQ');SQ=None
    if R4['ON'] and BGS:
        if not all((R3/BGS/n/f'{i:04d}.npz').exists() for n in('bg','air','emit','z','leaves')):raise FileNotFoundError(f'background frame {i} is not complete in {BGS}')
        if LBCUT is not None and not any(a_<=i<=b_ for a_,b_ in LBCUT):raise SystemExit(f'no leaf order for frame {i}: run leafback_v4.py {BGS}')
    if BGW and BGS and (R3/BGS/'bg'/f'{i:04d}.npz').exists():          # moving plate of the background team, one file a frame: camera blur is inside, no projection, no second shutter
        SQ={n:T(np.nan_to_num(np.load(R3/BGS/n/f'{i:04d}.npz')[k].astype('f4'),posinf=900.)) for n,k in(('bg','rgb'),('air','rgb'),('emit','rgb'),('z','z'))}
        z=SQ['bg'].permute(2,0,1)+SQ['emit'].permute(2,0,1)*float(os.environ.get('EMGS','1.'));BD=float(os.environ.get('BGDOF','1'))
        if BD>0:          # the plate is sharp behind him (its lens blur is on its near leaves only): the same depth bands as on the wide plate
            o=0;tot=0;zq=SQ['z'][None,None]
            for u_,v_,d in((0,7.5,max(3.*BD,4.5)),(7.5,14,6.*BD),(14,24,9.*BD),(24,999,13.*BD)):
                k=gauss(((zq>=u_)&(zq<v_)).float(),max(d/3,.5));o=o+disc(z[None],max(d,1.))*k;tot=tot+k
            z=(o/tot.clamp(min=1e-3))[0]
        airN=SQ['air'].permute(2,0,1)*float(os.environ.get('AIRGS','1.'));air0=airN;lg_=float(os.environ.get('LAMPG','0'));lf_=R3/BGS/'lamp'/f'{i:04d}.npz'
        if lg_>0 and lf_.exists():lm_=T(np.nan_to_num(np.load(lf_)['rgb'].astype('f4'))).permute(2,0,1)*lg_;airN=airN+lm_+gauss(lm_[None],float(os.environ.get('LAMPB','10')))[0]*float(os.environ.get('LAMPBG','.5'))          # the flower lanterns alone, added behind him: the light his amber key comes from
        SQ={'z':SQ['z']};o=tot=zq=k=None
    elif BGW:
        mv_=float(np.abs(HW[min(i+1,359)]@[960,540,1]/(HW[min(i+1,359)]@[960,540,1])[2]-HW[max(i-1,0)]@[960,540,1]/(HW[max(i-1,0)]@[960,540,1])[2])[:2].max())/2;SHN=np.linspace(-.32,.32,int(min(49,max(17,2*int(mv_*.7)+1))));SHW=1-.9*np.abs(SHN)/.32;SHW=SHW/SHW.sum()          # soft-ended shutter: a moving light is a tapered streak, not a bar
        for t_,w_ in zip(SHN,SHW):z=z+TF.grid_sample(ST.float(),wideN(i,t_),mode='bilinear',padding_mode='zeros',align_corners=False)[0]*float(w_)
        airN=z[3:];z=z[:3]
    BD=SHN=SHW=d=lf_=lm_=mv_=tot=zq=None
    for t_ in SHU:                                 # the still plate through the same shutter as the plate camera: the pan smears it like the footage
        u_,v_=wide_t(i,t_);g=torch.stack([(u_+672+.5)/4128*2-1,(v_+108+.5)/1512*2-1],-1)[None];z=z+TF.grid_sample(ST.float(),g,mode='bilinear',padding_mode='zeros',align_corners=False)[0]/len(SHUT)
    SHU=t_=None
    z=z*T([.86,.95,1.])[:,None,None] if not BGW else z
    RY=rays(i);PYA=pyr(pa0[0]);SD=scened(i) if not BGW else None;zc=SD if SD is not None else torch.full_like(xx,8.);global STZ
    if SHON:
        if STZ is None and not BGW and (P3/'still_0180.npz').exists():STZ=T(np.nan_to_num(np.load(P3/'still_0180.npz')['z'].astype('f4'),posinf=900.))[None,None]
        if STZ is not None:
            u_,v_=wide(i);zs=SQ['z'] if SQ is not None else TF.grid_sample(STZ,torch.stack([(u_+672+.5)/4128*2-1,(v_+108+.5)/1512*2-1],-1)[None] if not BGW else wideN(i),mode='bilinear',padding_mode='border',align_corners=False)[0,0]
            put('bg',toeN(z));shs=cast(RY,PYA,zs,Lpos=KEYP,size=KEYS);z=z*(1-.5*shs);LO['sh_still']=shs[None];zc=zs if SD is None else zc
            if os.environ.get('DBGSH'):print('still depth',[round(float(x),2) for x in torch.quantile(zs.flatten()[::200],T([.02,.25,.5,.75,.98]))],'sh max',float(shs.max()))                                             # actor shadow of the amber key on the far forest
    shs=u_=v_=zs=None
    if SPL is not None:put('bg_shadow',toeN(z));put('bg_air',toeN(z+air0))
    air0=None
    if BGW:z=toeN(z+airN);put('bg_lamp',z)                          # his shadow sits under the air, then the plate's own display curve
    airN=None
    NOPL=bool(os.environ.get('NOPL'));NOLIFE=bool(os.environ.get('NOLIFE'));air3_=(lambda z_,n_,i_:z_) if NOLIFE else air3;L2=life2(i) if not NOLIFE and not os.environ.get('OLDLIFE') else None;lo2=lambda z_,n_:z_ if L2.get(n_) is None else over(z_,L2[n_])
    fa,fz,b=npz(P3/f'falls_{i:04d}.npz') if not NOPL else (None,None,None);fz=None
    if fa is not None and fa.shape[-1]>16:
        x0=round(b[0]*W);w=fa.shape[-1];full=torch.zeros(4,H,W,device=dev);w=min(w,W-x0);full[:,:,x0:x0+w]=TF.interpolate(fa[None],size=(H,fa.shape[-1]),mode='bilinear')[0][:,:,:w];full=disc(full[None],6.)[0];z=over(z,full);LO['falls']=full
    fa=full=w=x0=None
    s=torch.zeros_like(xx)[None]
    if not BGW:a=drift(u,v,i,0,.34);s=shafts(u,v,i);z=z*(1-a)+FOGC*2.0*a;z=z+gauss(s[None],4)[0]*T([.008,.040,.070])[:,None,None]     # the new plate brings its own air and shafts
    LO['far']=z.clone()
    ship=disp('Raid/third',i)
    if ship is not None:
        ship=fog(gain(disc(ship[None],4.)[0],(.42,.46,.55)),.42);ship,sg_=shipwin(i,ship);z=over(z,ship);LO['ship']=ship
        if sg_ is not None:z=z+sg_
        put('ship',z,ship[3:])
    sg_=ship=None
    z=air3_(z,'hazeF',i) if L2 is None else lo2(lo2(z,'hazeB'),'hazeF');put('haze_far',z)
    lv,lz,_=npz(P3/f'live_{i:04d}.npz') if not NOPL else (None,None,None)
    if lv is not None:
        lv=gain(lv,(.92,1.,1.));shl=cast(RY,PYA,lz,Lpos=KEYP,size=KEYS)*.5 if SHON else 0
        lv=torch.cat([lv[:3]*(1-.16*gauss(pa0[None],70)[0])*(1-shl),lv[3:]]);z=over(z,lv);LO['live']=lv;zc=torch.where(lv[3]>.5,lz.clamp(max=80.),zc) if SD is None else zc
    lz=shl=None
    a=drift(u,v,i,1,.16)*(.4+.6*sm((v-300)/600.));z=z*(1-a)+FOGC*2.2*a
    ff,zf,_=npz(lifep('flyF',i)) if not NOLIFE and L2 is None else (None,None,None);back=front=None
    if L2 is not None:z=lo2(z,'flyB');put('fly_far',z);z=lo2(z,'seedF');front=L2['flyF']          # particles v2: far butterflies and seeds behind him, the near ones after the actor
    if ff is not None:
        ff=calm(ff)
        zz=fill(zf[None,None].clamp(max=30),((ff[3]>.02)&(zf<100)).float()[None,None])[0,0];k=sm((zz-4.95)/.1)[None];f=.55*sm((zz-6.)/11.)[None];q=torch.cat([ff[:3]*1.0*(1-f),ff[3:]]);back,front=q*k,q*(1-k);z=over(z,back);LO['fly_back'],LO['fly_front']=back,front
    back=ff=zf=zz=None
    z=air3_(air3_(z,'hazeM',i),'dustF',i) if L2 is None else lo2(z,'dustF')
    if L2 is not None:put('seed_far',z);z=lo2(z,'hazeM');put('haze_mid',z)
    lf,lfz,_=npz(P3/f'leaves_{i:04d}.npz') if not NOPL else (None,None,None);NOPL=None
    if lf is not None:
        # leaves just behind him: his body shades them on the side away from the falls and closes the sky around his outline
        sh=gauss(shift(pa0,sd*30,12)[None],16)[0]*.40+gauss(pa0[None],42)[0]*.22
        if SHON:sh=(gauss(pa0[None],42)[0]*.14+(cast(RY,PYA,lfz,Lpos=KEYP,size=KEYS)*.55+cast(RY,PYA,lfz,Ldir=MOOND,size=.1)*.35+cast(RY,PYA,lfz,Ldir=SOFTD,size=.7)*.30)[None]).clamp(0,.85)   # each lamp throws his shape onto the leaves, by their depth
        else:sh=sh*0
        LO['sh_leaf']=sh
        if os.environ.get('DBGSH'):m_=lf[3]>.5;print('leaf depth',[round(float(x),2) for x in torch.quantile(lfz[m_][::50],T([.02,.25,.5,.75,.98]))],'cover',float(m_.float().mean()),'sh max',float(sh.max()),'sh mean on leaves',float(sh[0][m_].mean()))
        la=lf[3:].clamp(min=1e-3);lc=lf[:3]/la;ly=lc.mean(0,keepdim=True)
        lc=lc*LEAFG/(1+LEAFK*ly)*(1-sh).clamp(.25,1);lf=disc(torch.cat([lc*lf[3:],lf[3:]])[None],2.5)[0];z=over(z,lf);LO['leaves']=lf;zc=torch.where(lf[3]>.5,lfz.clamp(max=80.),zc) if SD is None else zc
    la=lc=lfz=ly=pa0=sd=None
    fl,core,smk=muzzle(i);hh,hhz,_=npz(R3/(HEARTS if i<HEARTSW else HEARTS2)/f'T_hearts_{i:04d}.npz');hhz=None;glow=torch.zeros(3,H,W,device=dev)
    if 256<=i<=259:hh=None;fl=fl*0;core=core*0;smk=smk*0          # the wipe: the rifle is not in the picture, so this shot (a heart at the right edge in f258) is left out
    if hh is not None and HV2:glow=(gauss(hh[None,:3],46)[0]+gauss(hh[None,:3],120)[0]*1.3)*HVG;z=z+glow*.045
    elif hh is not None:
        hh=calm(hh)
        if any(0<=i-b<=1 for b in fire) and VIS[i]:
            x,y=XY[i];near=blob(x,y,95.)[None];hh=hh*(1-near*(1-bore(i)[None]))
        ha=hh[3:];hr=(ha-gauss(torch.roll(ha,(4,-6),(1,2))[None],4)[0]).clamp(0,1)*ha;hh=torch.cat([hh[:3]*.86+hr*T([.02,.16,.24])[:,None,None]+FOGC*.9*ha*.10,ha])
        glow=gauss(hh[None,:3],46)[0]+gauss(hh[None,:3],120)[0]*1.3
        if lv is not None:z=z+lv[:3]*glow*7.;z=z+glow*.045                     # leaves behind and the fog around take the pink
    b=ha=hr=lv=None
    axdepth(i);ax,ac,al,tag=axo(i)
    if RLON:
        FL=flick2(i,True)
        def near(px,py,dep,sz,r0=.08):
            """a small lamp at pixel px,py and camera depth dep: inverse-square light on everything behind him, minus the shadow his body throws from it"""
            Pm=CAMO+ray1(RY,px,py)*dep;Pw=CAMO[:,None,None]+RY[0]*zc;r2=((Pw-Pm[:,None,None])**2).sum(0)
            cs_=cast(RY,PYA,zc,Lpos=Pm,size=sz) if SHON else torch.zeros_like(xx);LO['m_f_bg' if sz<.1 else 'm_e_bg']=cs_*sm(r0*r0/(r2+r0*r0)*40);return r0*r0/(r2+r0*r0)*(1-cs_*.9)
        if FL>0:x_,y_=XY[i];z=z*(1+near(x_,y_,ACT_D-.1,.06)[None]*FL*V3(2.4,.45,1.1)*float(os.environ.get('FLK','7')))        # the shot lights the forest for a frame or two; his body leaves a shadow in that light
        zy=(z*LWc).sum(0,keepdim=True);em=z*sm((zy-gauss(zy[None],30.)[0]*1.6-.12)/.25);rg_=ripple(i)
        if ac is not None:rg_=rg_+blob(ac[0],ac[1],420.)*.7*al;z=z*(1+near(ac[0],ac[1],ACT_D-.08,.12,.10)[None]*al*V3(.25,1.6,1.0)*2.5)       # the axolotl's glow on the forest, with his shadow in it                                                                          # glowing plants wake where the axolotl passes
        z=z+em*rg_[None]*.8;LO['react']=em*rg_[None]
    FL=em=rg_=zy=None
    put('light_bg',z)
    if SHON:
        Ak=0
        for zk in (2.45,2.6,2.8,3.1,3.5):Ak=Ak+cast(RY,PYA,zk,Lpos=KEYP,size=KEYS)/5                                                   # b. the air behind him, on the side away from the amber key, loses the light he blocks: a dark column in the haze
        Ak=Ak*sm((zc-2.6)/.5);sb=cast(RY,PYA,zc,Lpos=KEYP,size=KEYS)*sm((zc-ACT_D)/.1);z=z*(1-.8*Ak)*(1-.5*sb if SD is not None else 1);LO['m_b_fog']=Ak;LO['m_b_surface']=sb
    Ak=SD=sb=None
    fg_=fl+core;eg_=float((fg_*LWc).sum());fg_=None;mzl_=0.                 # the muzzle flash as a small pink light on what is beside it (the hand on the grip, the barrel): strongest in the frame of the shot, falling with distance from the muzzle
    mzon_=False
    if eg_>0 and VIS[i] and hh is not None:
        x_,y_=XY[i];d_=((xx-float(x_))**2+(yy-float(y_))**2).sqrt();mzon_=float((hh[3]*(d_<150)).sum())>200       # only while a heart is at the muzzle
        mzl_=V3(1.,.22,.50)*min(1.,eg_/float(os.environ.get('MZ0','300')))*float(os.environ.get('MZK','.5'))*sm((float(os.environ.get('MZR','120'))-d_)/float(os.environ.get('MZR','120')))[None]      # gone 120 px from the muzzle
        if os.environ.get('DBGMZ'):print('muzzle light',i,round(eg_),flush=True)
    eg_=x_=y_=None
    act,head,N,Lm=actor(i,ac,al,z,glow,u,v)
    mzf_=lambda q_:torch.cat([q_[:3]+mzl_*gauss(Lm['gun'].reshape(1,1,H,W),4.)[0]*((q_[:3]*LWc).sum(0,keepdim=True)*float(os.environ.get('MZKM','1.'))+q_[3:]*float(os.environ.get('MZKA','.001'))),q_[3:]])
    act0=act1=act
    if SPL is not None:
        fl_on='flash' in Lm
        if ac is not None:act1=actor(i,None,0.,z,glow,u,v)[0]
        act0=actor(i,None,0.,z,glow,u,v,nof=True)[0] if fl_on else act1
        torch.cuda.empty_cache()
        if mzon_:act1=mzf_(act1)
    fl_on=mzf_=None
    if mzon_:act=torch.cat([act[:3]+mzl_*gauss(Lm['gun'].reshape(1,1,H,W),4.)[0]*((act[:3]*LWc).sum(0,keepdim=True)*float(os.environ.get('MZKM','1.'))+act[3:]*float(os.environ.get('MZKA','.001'))),act[3:]])      # on the metal of the rifle only: not on the jacket, not on the body
    mzon_=None
    if i in BAR_ and not os.environ.get('NOBAR'):act0,act1,act=bar115(i,act0,False),bar115(i,act1,True),bar115(i,act,True)
    pa=act[3:];act2=act1;PAG[:]=[pa]
    for k_ in Lm:
        if (k_.startswith('m_') or k_ in('gun','skin','hair','headm')) and torch.is_tensor(Lm[k_]):LO[k_]=Lm[k_]
    k_=None
    sdn=0
    if SHON and ax is not None:
        # the axolotl stands a hand's width in front of him: it hides the amber key from the skin and cloth to its right, softly
        wc=(1-sm(((Lm['dz']-AXD[i]).abs()-.06)/.4))[None] if i in AXD else (1. if i<205 else .35)                    # contact weight: 1 where the axolotl is on his surface, 0 when it is 45 cm off
        dlt=.055;tt=dlt/max(LAMP['AmberKey']['d'][1],.2);f_=float(FO[i]);dx_=tt*LAMP['AmberKey']['d'][0]*f_/ACT_D;dy_=-tt*LAMP['AmberKey']['d'][2]*f_/ACT_D
        s2=gauss(shift(ax[3:],dx_,dy_)[None],max(6.,.5*KEYS/2.9*tt*f_/ACT_D))[0];act=torch.cat([act[:3]*(1-.75*s2*wc*(.45+.55*Lm['kk'][None])),pa]);LO['sh_axo']=s2*wc;act2=torch.cat([act2[:3]*(1-.75*s2*wc*(.45+.55*Lm['kk'][None])),pa]) if SPL is not None else act2
        cd_=Lm['RY'][1].T@SOFTD;ux,uy=float(cd_[0]),float(-cd_[1]);nn_=max((ux*ux+uy*uy)**.5,1e-3);ux,uy=ux/nn_,uy/nn_;keep=torch.ones_like(pa)
        for dm,wt in((.03,.75),(.07,.6),(.12,.45),(.19,.3),(.28,.18)):
            px=dm*f_/ACT_D;keep=keep*(1-wt*gauss(shift(ax[3:],ux*px,uy*px)[None],max(3.,.33*px))[0].clamp(0,1))
        sdn=(1-keep)*(1-sm(ax[3:]*2.))*wc;LO['sh_axo_dn']=sdn;act=torch.cat([act[:3]*(1-.70*sdn),pa]);act2=torch.cat([act2[:3]*(1-.70*sdn),pa]) if SPL is not None else act2
    cd_=dlt=dm=dx_=dy_=keep=nn_=s2=tt=ux=uy=wt=None
    An=0
    if SHON:
        for zk in (1.15,1.5,1.8,2.05,2.22):An=An+cast(RY,PYA,zk,Ldir=MOOND,size=.1)/5                                                  # his shadow hanging in the lit air in front of him (moon from behind)
    zk=None
    if ax is not None:axr=axfin(i,ax) if i in AXFINF else (torch.cat([ax[:3]*T([.50,.62,.76])[:,None,None],ax[3:]]) if os.environ.get('AXRAW') else relight_axo(ax,z,u,v));LO['axolotl']=axr   # AXRAW: a clay preview layer has no self glow, only the night ambient
    else:axr=None
    axa_=None if axr is None else (sm((ax[3:]-.55)/.35) if i in AXFINF else axr[3:]);ax=None      # finished axolotl: its halo is blended as its makers saw it (display blend ~ alpha^2.2 in linear), and only the body casts the contact shade
    shd_,spl_=axaux(i) if (axr is not None and i in AXFINF and not os.environ.get('NOAUX')) else (None,None)     # the owner's shadow (multiply) and body-light spill (add) on actor, gun and rope
    # light of the forest wraps the edge a little; contact shade under the axolotl
    if axr is not None and 138<=i<260 and not os.environ.get('NOSH') and shd_ is None:
        wc=(1-sm(((Lm['dz']-AXD[i]).abs()-.06)/.4))[None] if i in AXD else (1. if i<205 else .35);sh=gauss(torch.roll(axa_,(12,8),(1,2))[None],13)[0];sh2=gauss(torch.roll(axa_,(5,3),(1,2))[None],4.)[0]
        act2=torch.cat([act2[:3]*(1-.45*sh*wc)*(1-.5*sh2*wc),pa]) if SPL is not None else act2;act=torch.cat([act[:3]*(1-.45*sh*wc)*(1-.5*sh2*wc),pa]);LO['m_e_contact']=(sh2*wc*pa)[0];z=z*(1-.22*gauss(shift(axa_,16,6)[None],18.)[0])                       # tight contact line + soft body shade on him, and its dark column in the lit air behind
    sh=sh2=wc=None
    if ac is not None and i not in AXFINF:z=z+gauss((axr[:3]*sm(axa_*2))[None],70)[0]*.13*T([.4,1.,.8])[:,None,None]
    cb=disp('CableLock/rgba',i)
    if cb is not None and not os.environ.get('CGROPE'):
        pc_=plate(i)[1];yp_=(pc_*LWc).sum(0,keepdim=True);rbp_=(pc_[0:1]-pc_[2:3])/(pc_[0:1]+pc_[2:3]+1e-5);mr_=sm(gauss(TF.max_pool2d(cb[3:][None],13,1,6),2.)[0]*2.)*gauss((sm((yp_-.07)/.06)*sm((.62-rbp_)/.15))[None],1.)[0].clamp(0,1);mr_=torch.maximum(mr_,sm(gauss(TF.max_pool2d(cb[3:][None],3,1,1),1.6)[0]*2.2));mr_=GV.rope_mask(i,mr_,pa) if GV else mr_;ya_=(act[:3]*LWc).sum(0,keepdim=True);act=torch.cat([act[:3]*(1-mr_)+ya_*V3(.50,.62,.70)*float(os.environ.get('ROPEG','.33'))*mr_,pa]);LO['m_rope_plate']=mr_[0];rg_l=lambda q_,m_:torch.cat([q_[:3]*(1-m_)+(q_[:3]*LWc).sum(0,keepdim=True)*V3(.50,.62,.70)*float(os.environ.get('ROPEG','.33'))*m_,q_[3:]])
        if SPL is not None:act0=rg_l(act0,mr_);act1=rg_l(act1,mr_);act2=rg_l(act2,mr_)
        if ac is not None and i in AXFINF and R4['ON']:
            rl_=1+mr_*V3(.30,1.,.70)*point(N*0+T([0,0,1.])[:,None,None],ac[0],ac[1],70.,ac[2]*.8+40)[None]*R4['RPL'];act=torch.cat([act[:3]*rl_,act[3:]])
            rl_=None
        LO['m_rope_plate']=mr_[0]      # real rope, real edges and hand contact
        cb=cb*(1-(gauss(pa[None],7.)[0]*1.6).clamp(0,1))
    mr_=pc_=rbp_=rg_l=rl_=ya_=yp_=None
    if shd_ is not None and R4['ON']:f_=float(os.environ.get('SHFL','.42'));shd_=(shd_**2.2*(1-f_)+f_)**(1/2.2)
    f_=None
    if shd_ is not None:act=torch.cat([act[:3]*shd_**2.2,pa]);LO['m_e_contact']=((1-shd_.mean(0))*pa[0]);act2=torch.cat([act2[:3]*shd_**2.2,pa]) if SPL is not None else act2
    shd_=None
    if spl_ is not None:act=torch.cat([act[:3]+gI(spl_)/EXPO*float(os.environ.get('SPILL','.8'))*pa,pa])
    spl_=None
    if i<27 and not os.environ.get('NOSF'):act0,act1,act2,act=softface(i,[act0,act1,act2,act],pa)
    put('shadow_bg',z)
    if SQ is not None and not os.environ.get('NOSQL') and i in LEAFBACK:          # a leaf that would lie across his head or face goes behind him, for the whole time it touches his outline (table sq_leafback.json)
        lq_=T(np.nan_to_num(np.load(R3/BGS/'leaves'/f'{i:04d}.npz')['rgba'].astype('f4'))).permute(2,0,1);la_=lq_[3:].clamp(0,1)
        if float(la_.max())>0:lq_=torch.cat([toeN(lq_[:3]/la_.clamp(min=1e-4))*la_,la_]);lq_=torch.cat([lq_[:3]*(1-(cast(RY,PYA,1.9,Ldir=MOOND,size=.1)*.45+cast(RY,PYA,1.9,Ldir=SOFTD,size=.7)*.35)[None]),lq_[3:]]) if SHON and R4['ON'] else lq_;z=over(z,lq_);LO['sq_leaves']=lq_;put('leaves_back',z,la_)
    edg_=(lambda q_:GV.edge(i,q_,z)) if GV else (lambda q_:q_);act=edg_(act)
    if SPL is not None:put('actor',over(z,edg_(act0)),pa);put('actor_muzzle',over(z,edg_(act1)));put('actor_shadow',over(z,edg_(act2)));put('actor_bounce',over(z,act))
    act0=act1=act2=edg_=None
    z=over(z,act);LO['actor']=act;act=None;z=z+gauss(s[None],6)[0]*V3(.008,.040,.070)*NEARBEAM*(1-.5*head[None])*(1-.9*An);s=None          # the same shafts hang in the air in front of him
    put('beam_near',z)
    if cb is not None:
        ca=cb[3:];c=cb[:3]*T([.95,1.05,1.1])[:,None,None]
        yr_=(c*LWc).sum(0,keepdim=True)+1e-6;yl_=gauss(yr_[None],5.)[0]/gauss(ca[None],5.)[0].clamp(min=.05)*ca;c=c*((yl_/yr_).clamp(max=1.)**.8);yr_=(c*LWc).sum(0,keepdim=True);c=yr_+(c-yr_)*.55      # the braid's teal glints read as a dotted line on black: pressed to the rope's own level, less colour
        y=c.mean(0,keepdim=True)+.004*ca
        if ac is not None:c=c+y*T([.10,1.,.6])[:,None,None]*point(N*0+T([0,0,1.])[:,None,None],ac[0],ac[1],80.,ac[2]+40)[None]*al*1.4
        c=c+y*glow*1.4
        if ac is not None and i in AXFINF and R4['ON']:c=c+(y+.02*ca)*V3(.30,1.,.70)*point(N*0+T([0,0,1.])[:,None,None],ac[0],ac[1],70.,ac[2]*.8+40)[None]*R4['ROPE']
        lf=gauss((ca-torch.roll(ca,9,2)).clamp(min=0)[None],3.)[0]*ca;c=c+(y+.012*ca)*V3(1.8,1.,.68)*lf*float(os.environ.get('ROPEK','0'))          # the warm key of the plate also lies on the left flank of the rope
        if axr is not None and SHON and (i<205 or i in AXD):kr_=1. if i not in AXD else float(1-sm(T(abs(AXD[i]-ACT_D)-.1)/.4));c=c*(1-.65*sdn*kr_)*(1-.45*kr_*gauss(torch.roll(axa_,(9,6),(1,2))[None],8)[0])
        cb=torch.cat([c,ca]);rs_=gauss(shift(ca,9,3)[None],3.5)[0]*pa*(1-ca) if SHON else 0*ca;LO['m_d_rope']=rs_;z=z*(1-.42*rs_);z=over(z,cb);LO['rope']=cb;put('rope',z,ca)
    N=ac=al=c=ca=cb=kr_=lf=rs_=sdn=y=yl_=yr_=None
    ride=disp('Ride/rgba',i) if 288<=i<=324 else None
    if ride is not None:
        ride=gain(ride,(.75,.8,.9))
        if axr is not None and SHON:cs_=gauss(shift(axa_,3,9)[None],5.)[0];ride=torch.cat([ride[:3]*(1-.55*cs_),ride[3:]]);LO['m_e_ride']=(cs_*ride[3:])[0]      # the axolotl's contact shadow on the back of the butterfly it rides
        z=over(z,ride);LO['ride']=ride;put('ride',z,ride[3:])
    ride=None
    lens=249<=i<=259                               # the wipe: the axolotl covers the lens, above every near leaf, butterfly and dust
    if axr is not None and not lens:z=axover(z,i,axr);SPM[0]=axr[3:] if i in AXFINF else 0.;put('axolotl',z,axr[3:])
    for d_,a_,b_ in (('AE/wish_ret',288,340),('AE/wish',190,209)):          # return hearts (new layer) and the crown sparkle, Normal, above the axolotl
        if a_<=i<=b_ and not os.environ.get('NOWISH'):
            if d_=='AE/wish_ret':
                hg_,lg_=wishglass(i) if not os.environ.get('OLDWISH') else (None,None)
                if hg_ is not None or lg_ is not None:
                    if lg_ is not None:z=dadd(z,lg_)
                    if hg_ is not None:z=dover(z,*hg_)
                    continue
                w_=wishret(i)
                if w_ is not None:z=dover(z,*w_)
                continue
            zc_=crown(i,z,pa) if not os.environ.get('OLDCROWN') else None
            if zc_ is not None:z=zc_;continue
            w_=disp(d_,i)
            if w_ is not None:w_=torch.cat([w_[:3]/EXPO,w_[3:]]);z=over(z,w_);LO['hearts']=w_
    b_=d_=hg_=lg_=w_=None
    if i>=288:put('wish',z)
    elif 190<=i<=209:put('crown',z)
    z=z*(1-smk)+smk*(T([.05,.075,.10])[:,None,None]+gauss((fl+core)[None],30)[0]*.6);smk=None
    if HV2:fl=fl*0;core=core*0
    f=(fl+core)*((1-axa_) if (axa_ is not None and not lens) else 1.);core=fl=None;LO['flash']=f;z=z+f+gauss(f[None],26)[0]*.05;f=None;put('muzzle',z)         # where the axolotl hangs in front of the muzzle (f226, f232, f235) the flash and its sparks start behind it      # v3c: before the hearts, so the spark streaks lie under the heart and do not cross it out
    if hh is not None and axa_ is not None and not lens and 222<=i<=248 and not os.environ.get('NOOCC'):
        x_,y_=[int(round(float(t))) for t in XY[i]];oc_=axa_.reshape(H,W)[max(0,y_-30):max(1,y_+31),max(0,x_-30):max(1,x_+31)];oc_=float(oc_.mean()) if oc_.numel() else 0.;oc_=min(1.,max(0.,(oc_-.2)/.6));oc_=oc_*oc_*(3-2*oc_);hh=hh*(1-float(os.environ.get('OCK','.65'))*oc_*sm((150-((xx-x_)**2+(yy-y_)**2).sqrt())/110.)[None]);glow=glow*(1-.6*oc_)
    if hh is not None:
        if axa_ is not None and not lens and not (HV2 and 224<=i<=248 and not os.environ.get('HVMASK')):hh=hh*(1-axa_)               # the axolotl sits between the lens and the muzzle (1.6-1.9 m, the gun is behind it): a heart is never drawn over its body
        gl=gauss(hh[None,:3],9)[0]*(.08 if HV2 else .15)+glow*.13;z=over(z,hh)+gl;LO['hearts']=hh;LO['heartglow']=gl;put('hearts',z,hh[3:])
    axa_=gl=hh=None
    if front is not None and L2 is None:z=over(z,front*(1-.9*head[None])*(1-sm(gauss(Lm['gun'][None,None],26.)[0]*5.)))                 # near butterflies are not tracked to the gun: none in front of it (they read as stickers)
    a=drift(u*1.35,v,i,2,.10)*sm((yy-620)/420.)*(1-.75*pa)*(1-.6*An);An=u=None;z=z*(1-a)+FOGC*2.4*a
    if L2 is None:z=air3_(z,'hazeN',i);z=air3_(z,'dustN',i);seeds=disp('AE/stable/air',i)
    else:
        z=lo2(z,'hazeN');seeds=None;put('haze_near',z)
        if L2['seedN'] is not None:z=over(z,L2['seedN']*(1-.95*gauss(head[None,None],30)[0]))
        put('seed_near',z)
        if front is not None:z=over(z,front*(1-.9*head[None])*(1-sm(gauss(Lm['gun'][None,None],26.)[0]*5.)))
        put('fly_near',z);z=lo2(z,'dustN');put('dust_near',z)
    air3_=front=lo2=None
    if seeds is not None:seeds=seeds*(1-sm(gauss(pa[None],9)[0]*2.5))*(1-.95*gauss(head[None,None],30)[0]);z=over(z,seeds);LO['air']=seeds
    seeds=None
    if SQ is not None and not os.environ.get('NOSQL') and i not in LEAFBACK:          # near leaves of the moving plate (about 1.9 m, in front of him), their lens blur is inside
        lq_=T(np.nan_to_num(np.load(R3/BGS/'leaves'/f'{i:04d}.npz')['rgba'].astype('f4'))).permute(2,0,1);la_=lq_[3:].clamp(0,1)
        if float(la_.max())>0:
            lq_=torch.cat([toeN(lq_[:3]/la_.clamp(min=1e-4))*la_,la_])
            if SHON:lq_=torch.cat([lq_[:3]*(1-(cast(RY,PYA,1.9,Ldir=MOOND,size=.1)*.45+cast(RY,PYA,1.9,Ldir=SOFTD,size=.7)*.35)[None]),lq_[3:]])
            z=over(z,lq_);LO['sq_leaves']=lq_;put('leaves_near',z,la_)
    BGS=la_=lq_=None
    for n,gn in(('LeftHero/rgba',float(os.environ.get('LHG','.43'))),('RightHero/rgba',.55)):
        if SQ is not None and n in os.environ.get('SQOFF','').split(','):continue
        q=disp(n,i)
        if q is not None:
            big=sm((gauss(q[None,3:],22)[0]-.22)/.2)
            if n[0]=='R':                              # the vine layer has a pink rim of the shot baked in (f100-118, f250-257): on the lens side of a vine that hides the muzzle it reads as a neon band. Its colour is replaced by the vine's own colour beside it; the layer file is not touched
                a_=q[3:].clamp(min=1e-4);s_=q[:3]/a_;rd_=sm(((s_[0:1]-torch.maximum(s_[1:2],s_[2:3]))/(s_.sum(0,keepdim=True)+1e-4)-.05)/.12);rd_=(gauss(TF.max_pool2d(rd_[None],7,1,3),1.5)[0]*big).clamp(0,1);ok_=(1-rd_)*q[3:];fl_=gauss((s_*ok_)[None],10.)[0]/gauss(ok_[None],10.)[0].clamp(min=1e-3);q=torch.cat([(s_*(1-rd_)+fl_*rd_)*q[3:],q[3:]])
            q=q*(1-sm(gauss(pa[None],14)[0]*4.)*(1-big))*(1-.95*head[None]*(1-big))      # loose spores of these passes never sit on or touch the actor, the big leaves stay
            if n[0]=='L':low=sm((yy-560)/260.)[None];q=disc(q[None],float(os.environ.get('LHB','30')))[0]*(1-low)+disc(q[None],float(os.environ.get('LHB','30'))+4)[0]*low
            else:q=disc(q[None],18.)[0]
            if SHON:q=torch.cat([q[:3]*(1-(cast(RY,PYA,1.55,Ldir=MOOND,size=.1)*.45+cast(RY,PYA,1.55,Ldir=SOFTD,size=.7)*.35)[None]),q[3:]])   # his shadow from the moon on the plants in front of him
            q=torch.cat([q[:3]*gn+q[:3]*glow*6,q[3:]]);z=over(z,q);LO[n[:4]]=q;put('canopy_'+n[0],z,q[3:])
    SQ=a_=big=fl_=glow=gn=low=ok_=rd_=s_=None
    na,_,_=npz(lifep('flyN',i)) if not NOLIFE and L2 is None else (None,None,None);NOLIFE=_=None
    if L2 is not None:na=L2['flyL']
    if na is not None:q=torch.cat([na[:3]*(.7 if L2 is None else 1.),na[3:]])*(1-.95*gauss(head[None,None],40)[0]);z=over(z,q);LO['fly_lens']=q;put('fly_lens',z,q[3:])
    head=na=None
    if axr is not None and lens:z=axover(z,i,axr);SPM[0]=axr[3:] if i in AXFINF else 0.;put('axolotl_lens',z,axr[3:])
    axr=lens=None
    o=(look(z,SPM[0])*255).permute(1,2,0).cpu().numpy()[:,:,::-1];g=np.random.default_rng(7000+i).normal(0,1,(H,W,1)).astype('f4');g=cv.GaussianBlur(g,(0,0),.75)[...,None]*1.9;o=np.clip(o+DI+g*GRAIN*(1-float(os.environ.get('AGR','.8'))*pa[0].clamp(0,1).cpu().numpy()[...,None])*(.45+.55*np.clip(o.mean(2,keepdims=True)/70,0,1)),0,255).astype('u1');g=pa=None;out.mkdir(parents=True,exist_ok=True);t=out/f'part_{i:04d}.png';cv.imwrite(str(t),o,[cv.IMWRITE_PNG_COMPRESSION,2]);o=None;t.replace(out/f'{i:04d}.png');t=None
    if SPL is not None:m_=SPL.finish(out/f'{i:04d}.png');print('SPLIT',i,'layers',len(m_['layers']),'worst',round(max(v[0] for v in m_['layers'].values()),4),flush=True)
    v=None
    if save:q=TH/'layers';q.mkdir(exist_ok=True);np.savez(q/f'{i:04d}.npz',**{k:x.half().cpu().numpy() for k,x in LO.items()})
    k=q=x=None
    return tag

GRAIN=float(os.environ.get('GRAIN','.75'));EXPO=float(os.environ.get('EXPO','1.25'));DI=np.random.default_rng(614).uniform(0,1,(H,W,1)).astype('f4')
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(min(1.,float(os.environ.get('VCAP','3.0'))*2**30/torch.cuda.get_device_properties(0).total_memory))
    if WV:WV.bind(globals());WVB.bind(globals())
    ids=range(*map(int,A[0].split(':'))) if ':' in A[0] else [int(x) for x in A[0].split(',')];out=TH/(A[1] if len(A)>1 else 'out');ST=load_still()
    for i in ids:
        t=time.time();_CUR[0]=i;
        try:tag=frame(i,ST,out,os.environ.get('SAVE')=='1')
        except torch.OutOfMemoryError as e_:
            tb=e_.__traceback__;R_=[];sn=set()
            def add_(w,n,v):
                if torch.is_tensor(v) and v.is_cuda and v.untyped_storage().data_ptr() not in sn:sn.add(v.untyped_storage().data_ptr());R_.append((v.untyped_storage().nbytes()>>20,w,n))
                elif isinstance(v,dict):[add_(w,f'{n}.{k}',x) for k,x in list(v.items())]
                elif isinstance(v,(list,tuple)):[add_(w,f'{n}[]',x) for x in v]
            for n,v in list(globals().items()):add_('GLOBAL',n,v)
            while tb:
                for n,v in list(tb.tb_frame.f_locals.items()):add_(tb.tb_frame.f_code.co_name,n,v)
                tb=tb.tb_next
            R_.sort(reverse=True);T_={}
            for m,w,n in R_:T_[w]=T_.get(w,0)+m
            print('OOM held MB by function',T_,'allocated',torch.cuda.memory_allocated()>>20,'reserved',torch.cuda.memory_reserved()>>20,flush=True);print('OOM list',R_[:70],flush=True);raise
        torch.cuda.empty_cache();print('THIRDCOMP',i,tag,'peakGB',round(torch.cuda.max_memory_allocated()/2**30,2),round(time.time()-t,1),flush=True);_m=_miss(i);_m and print('  MISSING',i,_m,flush=True)
    _lyr_report(out,ids)
