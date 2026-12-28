"""mask_raw -> mask.  SAM looks at one frame at a time: now and then it calls the whole arm skin, loses the hand, or forgets the hole of the sleeve. Every frame is voted on by itself and the 3 frames either side, each carried over
with optical flow of the plate (CPU, DIS); frames whose areas jump out of their neighbourhood have no vote. The hole is voted on only by frames that saw it. Shoulder on the far side of the rope is dropped.   python fix_mask.py [a:b]"""
import cv2,numpy as np,os,glob,sys
cv2.setNumThreads(2);D=os.path.dirname(os.path.abspath(__file__));os.makedirs(D+'/mask',exist_ok=True);ids=sorted(int(os.path.basename(p)[:4]) for p in glob.glob(D+'/mask_raw/*.png'))
HO=sys.argv[1:]==['holes'];rg=tuple(map(int,sys.argv[1].split(':'))) if len(sys.argv)>1 and not HO else (0,999);ids=[i for i in ids if rg[0]-8<=i<rg[1]+8 and not HO];          # `holes` alone: only the last pass, run it once after all ranges are written
P={};N=3;H=640
def rope(r):
    ry=np.where(r.any(1))[0];return np.polyfit(ry,[np.where(r[y])[0].mean() for y in ry],1) if len(ry)>60 and ry.max()>420 else None          # the short piece above the fist says nothing about the side of the elbow
def comp(m):return cv2.connectedComponentsWithStats(m.astype('u1'))
def right(m,q):
    if q is None:return m
    yy,xx=np.mgrid[0:m.shape[0],0:m.shape[1]];return m&(xx<q[0]*yy+q[1]+20)
def gun(i):
    p=f'{D}/../weapon_v4/mask/{i:04d}.png';v=cv2.imread(p) if os.path.exists(p) else None          # the rifle in front of the arm (mask of the rifle module, read only)
    return None if v is None else cv2.dilate((v[:H].max(2)>127).astype('u1'),np.ones((3,3),'u1'))>0
OCC=range(116,140)          # the rifle swings through the arm: neighbours show other parts of it, so these frames speak for themselves
def load(i):
    v=cv2.imread(f'{D}/mask_raw/{i:04d}.png')[:H]>127;s,g,r=v[...,2],v[...,1],v[...,0]
    if (s&g).sum()>.5*max(3000,g.sum()):s=s&~(cv2.dilate(g.astype('u1'),np.ones((5,5),'u1'))>0)          # the whole sleeve called skin (f246-259: no bare arm in the picture)
    q=rope(r);hand=np.zeros_like(s);hole=np.zeros_like(s);n,lb,st,_=comp(s);ks=[k for k in range(1,n) if st[k,4]>=40]
    for k in ks:(hand if st[k,1]<=40 else hole)[lb==k]=1
    g=right(g&~hand,q);n,lb,st,_=comp(cv2.morphologyEx(g.astype('u1'),cv2.MORPH_OPEN,np.ones((3,3),'u1')));G=np.zeros_like(g)
    if n>1:
        for k in range(1,n):
            if st[k,4]>=.06*st[1:,4].max():G|=lb==k
    cn,_=cv2.findContours(G.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);F=np.zeros(G.shape,'u1');cv2.drawContours(F,cn,-1,1,-1);F=(F>0)&~hand&~r;hole=hole if i in OCC else hole&(cv2.dilate(F.astype('u1'),np.ones((9,9),'u1'))>0)
    gap=cv2.morphologyEx((F&~G).astype('u1'),cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    if hole.sum()<60 and gap.sum()>=150:n,lb,st,_=comp(gap);hole=lb==1+int(np.argmax(st[1:,4]))                                                       # SAM left the hole out of the sleeve but did not name it
    if hole.sum()>(2500 if i in OCC else .12*max(1,F.sum())):hole[:]=0                                                                                                      # not a hole
    gn=gun(i)
    if gn is not None:hand,F,r,hole=hand&~gn,F&~gn,r&~gn,hole          # the hole stays: the rifle mask takes its dark skin for metal
    return dict(hand=hand,F=F,r=r,hole=hole,ok=True,a=(int(hand.sum()),int((F|hole).sum())))
for i in ids:P[i]=load(i)
for i in ids:
    W=[P[j]['a'] for j in range(i-5,i+6) if j in P];m=np.median(W,0);a=P[i]['a'];P[i]['ok']=all(abs(a[k]-m[k])<=max(.17*m[k],900) for k in(0,1))
print('no vote:',[i for i in ids if not P[i]['ok']]);print('did not see the hole:',[i for i in ids if P[i]['hole'].sum()<60])
_g={}
def shift(i,j):
    a,b=plate(i),plate(j);m=(P[i]['hand']&P[j]['hand'])|(P[i]['r']&P[j]['r']);f=dis.calc(a.copy(),b.copy(),None);return np.median(f[m],0) if m.sum()>200 else np.zeros(2)
def plate(k):
    if k not in _g:_g[k]=cv2.cvtColor(cv2.imread(f'{D}/../platef/{k:04d}.png')[:H],cv2.COLOR_BGR2GRAY)
    for z in [z for z in _g if abs(z-k)>8]:del _g[z]
    return _g[k]
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
for i in ids:
    if not rg[0]<=i<rg[1]:continue
    xs=np.where((P[i]['r']|P[i]['F']|P[i]['hand']).any(0))[0];x0,x1=max(0,xs.min()-90),min(1920,xs.max()+90);sl=(slice(0,H),slice(x0,x1));gy,gx=np.mgrid[0:H,0:x1-x0].astype('f4');S={k:0 for k in('hand','F','r','hole')};w=0;wh=0
    for j in range(i-N,i+N+1) if i not in OCC else [i]:
        if j not in P or not(P[j]['ok'] or i in OCC):continue
        k=[1.6,1.,.7,.45][abs(i-j)];M=[P[j][n][sl].astype('f4') for n in('hand','F','r','hole')]
        if j!=i:f=dis.calc(plate(i)[sl].copy(),plate(j)[sl].copy(),None);M=[cv2.remap(m,gx+f[...,0],np.clip(gy+f[...,1],0,H-1),cv2.INTER_LINEAR) for m in M]
        w+=k;S['hand']+=M[0]*k;S['F']+=M[1]*k;S['r']+=M[2]*k
        if P[j]['hole'].sum()>=60 or i in OCC:S['hole']+=M[3]*k;wh+=k
    if w==0:print('no neighbour',i);continue
    if i in OCC and P[i]['F'].sum()<3000:          # SAM lost the sleeve here: the nearest frames on both sides that have it, moved with hand and rope, minus the rifle of this frame
        for sd in(range(i-1,i-7,-1),range(i+1,i+7)):
            j=next((j for j in sd if j in P and P[j]['F'].sum()>=3000),None)
            if j is None:continue
            d=shift(i,j);S['F']=np.maximum(S['F'],cv2.warpAffine(P[j]['F'].astype('f4'),np.float32([[1,0,-d[0]],[0,1,-d[1]]]),(1920,H))[sl]*w)
        gn=gun(i)[sl];pl=cv2.imread(f'{D}/../platef/{i:04d}.png')[:H][sl].astype('f4');S['F']=S['F']*(~gn)*((pl[...,1]-np.maximum(pl[...,0],pl[...,2]))<25)
    h,F,r=[cv2.GaussianBlur(S[n]/w,(0,0),.8)>.5 for n in('hand','F','r')];o=(cv2.GaussianBlur(S['hole']/wh,(0,0),1.)>.5)&~h&~r if wh>1.5 or i in OCC else np.zeros_like(h);r&=~h;F&=~h&~r
    u=np.zeros((1080,1920,3),'u1');u[:H,x0:x1,2]=(h|o)*255;u[:H,x0:x1,1]=(F&~o)*255;u[:H,x0:x1,0]=r*255;cv2.imwrite(f'{D}/mask/{i:04d}.png',u)

# the hole of the sleeve is in sight the whole time in these runs, SAM names it now and then: one good frame of it is carried through the run with the flow of the plate
for a,b,k0 in((236,246,236),(333,360,346)):
    if not HO:continue
    v0=cv2.imread(f'{D}/mask/{k0:04d}.png')
    for st in(1,-1):
        ho=v0[:H].copy();n,lb,q,_=comp((ho[...,2]>127));ho=np.isin(lb,[k for k in range(1,n) if q[k,1]>60 and q[k,4]>=40]).astype('f4');k=k0+st
        while a<=k<b:
            f=dis.calc(plate(k).copy(),plate(k-st).copy(),None);f=cv2.GaussianBlur(f,(0,0),4.);yy,xx=np.mgrid[0:H,0:1920].astype('f4');ho=cv2.remap(ho,xx+f[...,0],yy+f[...,1],cv2.INTER_LINEAR);ho=np.clip((cv2.GaussianBlur(ho,(0,0),1.)-.5)*3+.5,0,1)
            v=cv2.imread(f'{D}/mask/{k:04d}.png');w=v[:H];n,lb,q,_=comp((w[...,2]>127));old=np.isin(lb,[z for z in range(1,n) if q[z,1]>60]);h=(ho>.5)&~(w[...,0]>127)
            pl=cv2.imread(f'{D}/../platef/{k:04d}.png')[:H].astype('f4');h&=(pl[...,1]-np.maximum(pl[...,0],pl[...,2]))<25;w[old,2]=0;w[old,1]=255;cl=cv2.morphologyEx(((w[...,1]>127)|h).astype('u1'),cv2.MORPH_CLOSE,np.ones((15,15),'u1'))>0
            fill=cl&~(w[...,1]>127)&~h&(w[...,0]<128)&(w[...,2]<128)&(((pl[...,1]-np.maximum(pl[...,0],pl[...,2]))<25));w[fill,1]=255;w[h]=(0,0,255);cv2.imwrite(f'{D}/mask/{k:04d}.png',v);k+=st
# f340-359: the arm swings fast, its lit left flank is a wide blur that SAM leaves out; whatever of the actor lies up to 60 px left of the sleeve in the same row is sleeve
if HO:
    for k in range(340,360):
        v=cv2.imread(f'{D}/mask/{k:04d}.png');al=cv2.imread(f'{D}/../ck/{k:04d}.png',-1)[:H,:,3].astype('f4')/65535>.04;m=(v[:H,:,1]>127)|(v[:H,:,2]>127);bt=np.where((v[:H,:,1]>127).any(1))[0].max();n=0
        for y in range(0,bt-40):
            z=np.where(m[y])[0]
            if len(z)==0:continue
            x=z[0];a_=max(0,x-60);t=al[y,a_:x];c=np.where(~t)[0];s0=a_+(c[-1]+1 if len(c) else 0)
            if s0<x:v[y,s0:x]=(0,255,0);n+=x-s0
        cv2.imwrite(f'{D}/mask/{k:04d}.png',v)
