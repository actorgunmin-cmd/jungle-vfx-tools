"""final_contact.py layers|look first last [outdir]
contact     (under axolotl)  tight shade of hands and feet on rope, cloth, head, scope, barrel
contact_toe (over axolotl)   underside of the toes
both: black, 16-bit premultiplied RGBA, Normal. Shape is made from the axolotl's own alpha round the touching limb, so no old foot place can leave a shade.
f99-142 use only Leap/v4c/contacts.csv; the old b table is not read there"""
import sys,csv,os,cv2,numpy as np
from pathlib import Path as P
os.chdir('E:/GreenScreen_3D/AE/third');sys.path[:0]=['ropefix'];cv2.setNumThreads(2);H,W=1080,1920
G=lambda a,s:cv2.GaussianBlur(a.astype('f4'),(0,0),s)
sm=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
cut=lambda i:0 if i<72 else 100 if i<260 else 288
AXC=os.environ.get('AXC','../../Leap/v4c/contacts.csv')
def table():
    T={};use=lambda f,i:(f=='a' and i<=73) or (f=='b' and 143<=i<=173) or (f=='c' and (174<=i<=176 or i>=214))
    for f in 'abc':
        for q in csv.DictReader(open(f'../../Leap/v4/play/{f}_contacts.csv')):
            i=int(q['i'])
            if use(f,i):T.setdefault(q['limb'],{})[i]=(float(q['x']),float(q['y']),q['surface'])
    if os.path.exists(AXC):
        for q in csv.DictReader(open(AXC)):
            i=int(q['i'])
            if 99<=i<=142 and str(q.get('touch','1')).strip().lower() in('1','1.0','true','yes'):T.setdefault(q['limb'],{})[i]=(float(q['x']),float(q['y']),q.get('surface','seat'))
    for q in csv.DictReader(open('../../Leap/v4_scopefix/contacts_fix_177_213.csv')):          # new landing on the scope: only this table for f177-213
        i=int(q['i'])
        if 177<=i<=213 and str(q.get('touch','1')).strip().lower() in('1','1.0','true','yes'):T.setdefault(q['limb'],{})[i]=(float(q['x']),float(q['y']),q['surface'])
    return T
TB=table()
def pts(i):
    """touching limbs and how much: 1 of 3 frames after landing or before leaving is weaker, so nothing pops"""
    r={}
    for l,d in TB.items():
        if i in d:
            k=1
            while k<4 and (i-k in d or i-k<0 or (100<=i<=102 and i-k<100)) and (i+k in d or (i<72 and i+k>71)):k+=1
            r[l]=(*d[i],min(1.,k/3.))
    return r
def shades(i,a,B):
    p=pts(i)
    if not p:return None
    x=[q[0] for q in p.values()];y=[q[1] for q in p.values()];x0=int(max(0,min(x)-90));x1=int(min(W,max(x)+90));y0=int(max(0,min(y)-90));y1=int(min(H,max(y)+90))
    if x1-x0<8 or y1-y0<8:return None
    X0,X1,Y0,Y1=max(0,x0-30),min(W,x1+30),max(0,y0-30),min(H,y1+30);c=a[Y0:Y1,X0:X1];b=B[Y0:Y1,X0:X1];yy,xx=np.mgrid[Y0:Y1,X0:X1].astype('f4');n=np.zeros(c.shape,'f4');nt=n.copy()
    for l,(px,py,s,w) in p.items():
        q=sm(1.7-np.hypot(xx-px,yy-py)/36.)*w;n=np.maximum(n,q);nt=np.maximum(nt,q*(.82 if s in('scope','barrel') else 1.))
    s=lambda dx,dy:cv2.warpAffine(c,np.float32([[1,0,dx],[0,1,dy]]),(c.shape[1],c.shape[0]),borderMode=cv2.BORDER_REPLICATE)
    k=1-(1-.55*sm(G(c,1.6)*1.7))*(1-.72*sm(G(s(2,4),2.6)*1.5))*(1-.60*G(s(4,9),9.)*1.2);A=np.clip(k*n,0,.9)*b*.77
    sup=sm((G(b,3.)-.35)/.5);e=1-sm((G(c,2.6)-.52)/.42);low=np.clip((G(c,3.)-G(s(-2,-4),3.))*3,0,1);t=np.clip(.45*nt*b*sup*(.45*e+.9*low),0,.6)*sm(c)          # toes past the edge of what they hold stay bright
    return (X0,Y0,X1,Y1),A,t
def rd16(p):v=cv2.imread(p,-1);return v[...,3].astype('f4')/65535
def make(i,act='v4r_layers',axo='v4_layers'):
    r=shades(i,rd16(f'{axo}/axolotl/{cut(i)}/{i:04d}.png'),rd16(f'{act}/actor/{cut(i)}/{i:04d}.png')) if pts(i) else None;o=[]
    for k in(1,2):
        z=np.zeros((H,W,4),'u2')
        if r:x0,y0,x1,y1=r[0];z[y0:y1,x0:x1,3]=np.rint(np.clip(r[k],0,1)*65535)
        o.append(z)
    return o
if __name__=='__main__':
    out=sys.argv[4] if len(sys.argv)>4 else 'v4r_layers'
    for i in range(int(sys.argv[2]),int(sys.argv[3])+1):
        if not os.path.exists(f'v4_3p/{i:04d}.png'):continue
        for n,z in zip(('contact','contact_toe'),make(i,act=os.environ.get('ACT','v4r_layers'),axo=os.environ.get('AXO','v4_layers'))):
            p=P(f'{out}/{n}/{cut(i)}/{i:04d}.png');p.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(p),z,[cv2.IMWRITE_PNG_COMPRESSION,3])
        print(i,{l:(int(q[0]),int(q[1]),q[2],round(q[3],2)) for l,q in pts(i).items()},flush=True)
