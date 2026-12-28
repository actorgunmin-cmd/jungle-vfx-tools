"""beauty.py <new rgba folder|same> <out name> frames[,..|a-b]   CPU only, writes v5b/<out>/{axolotl,3p}
Only the axolotl layer is exchanged in the approved stack; every other layer (actor, light, contact, rope, hearts, background, grain) is read as it is.
new layer = approved layer + (new pass - old pass), all premultiplied display values. The small rest the compositor adds (air glow, look) stays; inside the solid body that rest is limited to 4/255 on warm colours (crown, gem),
which takes away the blocky pink patches on crown and ruby (the inverse display curve cannot hold bright saturated colours).
New pass must have the same pose and outline; the change of the outline is measured and printed. Fur at the seat (f100-136) and the approved blur (f112-116) are applied the same way as before."""
import sys,os,cv2,numpy as np,time
from concurrent.futures import ThreadPoolExecutor as TP
sys.path[:0]=['E:/GreenScreen_3D/AE/third/contact'];sys.argv,ARG=[sys.argv[0]],sys.argv
import final_contact as F,finish as K
from shoulder import shoulder
from mblur import mblur
os.chdir('E:/GreenScreen_3D/AE/third');L='../../Leap/'
if os.environ.get('V6'):                  # V6=1 : new layers of v5b/ov_layers (earlier contact shade, petal behind the face) weaker light of the body on him: actor_bounce)
    K.S.insert(0,'v5b/ov_layers')
if os.environ.get('ACT'):K.S.insert(0,os.environ['ACT'])          # ACT=<folder with actor/<cut>/####.png> : other light on him
def old(i):
    if i>=288:return next(d for d in('end_v4w/out1080/rgba',L+'v4/out1080/rgba') if os.path.exists(f'{d}/{i:04d}.png'))
    return L+('v4c' if 100<=i<=142 else 'v4_scopefix' if 177<=i<=213 else 'v4')+'/out1080/rgba'
def prem(p):
    v=cv2.imread(p,-1)
    if v is None:return None
    v=v.astype('f4')/(65535 if v.dtype==np.uint16 else 255);v[...,:3]*=v[...,3:];return v if v.shape[0]==1080 else cv2.resize(v,(1920,1080),interpolation=cv2.INTER_AREA)
def press(P,i):
    """the 10 % the compositor takes off bright green skin (AXK). It must be known, or the pattern of the OLD highlights would stay printed on the new skin"""
    a=np.maximum(P[...,3:],1e-4);d=P[...,:3]/a;pk=d.max(2,keepdims=True);k=1-.10*F.sm((pk-.60)/.28)*F.sm((d[...,1:2]-d[...,2:3]*1.08)/.08);o=P.copy();o[...,:3]*=k;return o
def base(i,n):
    for d in(f'contact/sh_layers',):                       # f100-142: the layer before fur and blur
        p=f'{d}/{n}/{F.cut(i)}/{i:04d}.png'
        if 100<=i<=142 and os.path.exists(p):return p
    return K.src(n,i)
def cover(P,B):return np.where(P[...,3:]>.02,np.clip(B[...,3:]/np.maximum(P[...,3:],.02),0,1),1.).astype('f4')
def layer(i,new,n='axolotl',lim=4/255.):
    P=prem(f'{old(i)}/{i:04d}.png');N=P if new=='same' else prem(f'{new}/{i:04d}.png');B=cv2.imread(base(i,n),-1).astype('f4')/65535
    if N is None:return None,None
    if n=='axolotl_lens' and new!='same':                  # f249-259: the gun, the hand and the scope are cut out of the layer. The cut goes on the new pass as a cover, old highlights do not stay
        k=cover(P,B);N=N*k;Pk=P*k;R=B[...,:3]-press(P,i)[...,:3]*k;s=F.sm((P[...,3:]-.9)/.09);R=R*(1-s)+np.clip(R,-lim,lim)*s*k
        return np.clip(np.dstack([N[...,:3]+R,N[...,3]]),0,1),(float(np.abs(N-Pk)[...,3].max()),int((np.abs(N-Pk)[...,3]>.1).sum()))
    Pc=press(P,i) if i<325 else P;R=B-Pc;N=Pc if new=='same' else N
    R[...,3]=0 if new=='same' else R[...,3];s=F.sm((P[...,3:]-.9)/.09)*F.sm((P[...,2:3]-P[...,1:2]*1.15)/.06);s=cv2.GaussianBlur(cv2.dilate(s,np.ones((5,5),'u1')),(0,0),1.)[...,None]*(P[...,3:]>.5);R[...,:3]=R[...,:3]*(1-s)+np.clip(R[...,:3],-lim,lim)*s
    if new!='same' and n=='axolotl':t=F.sm((P[...,3:]-.9)/.09);R[...,:3]=R[...,:3]*(1-t)+np.clip(R[...,:3],-lim,lim)*t          # nothing of the old skin pattern may stay
    X=N+R;X[...,3]=np.clip(N[...,3]+(B[...,3]-P[...,3]),0,1)
    if new!='same' and n=='axolotl':                       # soft outline: colour of the new skin follows the final cover, the old compositor's edge colour does not stay (it printed a thin pink line round the belly)
        A=X[...,3:];Na=N[...,3:];r=np.where(Na>.02,np.clip(A/np.maximum(Na,.02),0,1.6),1.);rb=np.where(P[...,3:]>.02,np.clip(B[...,3:]/np.maximum(P[...,3:],.02),0,1.6),1.);rest=B[...,:3]-Pc[...,:3]*rb;q=F.sm((np.maximum(P[...,3:],Na)-.01)/.04)
        X[...,:3]=X[...,:3]*(1-q)+(N[...,:3]*r+np.clip(rest,-lim,lim)*t*A)*q
    X=np.clip(X,0,1);act=None
    if 100<=i<=136 and n=='axolotl':
        r=shoulder(i,X,F.rd16(K.src('actor',i)))
        if r:X=r[3]
        X=mblur(i,X)
    return np.clip(X,0,1),(float(np.abs(N[...,3]-P[...,3]).max()),int((np.abs(N[...,3]-P[...,3])>.1).sum()))
def seal(i,X,out):
    """the shade on the jacket fades just inside the outline of the animal, so the bright jacket shone through the soft outline as a thin line. The shade next to the outline is carried on under it (only darker, never lighter). Written as a layer for the project file"""
    S=cv2.imread(K.src('actor_shadow',i),-1).astype('f4')/65535;w=(X[...,3]<.005).astype('f4');b=cv2.GaussianBlur(w,(0,0),3.);f=cv2.GaussianBlur(S*w[...,None],(0,0),3.)/np.maximum(b,1e-4)[...,None]
    k=F.sm((X[...,3:]-.003)/.02)*F.sm((b[...,None]-.004)/.02)*(f[...,3:]>S[...,3:]);S=S*(1-k)+f*k
    d=f'v5b/{out}/actor_shadow';os.makedirs(d,exist_ok=True);cv2.imwrite(f'{d}/{i:04d}.png',np.rint(np.clip(S,0,1)*65535).astype('u2'),[cv2.IMWRITE_PNG_COMPRESSION,2]);return S[...,[2,1,0,3]]
def frame(i,new,out,e):
    t=time.time();n='axolotl_lens' if 249<=i<=259 else 'axolotl';X,q=layer(i,new,n)
    if X is None:print(i,'no new pass');return
    Z=seal(i,X,out) if n=='axolotl' and os.environ.get('V6') else None;rd=K.rd;K.rd=lambda m,j:X[...,[2,1,0,3]] if m==n else Z if m=='actor_shadow' and Z is not None else rd(m,j)
    try:f=K.picture(i,e)
    finally:K.rd=rd
    for d,v in((n,np.rint(X*65535).astype('u2')),('3p',f)):os.makedirs(f'v5b/{out}/{d}',exist_ok=True);cv2.imwrite(f'v5b/{out}/{d}/{i:04d}.png',v,[cv2.IMWRITE_PNG_COMPRESSION,2])
    o=cv2.imread(f'v4f_3p/{i:04d}.png' if os.path.exists(f'v4f_3p/{i:04d}.png') else f'v4r_3p/{i:04d}.png').astype(int);D=np.abs(f-o).max(2);far=D[X[...,3]<.002]
    print(i,'outline diff max %.2f px>.1: %d'%q,'| picture diff max',D.max(),'n>4',int((D>4).sum()),'outside the animal',int(far.max()) if far.size else '-','%.1fs'%(time.time()-t),flush=True)
if __name__=='__main__':
    N=[]
    for a in ARG[3].split(','):b=a.split('-');N+=range(int(b[0]),int(b[-1])+1)
    with TP(6) as e:
        for i in N:frame(i,ARG[1],ARG[2],e)
