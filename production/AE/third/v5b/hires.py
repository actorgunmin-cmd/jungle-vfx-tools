"""hires.py <new rgba folder, any size> <out name> frames : 2560x1440 picture. Everything except the axolotl is the approved 1080 picture enlarged once (same filter as the film);
the axolotl is laid in at its own resolution: Q = up(picture) + T*( hi - up(lo) ) ,  hi/lo = premultiplied axolotl over what is behind it, T = what the layers in front let through"""
import sys;sys.path.insert(0,'E:/GreenScreen_3D/AE/third/v5b');import beauty as B,mblur as M
from beauty import *
sys.path.insert(0,'E:/GreenScreen_3D/AE/third/uhd');SIZES=[tuple(int(v) for v in q.split('x')) for q in os.environ.get('SIZES','2560x1440').split(',')]          # SIZES=2560x1440,3840x2160 : both films from the same layers, everything enlarged once
W2,H2=SIZES[0]
import scale;scale.S=(W2,H2)
def up(a):
    if a.ndim==3 and a.shape[2]==4:return np.dstack([scale.up(np.ascontiguousarray(a[...,:3])),scale.up(np.repeat(a[...,3:],3,2))[...,0]])
    if a.ndim==3 and a.shape[2]==1:return scale.up(np.repeat(a,3,2))[...,0]
    return scale.up(np.ascontiguousarray(a))
def blur_hi(i,H):
    if i not in M.L:return H
    o=dict(M.L);M.L[i]=(o[i][0]*W2/1920,*o[i][1:])
    try:return M.mblur(i,H)
    finally:M.L.clear();M.L.update(o)
def parts(i,n,X,e):
    N=K.O2+['grain_add','grain_sub'];Z=seal(i,X,ARG[2]) if n=='axolotl' and os.environ.get('V6') else None;rd=lambda m:X[...,[2,1,0,3]] if m==n else Z if m=='actor_shadow' and Z is not None else K.rd(m,i);Y=dict(zip(N,e.map(rd,N)));k=K.O2.index(n);U=np.zeros((1080,1920,3),'f4');T=np.ones((1080,1920,1),'f4')
    for m in K.O2[:k]:a=Y[m][...,3:];U=U*(1-a)+Y[m][...,:3]
    D=U*(1-Y[n][...,3:])+Y[n][...,:3]
    for m in K.O2[k+1:]:a=Y[m][...,3:];T=T*(1-a);D=D*(1-a)+Y[m][...,:3]
    return U[...,::-1],T,np.clip(D+Y['grain_add'][...,:3]-Y['grain_sub'][...,:3],0,1)[...,::-1]
def hi(i,new,e):
    global W2,H2
    n='axolotl_lens' if 249<=i<=259 else 'axolotl';v=cv2.imread(f'{new}/{i:04d}.png',-1);v=v.astype('f4')/(65535 if v.dtype==np.uint16 else 255);v[...,:3]*=v[...,3:]
    lo=cv2.resize(v,(1920,1080),interpolation=cv2.INTER_AREA)
    os.makedirs('v5b/_lo',exist_ok=True);cv2.imwrite(f'v5b/_lo/{i:04d}.png',np.rint(np.clip(np.dstack([lo[...,:3]/np.maximum(lo[...,3:],1e-4),lo[...,3]]),0,1)*65535).astype('u2'))
    X,q=layer(i,'v5b/_lo',n);os.makedirs(f'v5b/{ARG[2]}/{n}',exist_ok=True);cv2.imwrite(f'v5b/{ARG[2]}/{n}/{i:04d}.png',np.rint(X*65535).astype('u2'),[cv2.IMWRITE_PNG_COMPRESSION,2]);U,T,D=parts(i,n,X,e);ml=mblur(i,lo);cv=cover(prem(f'{old(i)}/{i:04d}.png'),cv2.imread(base(i,n),-1).astype('f4')/65535) if n=='axolotl_lens' else None
    S=np.maximum(v[...,3] if v.shape[1]==1920 else cv2.resize((v[...,3]>0).astype('f4'),(1920,1080),interpolation=cv2.INTER_AREA),ml[...,3])>0;ys,xs=np.where(S);whole=i in M.L or not len(xs)
    x0,x1,y0,y1=(0,1920,0,1080) if whole else (max(0,int(xs.min())-18)//3*3,min(1920,-(-(int(xs.max())+19)//3)*3),max(0,int(ys.min())-18)//3*3,min(1080,-(-(int(ys.max())+19)//3)*3))          # only the part of the picture with the animal needs the second half of the sum; a multiple of 3 lands on whole pixels in both sizes
    b=(slice(y0,y1),slice(x0,x1));q0=v.shape[1]/1920;vb=v[round(y0*q0):round(y1*q0),round(x0*q0):round(x1*q0)]
    for W2,H2 in SIZES:
        z=W2/1920;scale.S=(W2,H2);F0=up(D);scale.S=(round((x1-x0)*z),round((y1-y0)*z));H=vb if v.shape[1]==W2 else cv2.resize(vb,scale.S,interpolation=cv2.INTER_AREA if v.shape[1]>W2 else cv2.INTER_LANCZOS4);d=blur_hi(i,H)-up(ml[b])
        if n=='axolotl_lens':d=d*up(cv[b])[...,None]          # the gun and the hand stay in front of the fine detail too
        if 100<=i<=136:g=ml[b][...,3];d=d*up(np.where(g>.05,np.clip(X[b][...,3]/np.maximum(g,.05),0,1),1.).astype('f4')[...,None])[...,None]          # the fur of the hood in front of the seat
        F0[round(y0*z):round(y1*z),round(x0*z):round(x1*z)]+=up(T[b])[...,None]*(d[...,:3]-up(U[b])*d[...,3:]);yield W2,np.clip(F0,0,1),q
if __name__=='__main__':
    with TP(6) as e:
        for i in [int(x) for x in ARG[3].split(',')]:
            t=time.time()
            for w,f,q in hi(i,ARG[1],e):
                d='qhd' if w==2560 else 'uhd';os.makedirs(f'v5b/{ARG[2]}/{d}',exist_ok=True);p=f'v5b/{ARG[2]}/{d}/{i:04d}';cv2.imwrite(p+'_tmp.png',np.rint(f*65535).astype('u2'),[cv2.IMWRITE_PNG_COMPRESSION,1]);os.replace(p+'_tmp.png',p+'.png')
            print(i,'outline',q,'%.1fs'%(time.time()-t),flush=True)
