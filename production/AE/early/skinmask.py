"""gun hand in shot B: skin found by colour ratio (it returns more green and red against blue than the grey cloth does) next to the grip; specks of wrist poking through the sleeve"""
import numpy as np,cv2
from scipy import ndimage as N
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
LAST=[None]
def poke(a,k):
    """islands of skin with cloth all round them = wrist poking through the sleeve -> painted with the cloth next to them"""
    l,n=N.label(N.binary_opening(k>.4,iterations=2));z=np.bincount(l.ravel());z[0]=0;big=z.argmax();out=a.copy();hit=[];gone=np.zeros(k.shape,'f4')
    for j,sl in enumerate(N.find_objects(l),1):
        A=z[j]
        if j==big or not 25<A<1500:continue
        w=np.s_[max(sl[0].start-14,0):sl[0].stop+14,max(sl[1].start-14,0):sl[1].stop+14];M=l[w]==j;ring=N.binary_dilation(M,iterations=8)&~N.binary_dilation(M,iterations=4);c=a[w];lum=c[...,:3].mean(-1)
        blue=(c[...,2]>c[...,0]*1.25)&(c[...,3]>.95)&(k[w]<.1)
        if blue[ring].mean()<.42:continue
        D=N.binary_dilation(M,iterations=4);wt=(~D&blue).astype('f4');f=np.stack([N.gaussian_filter(c[...,q]*wt,5)/(N.gaussian_filter(wt,5)+1e-4) for q in range(3)],-1);b=np.maximum(N.gaussian_filter(D.astype('f4'),1.2),D)[...,None];out[w][...,:3]=c[...,:3]*(1-b)+f*b;gone[w]=np.maximum(gone[w],b[...,0]);hit.append((1919-sl[1].start,sl[0].start,int(A)))
    LAST[0]=gone;return out,hit
