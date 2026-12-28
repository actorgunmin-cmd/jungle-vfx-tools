"""hand.py : cool forest light on the bare skin of the first-person hand only (2D colour, luminance kept). recombines the saved layers, so nothing else can move.
the light is that of AE/third/actorlight7 (surface x blue light + a little sheen), with less red in the blue so it does not go purple"""
import sys,json,cv2 as c,numpy as n
from pathlib import Path
E=Path('E:/GreenScreen_3D/AE/early');sys.path[:0]=[str(E)];import povcommon as pc
SRC=dict(A=(E/'axo5/layers_A10t/A',72,E/'axo5/A10t/A',E/'skinM1'),B=(E/'final7_layers/B',260,E/'final7/B',E/'skinB5'))
L=n.float32([.0722,.7152,.2126]);lin=lambda x:n.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);dsp=lambda x:n.where(x<=.0031308,x*12.92,1.055*n.maximum(x,1e-9)**(1/2.4)-.055)
E1=n.float32([1.75,1.04,.46]);E2=n.float32([2.7,1.08,.38]);E2/=(E2*L).sum()
def mask(s,i):
    p=SRC[s][3]/f'skin_{i:04d}.npz'
    if not p.exists():return n.zeros((1080,1920),'f4')
    k=n.load(p)['skin'].astype('f4').clip(0,1)
    if s=='B' and i==270:k[990:1070,1920-400:1920-345]=0
    kx,ky=map(float,pc.view_kick(i));return c.warpAffine(k[:,::-1].copy(),n.float32([[1,0,kx],[0,1,-ky]]),(1920,1080)).clip(0,1)
def tint(h,k,g):                       # h premultiplied display colour + alpha 0-1, k skin share, g strength
    a=h[...,3];m=(k>.003)&(a>.01);x=(h[...,:3]/n.maximum(a,.01)[...,None]).clip(0,1);y0=lin(x);y=(y0@L);m1=y0*E1;m1=m1/((m1@L)+1e-6)[...,None]*y[...,None];cool=.72*m1+.28*y[...,None]*E2
    w=(k/n.maximum(a,.05)).clip(0,1);lit=n.clip((y-.05)/.25,0,1);w=c.GaussianBlur(w,(0,0),.6)*m*g*(1-.35*lit)
    o=h.copy();o[...,:3]=n.where(m[...,None],n.minimum(dsp((y0+(cool-y0)*w[...,None]).clip(0,1))*a[...,None],h[...,3:]),h[...,:3]);return o
rd=lambda p:c.imread(str(p),-1).astype('f4')/65535
def frame(s,i,g):
    D,o,F,_=SRC[s];O=json.load(open(D/'_order.json'));p=lambda k:D/k/str(o)/f'{i:04d}.png';z=zb=0;new=None
    for k in O:
        if not p(k).exists():continue
        v=rd(p(k))
        if k=='hands_gun':new=tint(v,mask(s,i),g);new=n.rint(new*65535);v=(new/65535).astype('f4');new=new.astype('u2')
        z=z*(1-v[...,3:])+v[...,:3]
    for k,q in(('grain_add',1),('grain_sub',-1)):
        if p(k).exists():z=z+q*rd(p(k))[...,:3]
    return new,n.rint(z.clip(0,1)*255).astype('u1')
