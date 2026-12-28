"""Jungle night look. Pass straight BGR plate, zero-based frame index.
Returns BGR uint8. Reuse original alpha unchanged. CPU-only.
The source motion is tracked in plate space. No face synthesis or reprojection.
"""
from pathlib import Path
import numpy as np, cv2 as cv
_root=Path(__file__).resolve().parent
track=np.loadtxt(_root/'track.csv',delimiter=',',skiprows=1)
def _sat(v):return np.clip(v,0.,1.)
def _s(v):
    v=_sat(v)
    return v*v*(3.-2.*v)
def _maps(i,alpha):
    _,top,bot,ex,ey,lx,ly,power,*_=track[i].astype("float32")
    x=np.arange(480,dtype=np.float32)[None,:]*4+1.5
    y=np.arange(270,dtype=np.float32)[:,None]*4+1.5
    if alpha is None:
        a=cv.imread(str(_root.parent/f'Roto/guide/{i:04d}.png'),0)
    else:a=alpha
    m=cv.resize(a,(480,270),interpolation=cv.INTER_AREA).astype('float32')/(65535. if a.dtype==np.uint16 else (255. if a.dtype==np.uint8 else 1.))
    # Two scales of occlusion normals approximated by gradients on softened matte.
    def normals(s):
        z=cv.GaussianBlur(m,(0,0),s)
        return cv.Sobel(z,-1,1,0)*(-s*.31),cv.Sobel(z,-1,0,1)*(-s*.31)
    ux,uy=normals(10)
    vx,vy=normals(2.7)
    moon=np.maximum(0.,.86*ux-uy)*.95+np.maximum(0.,.84*vx-vy)*.9
    # Luminous axolotl practical falls off strongly after the first quarter metre.
    sx,sy=lx-x,ly-y
    sq=sx*sx+sy*sy
    key=power/(1+sq/(142*142))
    nd=_sat(((ux+.34*vx)*sx+(uy+.34*vy)*sy)/np.sqrt(sq+1))
    # Eye anchors and orientation are approximate, used for broad grades only.
    head=np.exp(-.5*((x-ex)**2/140**2+(y-ey)**2/175**2))
    hand=np.exp(-.5*((x-(lx-34))**2/155**2+(y-(ly+398))**2/125**2))
    return cv.split(cv.resize(cv.merge((moon,key,nd,head,hand)),(1920,1080),interpolation=cv.INTER_LINEAR))
def apply(frame_bgr_uint8,i,alpha=None,energy=1.):
    """energy in [0,1] scales the localized mint contribution, top/edge moon remains."""
    if frame_bgr_uint8.shape!=(1080,1920,3) or frame_bgr_uint8.dtype!=np.uint8: raise ValueError('Expected 1920 x 1080 BGR uint8 straight plate.')
    moon,key,nd,head,hand=_maps(i,alpha)
    key*=energy
    b,g,r=cv.split(frame_bgr_uint8.astype('float32')/255.)
    # Suppress green spill. Use a spectral highlight proxy to relocate baked-in orange light.
    g=np.minimum(g,.58*b+.42*r+.012)
    l=.24*r+.56*g+.20*b
    warm=_s((r-b-.068)/.31)*_s((r-.31)/.52)
    warm=cv.GaussianBlur(warm,(5,5),1.15)
    y=np.maximum(l-.047,0.)
    # Local contrast along wet skin and jacket folds, avoid contour sharpening.
    low=cv.GaussianBlur(l,(7,7),1.6)
    texture=np.maximum(0.,l-low)
    y=np.maximum(y+(l-low)*.32,0.)
    smoothskin=_s((r-b-.015)/.105)*(1-warm)
    skin=smoothskin*_sat(head*1.5+hand)
    # Ambient reflected blue. Keep skin's red response in shadow.
    light=.93+.11*head+.42*hand
    base=y*light*(1.-.35*warm)
    moonpower=(moon*.92+warm*.37)*(1.-_sat(key*2.05))
    sky=(base+.032)*moonpower
    # Motivated localized green. The original plate key controls specular shape.
    green=key*(.85+1.85*nd+1.28*warm)
    gl=(y+.045)*green*(1-.12*head)
    spec=texture*(.52+1.03*moon+.66*green)+head*y*y*.21
    B=base*(.44-.132*skin)+.067*b+sky*1.34+gl*.78+spec*1.1
    G=base*(.29-.042*skin)+.052*g+sky*.85+gl*1.18+spec*.92
    R=base*(.093+.105*skin)+.040*r+sky*.33+gl*.46+spec*.55
    # Rolloff and very small practical indicators on costume/prop.
    red=_s((r-2.25*g-.05)/.25)*_s((r-.32)/.47)
    R+=red*r*.51
    def curve(z):
        excess=np.maximum(z-.53,0.)
        z=z-excess+excess/(1+excess/.45)
        return np.clip(z*255.+.5,0,255).astype(np.uint8)
    return cv.merge((curve(B),curve(G),curve(R)))


