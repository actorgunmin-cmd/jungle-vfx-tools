"""Measured replacements for head(i) and pose(i) in AE/viewmatch.py. Pre-mirror camera space, same return types.

In AE/viewmatch.py, after its own definitions and before export():
    import sys; sys.path.insert(0, str(R/'Continuity'))
    from viewmatch_corrected import head, pose, fires
Requires the ORIGINAL POVset/POV.blend camera keys (2026-12-27 22:25). head() is relative to that base path.
If the base rotation is re-keyed or cameras() has already been applied, use head_world(i) and set rotation directly.
Pre-mirror +x is the actor's LEFT and becomes screen left after the edit's -100% X scale.
"""
import math,numpy as np
from pathlib import Path
_D=Path(__file__).resolve().parent
_H={int(r[0]):r for r in np.loadtxt(_D/'head_corrected.csv',delimiter=',',skiprows=1)}
_O={int(r[0]):r for r in np.loadtxt(_D/'rope_measured.csv',delimiter=',',skiprows=1)}
_S=np.loadtxt(_D.parent/'AE/events.csv',delimiter=',',skiprows=1)
_F=1920*28/36
def _in(i,k):
    # monotone cubic (PCHIP), numpy only so it runs in Blender's Python
    x,y=(np.array(c,float) for c in zip(*k));h=np.diff(x);s=np.diff(y)/h;m=np.zeros(len(x))
    for n in range(1,len(x)-1):
        if s[n-1]*s[n]>0:
            a,b=2*h[n]+h[n-1],h[n]+2*h[n-1];m[n]=(a+b)/(a/s[n-1]+b/s[n])
    def end(h0,h1,s0,s1):
        v=((2*h0+h1)*s0-h0*s1)/(h0+h1)
        return 0. if v*s0<=0 else 3*s0 if s0*s1<0 and abs(v)>3*abs(s0) else v
    m[0]=end(h[0],h[1],s[0],s[1]);m[-1]=end(h[-1],h[-2],s[-1],s[-2])
    i=min(max(i,x[0]),x[-1]);n=min(int(np.searchsorted(x,i,'right'))-1,len(h)-1);t=(i-x[n])/h[n]
    return float((1+2*t)*(1-t)**2*y[n]+t*(1-t)**2*h[n]*m[n]+t*t*(3-2*t)*y[n+1]+t*t*(t-1)*h[n]*m[n+1])
def _pt(x,y,d):return np.array([(x-960)*d/_F,(540-y)*d/_F,-d])
def _axes(z,a):
    z=np.array(z,float);z/=np.linalg.norm(z);x=np.cross([0.,1.,0.],z);x/=np.linalg.norm(x);y=np.cross(z,x);a=math.radians(a)
    return np.stack([x*math.cos(a)+y*math.sin(a),y*math.cos(a)-x*math.sin(a),z],axis=1)
def head(i):
    """Local Euler XYZ degrees, applied as base_rotation @ Euler (as cameras() already does). Valid 71..100, 259..288."""
    return tuple(float(v) for v in _H[int(i)][1:4])
def head_world(i):
    """World quaternion w,x,y,z of the finished camera, independent of base rotation keys."""
    return _H[int(i)][17:21].copy()
def fires(i):return int(i%5==0 and i<275)     # the gun is out of frame from 275
def bore(i):
    """Azimuth (+ pre-mirror right = final left) and elevation of the barrel in camera space, degrees."""
    if i<200:
        return (_in(i,[(72,-24.),(78,-21.),(85,-20.5),(90,-19.5),(96,-21.),(99,-23.5)]),
                _in(i,[(72,5.5),(78,9.5),(85,8.),(90,8.),(96,9.8),(99,9.3)]))
    return (_in(i,[(260,22.),(264,18.),(268,16.),(270,13.),(272,9.),(287,9.)]),
            _in(i,[(260,15.),(264,13.),(268,7.),(270,8.5),(272,8.5),(273,2.),(274,-13.),(275,-30.),(276,-48.),(277,-62.),(278,-74.),(287,-78.)]))
def pose(i):
    rec=[.61,1.,.39,.07,-.041][i%5] if i<275 else 0.
    roll=_H[int(i)][6];lean=_O[int(i)][1]
    if i<200:
        x=_in(i,[(72,845),(78,900),(85,873),(90,940),(96,925),(99,912)])
        y=_in(i,[(72,632),(78,570),(85,582),(90,570),(96,542),(99,542)])
        dist=_in(i,[(72,.99),(78,.98),(85,1.),(90,1.01),(99,1.04)])
        # view turns to the actor's right, so the rope moves inward and down with the measured look
        gx=250+5*(_H[72][4]-_H[int(i)][4]);gy=172+9*(_H[int(i)][5]-_H[72][5]);gd=.50
    else:
        x=_in(i,[(260,1480),(264,1480),(268,1455),(272,1440),(275,1450),(278,1480),(287,1480)])
        y=_in(i,[(260,440),(264,452),(268,600),(270,605),(272,641),(273,730),(274,885),(275,1100),(276,1400),(277,1740),(278,2080),(287,2300)])
        dist=1.0
        gx=150+5.6*(_H[260][4]-_H[int(i)][4]);gy=150+21*(_H[int(i)][5]-_H[260][5]);gd=.50
    j=max(0,i-1);dxy=np.clip(_S[i,1:3]-_S[j,1:3],-66,66)*_S[i,5]
    fade=float(np.clip((274-i)/3,0,1)) if i>200 else 1.
    x+=(.10*dxy[0]+5*rec)*fade;y+=(.10*dxy[1]-24*rec)*fade
    az,el=(math.radians(v) for v in bore(i));el+=math.radians(1.1*rec*fade)
    d=np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)])
    muzzle=_pt(x,y,dist-.029*rec*fade)
    gun=_axes(-d,roll+2.0*rec*fade)            # gun stays upright in the world while the head rolls
    grip=_pt(gx+1.7*rec*fade,gy,gd)
    palm=_axes([.035,.014,1.],lean)
    return muzzle,gun,grip,palm

