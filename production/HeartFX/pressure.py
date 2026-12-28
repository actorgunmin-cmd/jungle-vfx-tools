"""Local 3D heart FX. Python 3, NumPy and OpenCV; CPU only.
Usage from project root: python HeartFX/heartfx.py --demo, or --render
"""
import csv, math, os, argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
W,H,N=1920,1080,360
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
F=np.float32
rng=np.random.default_rng(9843)
SHAPE=['00110001100','01111011110','11111111111','11111111111','11111111111','01111111110','00111111100','00011111000','00001110000','00000100000']
bits=np.array([list(map(int,row)) for row in SHAPE],np.uint8)
yy,xx=np.where(bits)
xy=np.column_stack((xx-5,yy-4.5)).astype(F)
padded=np.pad(bits,1)
sd=cv2.distanceTransform(padded,cv2.DIST_L2,5)[yy+1,xx+1]
thick=.96+.26*(sd-1)+rng.uniform(-.065,.065,len(sd))
centres=np.column_stack((xy,np.zeros_like(xx))).astype(F)
radius=np.column_stack((np.full((len(xx),2),.5),thick)).astype(F)
tint=rng.uniform(-.08,.08,len(sd)).astype(F)
def rot(ax,ay,az):
    a,b,c=np.cos([ax,ay,az]);d,e,f=np.sin([ax,ay,az])
    return np.array(((b*c,d*e*c-a*f,a*e*c+d*f),(b*f,d*e*f+a*c,a*e*f-d*c),(-e,d*b,a*b)),F)
def unit(x):
    return x/np.sqrt(np.maximum(1e-12,np.sum(x*x,axis=-1,keepdims=True)))
swatches=np.array([[129,30,255],[229,255,36],[41,187,255],[250,95,170],[166,47,255],[255,203,52],[66,93,255],[188,255,88]],F)/255.
events=np.loadtxt(BASE/'AE/events.csv',delimiter=',',skiprows=1)
births=list(range(-50,0,5))+list(np.flatnonzero(events[:,7]))
impact={int(v[0]):v for v in np.atleast_2d(np.loadtxt(BASE/'GustLock/contacts.csv',delimiter=','))}
def live(i):
    return [int(b) for b in births if i-46<=b<=i]
def shot(i):
    if i>=275:return i-270,270,0.
    b=live(i)[-1];a=i-b
    return a,b,(.065+.935*math.exp(-.74*a*a))*(.72+.28*events[b,8])
def angles3(b,a,base):
    r=randoms(int(b))
    drift=smooth(a/4)
    # Distinct initial attitudes, precession, side-on glints, and occasional complete tumbles.
    spin=(.065+.082*abs(r[17,0]))*a
    ax=.14*r[17,4]+drift*(.47*math.sin(.132*a+4*r[17,1])+.36*r[18,4])
    ay=.21*r[18,1]+drift*((1.28 if r[18,0]>.06 else .59)*math.sin(spin+2.4*r[19,0]))
    if int(b)%7 in (1,3):ay=drift*spin*(1 if r[18,3]>0 else -1)
    az=base[2]+drift*(.48*r[18,2]+.27*math.cos(.23*a+3*r[19,2]))
    return (ax,ay,az)
def width3(b,a):
    q=randoms(int(b))[21,2]
    return 1+smooth(a/5)*(.26*q-.05)
def palette(born,age):
    return swatches[0]+smooth(age/3.2)*(swatches[(births.index(born) if born in births else int(born)//5)%len(swatches)]-swatches[0])
def render_heart(size,angles,screenx=960,screeny=540,lens=3744,born=0,age=0):
    """Subpixel pinhole rays intersect a rotated array of cut jewel-like cuboids.
    Output is premultiplied BGR-alpha. Each pixel keeps minimum camera-space depth."""
    sc=4 if size<36 else 3 if size<85 else 2
    side=2*int(math.ceil(size*.81+2))
    width=side*sc
    fac=size*sc/11
    view=np.array([(screenx-960)/lens,(screeny-540)/lens,1],F)
    R=rot(*angles)
    n=len(centres)
    # Every rotated box projects to its own conservative screen rectangle.
    corners=np.indices((2,2,2),dtype=F).reshape(3,-1).T*2-1
    pts=(centres[:,None,:]+radius[:,None,:]*corners)@R.T
    dist=F(lens*11/size)
    pts2=(pts[:,:,:2]-pts[:,:,2:]*view[:2])*fac/(1+pts[:,:,2:]/dist)+width*.5
    lo=np.floor(pts2.min(1)).astype(np.int32)
    dim=np.ceil(pts2.max(1)).astype(np.int32)-lo
    counts=dim[:,0]*dim[:,1]
    cells=np.repeat(np.arange(n,dtype=np.int32),counts)
    j=np.arange(len(cells),dtype=np.int32)-np.repeat(np.cumsum(counts,dtype=np.int32)-counts,counts)
    U=lo[cells,0]+j%dim[cells,0];V=lo[cells,1]+j//dim[cells,0]
    # Parameter along the ray is the offset from the plane through the heart's center.
    point=np.column_stack(((U+(.5-width*.5))/fac,(V+(.5-width*.5))/fac,np.zeros_like(U))).astype(F)
    direction=(view+point/dist)@R
    start=point@R-centres[cells]
    r=radius[cells]
    inv=1/np.where(np.abs(direction)>1e-7,direction,1e-7)
    mid=-start*inv;extent=np.abs(inv)*r
    near=np.max(mid-extent,axis=1)
    far=np.min(mid+extent,axis=1)
    hit=(far>=near)&(U>=0)&(U<width)&(V>=0)&(V<width)
    index=V*width+U
    depth=np.full(width*width,np.inf,F)
    np.minimum.at(depth,index[hit],near[hit])
    ii=np.flatnonzero(hit)
    ii=ii[near[ii].astype(F)==depth[index[ii]]]
    cid=cells[ii]
    p=start[ii]+direction[ii]*near[ii,None]
    # Signed distance bevel normals. The different column depths break up broad highlights.
    bev=.073
    rim=np.maximum(np.abs(p)-radius[cid]+bev,0)
    local=unit(rim*np.sign(p))
    normal=local@R.T
    viewer=-unit(direction[ii])@R.T
    dot=lambda n:np.maximum(0,normal@np.array(n,F))
    facing=np.clip((viewer*normal).sum(1),0,1)
    edge=(1-facing)**2.5
    cut=(np.sum(rim,axis=1)/bev-1).clip(0,1)
    l=dot((-.37,-.76,-.53))
    rgb=np.empty_like(normal)
    perimeter=(sd[cid]<=1).astype(F)
    glint=np.power(dot((-.32,-.47,-.82)),30)+.8*np.power(dot((.68,-.12,-.72)),26)
    # Curved caustic and Fresnel modulation in local coordinates.
    px,py=xy[cid,0]+p[:,0],xy[cid,1]+p[:,1]
    caustic=np.exp(-((py+2.6+.24*px+.13*px*px)**2)*.65)
    f=tint[cid]+.10*perimeter+.13*edge+.11*cut+.028*(p[:,1]+1)+.09*caustic-.017*py
    sparkle=np.exp(-((px+2.75)**2+(py+3.85)**2)*1.45)
    base=palette(born,age)
    jelly=(.86+.20*l+.22*f-.13*perimeter+.14*edge)
    milk=np.clip(.055+.48*f+sparkle*.98+glint*(.42+.46*perimeter)+cut**2*(.14+.48*perimeter)+.28*edge,0,1)
    rgb=base[None,:]*jelly[:,None]
    rgb+=(1.-rgb)*milk[:,None]
    # Face markings live in the local coordinates of the bevelled voxels.
    front=(normal[:,2]<-.60).astype(F)*smooth((size-33.)/21.)
    if (int(born)//5)%3!=1:
        eye=((np.abs(px)-2.05)/.40)**2+((py+.48)/.58)**2
        cheeks=((np.abs(px)-2.68)/.80)**2+((py-.38)/.34)**2
        wink=(int(born)//5)%4==0 and 18<=age<=21
        if wink:eye=np.where(px>0,((px-2.)/.64)**2+((py+.38+.29*np.abs(px-2.))/.19)**2,eye)
        grin=(np.abs(px)<.91)&(np.abs(py-(.78-.57*px**2))<.175)
        ink=np.maximum(np.clip(1.4-eye,0,1),grin)*front
        rgb+=(np.array([.27,.055,.26],F)-rgb)*ink[:,None]
        rgb+=(np.array([.57,.17,1.],F)-rgb)*(.78*front*np.exp(-cheeks))[:,None]
        rgb+=((eye<1)&((np.abs(px)+.12-2.05)**2+(py+.70)**2<.031))[:,None]*.75*front[:,None]
    alpha=(.96-.075*perimeter+.03*edge+.02*tint[cid]).clip(.8,.99)
    buf=np.zeros((width*width,4),F)
    buf[index[ii],:3]=np.minimum(rgb,1)*alpha[:,None]
    buf[index[ii],3]=alpha
    return cv2.resize(buf.reshape(width,width,4),(side,side),interpolation=cv2.INTER_AREA)

@lru_cache(maxsize=1)
def cam():
    p=BASE/'Camera/camera_360.csv'
    if p.exists():
        a=np.loadtxt(p,delimiter=',',skiprows=1)
        return a[:,16:25].reshape(N,3,3),a[:,10]
    return np.tile(np.eye(3),(N,1,1)),np.full(N,3744.)
def sample(arr,t):
    i,j=int(max(0,min(N-2,t))),int(max(1,min(N-1,t+1)))
    return arr[i]+max(0,min(1,t-i))*(arr[j]-arr[i])
@lru_cache(maxsize=1)
def tracking():
    p=BASE/'AE/events.csv'
    with p.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==N
    a=np.array([[float(r[k]) for k in ('x','y','dx','dy','visible','confidence')] for r in rows])
    assert all(int(r['i'])==i for i,r in enumerate(rows))
    return a
@lru_cache(maxsize=1)
def eyetrack():
    p=BASE/'Relight/track.csv'
    if p.exists():
        return np.loadtxt(p,delimiter=',',skiprows=1)[:,3:7]
    return None
def demo_track():
    return np.tile(np.array([1386.,989.,.87,.49,1.,1.]),(N,1))
def smooth(t):
    t=max(0.,min(1.,t));return t*t*(3.-2.*t)
@lru_cache(maxsize=128)
def randoms(t):
    return np.random.default_rng(6521+t*17).uniform(-1,1,(40,6))
def path(t,b,track,still=False):
    # Independent parent trajectory in the f180 camera, reprojected through the current lens.
    a=t-b
    x,y,dx,dy,v,conf=track[max(b,0)]
    if not np.isfinite(x+y+dx+dy):return None
    # The light source stays outside the plate when the unseen barrel drops below.
    # Once its 2D tracking confidence goes to zero ONLY the returned bubbles are visible.
    if (conf<=0 or b>=275) and not still:return None
    norm=math.hypot(dx,dy)
    if norm<.001:return None
    dx,dy=dx/norm,dy/norm
    r=randoms(b)
    # Fine variation, rising against gravity like bubbles after the first few frames.
    boost=1-math.exp(-a/8.4)
    thrust=boost*(268+29*r[1,0])
    dxw=dx*thrust+(a/39.)**1.45*(r[0,1]*86-42*dx)+math.sin(.2*a+r[1,1]*2)*a*.49
    dyw=dy*thrust*(1-.79*smooth(a/22))-(.63+.048*r[0,2])*a*a/(1+.019*a)
    # Crosswind around the edge of the shot. Pressurized bubbles decelerate
    # over 1/3 s then curve upward. Always leave the barrel in its actual direction.
    if not still:
        left=smooth((395-x)/410)
        right=smooth((x-(W-395))/410)
        cross=left-right
        swirl=smooth((a-2.)/29.)*cross
        dxw+=swirl*(min(900.,max(0.,max(-x,x-W))+452.)+70.*r[0,4])
        dyw-=smooth((a-1.)/18.)*max(0.,y-855.)*.48
    cm,fl=cam()
    if not still:
        m=sample(cm,t)@np.linalg.inv(cm[max(0,b)])
        uv=m@np.array([x+dxw,y+dyw,1.])
        # Bubbles in the wash near the outer margins share some camera velocity.
        # Do not apply the distant wall's entire pan when a heart has just left the lens.
        anchor=x+dxw
        x,y=uv[:2]/uv[2]
        bound=abs(cross)
        x+=(anchor-x)*bound*.89
        persp=np.clip(sample(fl,t)/fl[max(0,b)]/uv[2],.65,1.4)
    else:
        x+=dxw;y+=dyw;persp=1.
    # The burst opens in the first four frames. The centre then travels away from the camera.
    z=1.+(1.30+.33*r[16,2])*a/35.
    collapse=smooth((a-28.-2.*r[18,2])/5.)
    scale=(16.+81.*(1-math.exp(-.57*a)))*(1.+.072*r[1,2])*persp/z*(1.-.96*collapse)
    # Gentle rotations present the heart profile at every phase.
    angles=(.135+math.cos(a*.119+r[1,3]*2.8)*.195,.26*math.sin(a*.134+r[1,4]*3)+.065,.19*math.cos(a*.17+r[2,1]*3)+.19*r[1,0])
    fade=float(collapse<.999)
    if v<.5 and 0<=track[max(0,b),0]<W and 0<=track[max(0,b),1]<H:
        fade=0.
    if not still:
        # Preserve both actor eyeline and the little rope-clinger.
        eyes=eyetrack()
        if eyes is not None:
            ex,ey,lx,ly=sample(eyes,t)
            m=smooth((a-3)/9)
            sep=math.hypot((x-ex)*.85,(y-ey))
            fade*=1.-m*.92*(1.-smooth((sep-100)/92))
            sep=math.hypot(x-lx,(y-ly)*.7)
            fade*=1.-m*.8*(1.-smooth((sep-65)/87))
    if b>=0 and a<4. and not still and v>.5:
        # Immediately after ignition follow the current moving barrel, including tilt.
        bx,by,ux,uy,on,quality=sample(track,t)
        f=(1.-smooth(max(0.,a-.5)/3.3))*min(1,quality*1.75)
        speed=(27.+8*r[1,0])
        x+=f*(bx+ux*speed*a-x);y+=f*(by+uy*speed*a-y)
    # As the little balloons catch the wake their buoyancy and lateral slip diverge.
    spread=smooth((a-4.)/21.)
    x+=spread*(r[20,4]*67+20*math.sin(a*.175+b))
    y+=spread*(r[20,3]*53+15*math.sin(a*.142+b*1.4))
    if b in impact and not still:
        # The leading pellet passes through the leaf. The slower candy bubbles lift up in the spray.
        hit=impact[b]
        sx,sy=hit[1:3]
        ux,uy=hit[3:5]
        dist=hit[8]
        small=smooth((140.-dist)/102.)
        if small>0:
            hitx,hity=hit[6:8]
            flight=max(.6,min(2.2,dist/36.))
            release=smooth(a/flight)
            stop=max(0.,a-flight)
            cross=(1 if sx<960 else -1)
            # Bring the wake back up from the edge only after its physical point of contact.
            targetx=sx+(hitx-sx)*release+cross*(3.7+1.8*r[17,1])*stop+12.*r[18,1]*math.sin(.3*stop)
            targety=sy+(hity-sy)*release-(6.9+.8*r[17,3])*stop-.24*stop*stop
            camdelta=sample(cm,t)@np.linalg.inv(cm[b])@np.array([hitx,hity,1])
            targetx+=(camdelta[0]/camdelta[2]-hitx)*.41*release
            targety+=(camdelta[1]/camdelta[2]-hity)*.68*release
            follow=small*(1.-smooth((a-13.)/14.))
            x+=follow*(targetx-x);y+=follow*(targety-y)
            scale*=1.+follow*.08*smooth(a/4.)
    return x,y,scale*width3(b,a),angles3(b,a,angles),fade,z
def stamp(layer,item,x,y,power=1):
    sh,sw=item.shape[:2]
    ox,oy=int(round(x-sw/2)),int(round(y-sh/2))
    x0,y0=max(0,ox),max(0,oy)
    x1,y1=min(W,ox+sw),min(H,oy+sh)
    if x1<=x0 or y1<=y0:return
    p=item[y0-oy:y1-oy,x0-ox:x1-ox]*power
    q=layer[y0:y1,x0:x1]
    q[:]=q*(1-p[:,:,3:])+p
def blur(item,x,y,vx,vy,shutter=.28):
    # Intra-frame linear shutter average of the actual current projected object.
    sx,sy=vx*shutter,vy*shutter
    padding=int(max(abs(sx),abs(sy))*.5)+3
    h,w=item.shape[:2]
    n=max(2,min(18,int(math.hypot(sx,sy)*1.25)+1))
    result=np.zeros((h+padding*2,w+padding*2,4),F)
    for u in (np.arange(n)+.5)/n-.5:
        M=np.array([[1,0,padding+u*sx+x-round(x)],[0,1,padding+u*sy+y-round(y)]],F)
        result+=cv2.warpAffine(item,M,(result.shape[1],result.shape[0]),flags=cv2.INTER_LINEAR)
    return result/n
def sparkle(s,theta):
    # Tiny out-of-focus square chips, not additional large hearts.
    r=int(math.ceil(s))+2
    y,x=np.mgrid[-r:r+1,-r:r+1].astype(F)
    m=np.maximum(np.abs(x*math.cos(theta)-y*math.sin(theta)),np.abs(x*math.sin(theta)+y*math.cos(theta)))
    a=np.clip(s*.5+.5-m,0,1)
    v=np.clip((m-.21*s)*2,0,1)
    return np.stack((a*(.75+.22*v),a*(.23+.63*v),a,a),2)
def draw(i,track,still=False):
    canvas=np.zeros((H,W,4),F)
    glow=np.zeros((H,W),F)
    x,y,dx,dy,v,c=track[i]
    age0,last,pulse=shot(i)
    if v>.5 and np.isfinite(x+y):
        X,Y=round(x),round(y)
        if -150<X<W+150 and -150<Y<H+150:
            edge=min(X+8,Y+8,W+8-X,H+8-Y)
            strength=(.55+.45*smooth(edge/36))*(.7+.3*smooth(c/.75))
            pulse*=strength
            cv2.circle(glow,(X,Y),11,float(pulse),-1)
            s=32
            U,V=np.mgrid[-s:s+1,-s:s+1].astype(F)
            A=np.exp(-.5*((U/7)**2+(V/7)**2))*pulse
            stamp(canvas,np.stack([A*.88,A*.5,A,A],2),X,Y)
            # A two-frame pre-emission under pressure at the lip of the moving barrel.
            # Offset in the actor's current local axis. No separate offscreen emitter.
            arc=pulse
            angle=.17*math.sin(i*.33)
            tip=render_heart(10+11*arc,(.1,-.16,angle),x,y)
            stamp(canvas,tip,x+dx*4,y+dy*4,(.22+.76*arc)*strength)
            for n in range(4):
                r=randoms(last+n)
                u=4+((n*9+i*5)%39)
                w=r[8,0]*u*.29
                sx=x+dx*u+dy*w
                sy=y+dy*u-dx*w-u*u*.003
                stamp(canvas,sparkle(2.8+1.5*r[8,1],n+i*.13),sx,sy,(1-u/55)*strength)
    events=[]
    for b in live(i):
        ret=path(i,b,track,still)
        if ret is None:continue
        X,Y,s,angles,fade,z=ret
        if fade<.005 or X< -230 or X>W+230 or Y< -230 or Y>H+230:continue
        events.append((z,b,ret))
    for _,b,(X,Y,s,angles,fade,z) in sorted(events,reverse=True):
        a=i-b
        p1=path(i+.5,b,track,still)
        p0=path(max(b,i-.5),b,track,still)
        vx=(p1[0]-p0[0])*(2 if not a else 1)
        vy=(p1[1]-p0[1])*(2 if not a else 1)
        cm,fl=cam()
        h=render_heart(s*1.09,angles,X,Y,fl[i],b,a)
        h=blur(h,X,Y,vx,vy,.175)
        stamp(canvas,h,X,Y,fade)
        r=randoms(b)
        if a>=27:
            for j in range(7):
                dt=a-27
                th=6.283*j/7.+r[j,0]+.05*dt
                dist=(8.+dt*(4.+1.4*r[j,2]))
                px=X+dist*math.cos(th)
                py=Y+dist*math.sin(th)+.3*dt*dt
                shard=sparkle(max(1.,4.4-abs(3.-dt)),th)
                stamp(canvas,shard,px,py,.89)
        if 0<=a<7 and b>=0 and track[b,4]>.5:
            # A brief tapered ion trail, never anchored to an old muzzle position.
            bx,by,ux,uy,on,quality=track[i]
            if a<=2 and on>.5 and math.hypot(X-bx,Y-by)<116:
                for j in range(1,11):
                    f=j/11
                    rad=3+3*(1.-f)
                    stamp(canvas,sparkle(rad,1.1*f+i*.31),bx+(X-bx)*f,by+(Y-by)*f,(1.-a/3)*.68)
            for n,(fu,fv,fw,ft,fa,ff) in enumerate(r[22:39]):
                theta=math.atan2(track[b,3],track[b,2])+fu*1.14
                ux,uy=math.cos(theta),math.sin(theta)
                radius=(3+a*7.1)*(1+.65*fv)
                px=X+ux*radius;py=Y+uy*radius-2.*a
                chip=sparkle(2.9+.96*fw+.63*fa,fu*6+.27*a)
                chip[:,:,:3]=chip[:,:,3:]*(.51+.49*palette(b+5*(n%3),a))
                stamp(canvas,blur(chip,px,py,vx+ux*7,vy+uy*7,.29),px,py,(1-a/7)*fade*.94)
        if 4<a<26 and b%3!=0:
            d=smooth((a-4)/8.)
            tx=X+(33+1.45*a)*d*(1 if r[17,0]>.1 else -1)-vx
            ty=Y+.5*s+d*(14+1.15*a*r[22,0])
            satellite=render_heart(s*.34,(-angles[1],angles[0]*.6,angles[2]+.7),tx,ty,fl[i],b+10,a)
            stamp(canvas,blur(satellite,tx,ty,vx,vy,.2),tx,ty,fade*d*smooth((26-a)/8))
        for rx,ry,rs,rq,rt,rk in r[4:16]:
            age=a-(rt+1)*5
            if age<0:continue
            f=(.25+.55*(.5+.5*math.cos(6*rq+age*.41)))*fade*smooth(age/3)
            t=s*.22+max(age,1)*1.5
            px=X+rx*t-vx*(.5+rk*.48)
            py=Y+ry*t*.6+age*1.28-vy*(.5+rk*.48)
            ss=max(1.,s*(.033+.026*rs)+1.4)
            chip=sparkle(ss,.13*age+rq*3)
            chip[:,:,:3]=chip[:,:,3:]*(palette(b,a)*.73+.27)
            stamp(canvas,blur(chip,px,py,vx*.68,vy*.68,.16),px,py,f)
    # Luminous pink gas right at the aperture. Any visible contact is always measured in the plate.
    sx,sy,ux,uy,vis,conf=track[i]
    if vis and age0<=2:
        n=98
        Yf,Xf=np.mgrid[-n:n+1,-n:n+1].astype(F)
        u=Xf*ux+Yf*uy;w=Yf*ux-Xf*uy
        radial=Xf**2+Yf**2
        p=(.73+.27*globals()['events'][last,8])*(.65+.35*conf)*[1.,.50,.17][age0]
        hot=np.exp(-radial/64.)+.72*np.exp(-((u-9.)/14.)**2-(w/4.)**2)
        haze=.49*np.exp(-radial/1240.)+.13*np.exp(-radial/3620.)
        blade=.4*np.exp(-((Xf/56)**2+(Yf/1.63)**2))
        a=np.minimum(.997,(hot+haze+blade)*p)
        c=np.empty((2*n+1,2*n+1,4),F)
        c[:,:,3]=a;c[:,:,:3]=a[...,None]*np.array([.64,.091,1.],F)
        c[:,:,:3]+=np.minimum(1.,hot*1.23+.12*blade)[:,:,None]*a[:,:,None]*np.array([.35,.86,0.],F)
        stamp(canvas,c,sx,sy)
    # Screen-encoded translucent rose spill; keep the dark scene visible through the penumbra.
    glow=np.maximum(glow,canvas[:,:,3])
    mask=cv2.resize(glow,(W//4,H//4),interpolation=cv2.INTER_AREA)
    mid=cv2.GaussianBlur(mask,(0,0),3.1)
    broad=cv2.GaussianBlur(mask,(0,0),11)
    g=cv2.resize(mid*.42+broad*.56,(W,H),interpolation=cv2.INTER_LINEAR)
    g+=cv2.GaussianBlur(glow,(15,15),2.4)*.44
    g*=1-canvas[:,:,3]
    small=cv2.resize(canvas[:,:,:3],(W//4,H//4),interpolation=cv2.INTER_AREA)
    chroma=cv2.GaussianBlur(small,(0,0),5)
    chroma/=np.maximum(chroma.max(2,keepdims=True),.0001)
    chroma=cv2.resize(chroma,(W,H))
    canvas[:,:,:3]+=g[:,:,None]*(.82*chroma+.18*swatches[0])
    canvas[:,:,3]+=g
    # Straight alpha PNG
    a=canvas[:,:,3]
    canvas[:,:,:3]/=np.maximum(a[:,:,None],1.e-5)
    result=(np.minimum(canvas,1)*255+.5).astype(np.uint8)
    result[:,:,:3]*=(result[:,:,3:]!=0)
    return result

def illumination(i):
    # Field values are unitless soft strengths in 1080p coordinates.
    tr=tracking()
    x,y,dx,dy,v,c=tr[i]
    if c==0 and not v:
        x=590+285*math.cos(.060*(i-280)+.6)
        y=1270.
    pulse=.75+.25*math.cos(2*math.pi*i/5)
    ls=[]
    if np.isfinite(x+y) and c>0 and i<275:
        ls.extend([(x,y,82.,pulse*.97),(x,y,320.,pulse*.38)])
    for b in live(i):
        pt=path(i,b,tr)
        if pt is None:continue
        x,y,s,angles,a,z=pt
        if a<.01:continue
        ls.append((x,y,85+s*1.6,.29*a*min(1,s/72)))
    return ls
def apply_light(bgr,i,actor=False):
    '''Return a lit uint8 BGR image; apply before compositing the hearts.'''
    if bgr.dtype!=np.uint8 or bgr.ndim!=3 or bgr.shape[2]!=3:raise ValueError('Expected HxWx3 BGR uint8')
    field=np.zeros((H//8,W//8),F)
    for x,y,r,e in illumination(i):
        w=r*.125
        v=np.arange(0,H,8,dtype=F)[:,None]+3.5
        u=np.arange(0,W,8,dtype=F)[None,:]+3.5
        field+=e*np.exp(-((u-x)**2+(v-y)**2)/(128*w*w))
    M,Y=bgr.shape[:2]
    glow=cv2.resize(field,(Y,M),interpolation=cv2.INTER_LINEAR)
    # Soft filmic screen response. The brightest wet surfaces reflect the pink accent.
    diffuse=bgr[:,:,1].astype(F)*(1./255)
    base=.23 if actor else .044
    v=np.minimum(glow*base*(.50+1.15*np.sqrt(diffuse)),.45)
    out=np.empty_like(bgr)
    for j,t in enumerate((.44,.034,1.0)):
        a=bgr[:,:,j]
        out[:,:,j]=np.minimum(a+(255-a)*(v*t)+.5,255).astype(np.uint8)
    return out
def frame(i):
    out=ROOT/'rgba'/f'{i:04d}.png'
    if not cv2.imwrite(str(out),draw(i,tracking()),[cv2.IMWRITE_PNG_COMPRESSION,2]):raise IOError(out)
    return i
def demo():
    out=ROOT/'demo240.png'
    buf=draw(240,demo_track(),True)
    cv2.imwrite(str(out),buf)
    bg=np.array([31,18,7],F)
    a=buf[:,:,3:4].astype(F)/255
    comp=(a*buf[:,:,:3]+(1-a)*bg).astype(np.uint8)
    cv2.imwrite(str(ROOT/'demo240_review.png'),comp[280:,1070:])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--demo',action='store_true')
    p.add_argument('--render',action='store_true')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=360)
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    if args.demo:demo()
    if args.render:
        import concurrent.futures,time
        t=time.time()
        (ROOT/'rgba').mkdir(exist_ok=True)
        tracking()
        with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
            for i in pool.map(frame,range(args.start,args.end),chunksize=2):
                if i%10==9:print(f'{i+1}/{args.end}, {time.time()-t:.1f}s',flush=True)


