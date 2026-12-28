"""Rapid-fire camera projection, using the measured bore and 3D heart renderer."""
from pressure import *
from pressure import blur as shutter
def triggers(ev):
    out={}
    # Main recoil beats keep their original leaf contacts. Smaller packets thread the space between.
    beats=list(np.flatnonzero(ev[:275,7]))
    for b,e in zip(beats,beats[1:]+[275]):
        out[int(b)]=1.
        if e-b>2:
            n=b+(2 if b%3 else 1)
            while n<e-1:
                out[int(n)]=.64+.17*math.sin(1.94*n)
                n+=1+(n%3!=0)
    return out
shots=triggers(events)
def pulse(i):
    if i>=275:return 0.
    return max(shots.get(i,0),.21*shots.get(i-1,0),.04*shots.get(i-2,0))
def projected(t,b):
    x,y,dx,dy,v,confidence=events[b,1:7]
    if not v or confidence<.25:return
    age=max(0.,t-b)
    j=randoms(b)
    # Short camera exposure catches the hot core after it clears the bore.
    main=shots[b]>.86
    vel=167.+29.*j[10,0] if main else 220.+32.*j[10,0]
    s=age+(.127 if main else .22)
    yaw=.36+.14*j[5,3]+.21*abs(dy)
    z=1.+s*yaw
    dist=vel*s/z
    side=(j[7,2]*.023*dist+.58*s*s)
    ux=x+dx*dist-dy*side;uy=y+dy*dist+dx*side
    mats,focal=cam()
    uv=sample(mats,t)@np.linalg.inv(mats[b])@np.array([ux,uy,1.])
    u,v=uv[:2]/uv[2]
    size=((104 if main else 69)+7*j[9,2])*(1.-.72*math.exp(-s*5.6))/z
    return float(u),float(v),float(size),float(z)
def stroke(dst,x,y,u,v,r,color,p):
    if max(x,u)<-20 or min(x,u)>W+20 or max(y,v)<-20 or min(y,v)>H+20:return
    if not p>0:return
    size=int(2.7*r+4)
    x0=max(0,int(min(x,u))-size);x1=min(W,int(max(x,u))+size)
    y0=max(0,int(min(y,v))-size);y1=min(H,int(max(y,v))+size)
    if x1<=x0 or y1<=y0:return
    a=np.arange(x0,x1,dtype=F)[None,:]-x;b=np.arange(y0,y1,dtype=F)[:,None]-y
    dx,dy=u-x,v-y
    t=np.clip((a*dx+b*dy)/max(.01,dx*dx+dy*dy),0,1)
    d2=(a-t*dx)**2+(b-t*dy)**2
    m=np.exp(-d2/(r*r*(.33+t*.67)))*p*(.19+.81*t)
    patch=dst[y0:y1,x0:x1]
    patch[:]=patch*(1-m[...,None])+m[...,None]*np.array([*color,1],F)
def draw(i,track=None):
    dst=np.zeros((H,W,4),F)
    for b in range(max(0,i-8),i+1):
        if b not in shots:continue
        hit=projected(i,b)
        if hit is None:continue
        x,y,size,z=hit
        if x< -120 or x>W+120 or y< -120 or y>H+120:continue
        t=i-b
        r=randoms(b)
        prev=projected(max(i-.33,b),b)
        dx,dy=events[b,3:5]
        if t==0:px,py=events[b,1:3]
        else:px,py=prev[:2]
        vx,vy=(x-px)*3.,(y-py)*3.
        hue=swatches[(b*3+b//3)%8].copy()
        if t==0:hue=hue*.45+swatches[0]*.55
        if t>0:
            for j in range(3):
                length=.54+j*.24
                sx=x-vx*length;sy=y-vy*length
                stroke(dst,sx,sy,x,y,(.17-.053*j)*size,hue,[.14,.23,.52][j])
        for j in range(6):
            lag=(.18+.28*j)*max(7.,np.hypot(vx,vy)*.47)
            ox=x-dx*lag+dy*r[j,3]*size*.55
            oy=y-dy*lag-dx*r[j,3]*size*.55
            stroke(dst,ox-vx*.11,oy-vy*.11,ox,oy,max(.8,size*.025),hue,.68)
        spin=angles3(b,t*1.67,(0.,0.,.22*r[1,3]+.21*t*r[0,2]))
        p=render_heart(size,spin,x,y,3744,b,t*2.)
        p=shutter(p,x,y,vx,vy,.094 if t else .13)
        stamp(dst,p,x,y,.99)
    x,y,dx,dy,vis,c=events[i,1:7];k=pulse(i)
    if vis and k>0:
        r=randoms(i)
        length=54.+22.*r[1,0]
        for rad,amount,clr in [(53.,.29,(.48,.035,1.)),(24.,.62,(.57,.063,1.)),(8.,.97,(.96,.72,1.))]:
            stroke(dst,x+dx*length,y+dy*length,x,y,rad,clr,k*amount)
        for j in range(14):
            a=math.atan2(dy,dx)+.64*r[j,2]
            e,f=math.cos(a),math.sin(a);d=length*(1.+.88*r[j,4])
            stroke(dst,x+.61*d*e,y+.61*d*f,x+d*e,y+d*f,.9+1.1*abs(r[j,1]),[.84,.38,1],.83*k)
        stroke(dst,x-86,y,x,y,1.8,[.83,.34,1.],.63*k)
        stroke(dst,x+86,y,x,y,1.8,[.83,.34,1.],.63*k)
    if not dst[:,:,3].any():return np.zeros((H,W,4),np.uint8)
    low=cv2.resize(dst[:,:,:3],(480,270),interpolation=cv2.INTER_AREA)
    aura=cv2.resize(.57*cv2.GaussianBlur(low,(0,0),2.4)+.31*cv2.GaussianBlur(low,(0,0),9.),(W,H))
    a=dst[:,:,3:]
    opacity=a+(1.-a)*np.clip(aura.max(2,keepdims=True),0,1)
    straight=(dst[:,:,:3]+aura*(1.-.74*a))/np.maximum(.001,opacity)
    return (np.clip(np.dstack((straight,opacity)),0,1)*255.+.5).astype(np.uint8)
