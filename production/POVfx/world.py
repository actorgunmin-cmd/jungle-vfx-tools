"""Magic launcher passes, rear scene then front lens. Both normal straight alpha PNGs."""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
sys.dont_write_bytecode=True
from litter import *
sys.path.insert(0,str(D.parent/'HeartFX'))
import ballistics as hf
cv.setNumThreads(1)
def saucer(dst,x,y,r,opacity,color=(.53,.07,1.),squeeze=1.):
    if r<=0 or opacity<.003:return
    x0=max(0,int(x-3.2*r));x1=min(W,int(x+3.2*r+2))
    y0=max(0,int(y-3.2*r*squeeze));y1=min(H,int(y+3.2*r*squeeze+2))
    if x1<=x0 or y1<=y0:return
    xx=(np.arange(x0,x1,dtype=f32)-float(x))/float(r)
    yy=(np.arange(y0,y1,dtype=f32)-float(y))/float(r*squeeze)
    a=(np.exp(-.5*np.square(xx[None,:]))*np.exp(-.5*np.square(yy[:,None]))*float(opacity))[:,:,None]
    patch=dst[y0:y1,x0:x1]
    patch*=1.-a
    patch+=np.array([*color,1.],f32)*a
def halo(dst,x,y,r,power=1.):
    saucer(dst,x,y,1.1*r,.105*power,(.62,.035,1.))
    saucer(dst,x,y,.55*r,.31*power,(.57,.035,1.))
    saucer(dst,x,y,.31*r,.46*power,(.71,.17,1.))
def point(dst,x,y,r,theta,vx,vy,a):
    if a<.009 or x<-32 or x>W+32 or y<-32 or y>H+32:return
    item=hf.sparkle(max(r,1.35),theta)
    blurred=hf.blur(item,x,y,vx,vy,.20)
    hf.stamp(dst,blurred,x,y,a*min(1.,r/1.4))
    if r>2:saucer(dst,x,y,r*1.45,.26*a,(.73,.09,.99))
def plume(dst,i):
    # The pressure front grows in a plane orthogonal to the firing vector, then breaks up.
    b=i-i%5;age=i-b;start=first(b)
    u=direction[start]; p=pos[start]
    a=unit(np.cross(u,[0,1,0]));d=unit(np.cross(u,a))
    theta=np.linspace(0,2*np.pi,281)[:,None]
    for j in range(2):
        radius=(.047+age*.068-.005*age**2)*(1.+.072*j)
        rr=radius*(1.+.033*np.cos(theta*7+.32*b+j*.3)+.009*np.sin(theta*17.+b))
        v=(a*np.cos(theta)+d*np.sin(theta))
        rim=p+u*(.045+.105*age+j*.013)+rr*v
        uv=project(rim)
        tint=(.79,.42,1.,1.) if not j else (.99,.78,.89,1.)
        gain=(.73,.40,.225,.111,.041)[age]*(1 if not j else .58)
        lo=np.floor(uv.min(0)-22).astype(int);hi=np.ceil(uv.max(0)+22).astype(int);ww,hh=hi-lo
        layer=np.zeros((hh,ww,4),f32)
        contour=np.rint(uv-lo).astype(np.int32)
        for k in range(len(uv)-1):
            angle=theta[k,0]
            val=gain*(.13+.86*(.46+.27*math.cos(angle*3+b)+.27*math.cos(angle*13.+b*17+age*.8))**2)
            cv.line(layer,tuple(contour[k]),tuple(contour[k+1]),tuple(vv*val for vv in tint),2 if j==0 else 1)
        layer=cv.GaussianBlur(layer,(0,0),1.+.38*age)
        hf.stamp(dst,layer,*((hi+lo)*.5))
    # pressure-entrained tiny sparks with drag
    rnd=np.random.default_rng(34000+b)
    for j in range(42):
        angle=j*2.4+rnd.uniform(-.3,.3)
        v=(a*math.cos(angle)+d*math.sin(angle))*rnd.uniform(.026,.12)+u*rnd.uniform(-.056,.17)
        a0=rnd.uniform(.1,1.)
        life=rnd.uniform(2.4,5.4)
        t=age+a0
        if t>life:continue
        r=p+v*(1-math.exp(-.25*t))/.25
        x,y=project(r)
        vx,vy=project(r+v*.1*math.exp(-.25*t))-project(r)
        point(dst,x,y,rnd.uniform(1.8,6.5)*F/(1493*r[2]),angle+t,8*vx,8*vy,.99*(1-t/life)**.73)
def trails(dst,i,b,size,f):
    t=i-b
    if not t:return
    rnd=np.random.default_rng(401+b)
    for n in range(22):
        lag=(n+.4)*.124
        if lag>=t:continue
        angle=n*2.4+rnd.uniform(-.18,.18)
        r=rnd.uniform(.035,.082)*(.91+.48*lag)
        v=np.array([math.cos(angle)*r,math.sin(angle)*r,0])
        center=trajectory(i-lag,b)+v
        xy=project(center)
        velocity=(project(trajectory(i-lag+.08,b)+v)-xy)/.08
        phase=angle+.15*i
        rad=rnd.uniform(.0026,.0087)*F/center[2]
        opacity=(1.-lag/2.8)**.84*(.51+.47*math.cos(phase)**2)*f
        point(dst,*xy,rad,phase,*velocity,opacity)
def pop(front,i):
    if not 275<=i<=282:return
    t=i-275
    p=local(trajectory(275,270),i,275)
    rnd=np.random.default_rng(9511)
    for j in range(68):
        theta=j*2.4+rnd.uniform(-.33,.25)
        v=np.array([math.cos(theta),math.sin(theta),rnd.uniform(-.7,.67)])*rnd.uniform(.035,.156)
        life=rnd.uniform(3.5,8.)
        if t>=life:continue
        start=p+.043*unit(v)
        q=start+v*(1-math.exp(-.35*(t+.22)))/.35+[0,.003*t*t,0]
        x,y=project(q)
        vx,vy=(project(q+.1*(v*math.exp(-.35*(t+.22))+[0,.006*t,0]))-[x,y])/.1
        point(front,x,y,rnd.uniform(.0055,.021)*F/q[2],theta+t*.4,vx,vy,(1-t/life)**.74)
    x,y=project(p)
    amp=math.exp(-t*.68)
    saucer(front,x,y,77,.33*amp)
    saucer(front,x,y,134,.57*amp,(.87,.48,1.),.025)
    saucer(front,x,y,16,.90*amp,(1.,.96,1.))
def flash(front,i):
    x,y=MUZ[i,:2]
    age=i%5
    strength=[1.,.63,.35,.16,.25][age]
    saucer(front,x,y,150,.154*strength,(.65,.16,1.))
    saucer(front,x,y,66,.263*strength,(.70,.085,1.))
    saucer(front,x,y,31,.51*strength,(.68,.14,1.))
    saucer(front,x,y,14,.82*strength,(.89,.54,1.))
    saucer(front,x,y,8,.94*strength,(.97,.93,1.))
    saucer(front,x,y,140,.43*strength**2,(.66,.22,1.),.020)
    saucer(front,x,y,71,.69*strength**2,(.94,.75,1.),.018)
    if age==0:
        saucer(front,x,y,4,.6,(.79,.53,1.),14.)
        saucer(front,x,y,23,.77,(.94,.57,1.))
        saucer(front,x,y,16,.97,(1.,.98,1.))
def encode(canvas,where):
    a=canvas[:,:,3:4]
    canvas[:,:,:3]/=np.maximum(a,1.e-6)
    canvas[a[:,:,0]<.5/255.]=0
    img=(np.clip(canvas,0,1)*255+.5).astype('uint8')
    tmp=where.with_suffix('.tmp.png')
    assert cv.imwrite(str(tmp),img,[cv.IMWRITE_PNG_COMPRESSION,3])
    os.replace(tmp,where)
def draw(i):
    k,xy,xyz,size,vel,alpha,age=active(i)
    back=np.zeros((H,W,4),f32)
    front=np.zeros_like(back)
    for j in np.argsort(-xyz[:,2]):
        index=k[j]; z=xyz[j,2]
        layer=front if z<.97 else back
        if data[index,14]<2:
            info=leaf_patch(i,index,xyz[j],xy[j],size[j],age[j])
            if info is None:continue
            patch,org=blur_patch(info[0],info[1],vel[j],z)
            over(layer,patch,org,alpha[j])
        else:particle(layer,index,xy[j],z,size[j],vel[j],alpha[j],age[j],i)
    back*=1./255.;front*=1./255.
    if i<275:plume(back,i)
    for b,(x,y),z,(vx,vy),s,angles,fade in hearts(i):
        if fade<.005 or x< -s or y< -s or x>W+s or y>H+s:continue
        s*=hf.width3(b,i-b)
        angles=hf.angles3(b,i-b,angles)
        col=hf.palette(b,i-b)
        saucer(back,x,y,.75*s,.24*fade,col)
        saucer(back,x,y,.36*s,.48*fade,col)
        trails(back,i,b,s,fade)
        patch=hf.render_heart(float(s)*1.09,angles,x,y,lens=F,born=b,age=i-b)
        patch=hf.blur(patch,x,y,vx,vy,shutter=.064)
        hf.stamp(back,patch,x,y,fade)
        saucer(back,x-.1*s,y-.19*s,.16*s,.088*fade,(.94,.61,1.))
    if i<275:flash(front,i)
    pop(front,i)
    encode(back,D.parent/'AE/worldfire'/f'{i:04d}.png')
    encode(front,D.parent/'AE/worldflash'/f'{i:04d}.png')
    return i
if __name__=='__main__':
    start=time.perf_counter()
    frames=list(map(int,sys.argv[1:])) if len(sys.argv)>1 else ids
    with ThreadPoolExecutor(3) as pool:
        for i in pool.map(draw,frames):print(i,round(time.perf_counter()-start,1),flush=True)


