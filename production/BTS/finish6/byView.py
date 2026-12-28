"""BTS final editorial. Each segment closes on one locked hero plate.
Re-build from the archived film layers in their own stacking order. No graphic overlays.
"""
import runpy
globals().update({k:v for k,v in runpy.run_path('BTS/finish6/two.py',run_name='assets').items() if not k.startswith('__')})
P=Path('AE/third');POV=Path('AE/early/axo5')
def sm(x):x=max(0,min(x,1));return x*x*(3-2*x)
def mix(a,b,t):return cv.addWeighted(a,1-t,b,t,0)
def to8(a):return np.rint(np.clip(a,0,1)*255).astype('u1')
def plate(i):
    if i==36:
        od=json.loads((P/'v4_layers/_order.json').read_text())
        j=od.index('axolotl');od[j:j+1]=['contact','axolotl','contact_toe']
        def src(k):
            if k=='actor':return P/'actorlight10/actor/0/0036.png'
            if k in ('actor_shadow','axolotl'):return P/f'v5b/v6/{k}/0036.png'
            return next(P/d/k/'0/0036.png' for d in ('v5b/ov_layers','v4f_layers','v4r_layers','v4_layers') if (P/d/k/'0/0036.png').exists())
    else:
        a=POV/'layers_A11/A'
        od=json.loads((a/'_order.json').read_text())
        def src(k,folder=a):return folder/k/f'72/{i:04d}.png'
    def rd(k):
        f=cv.imread(str(src(k)),-1)
        assert f.dtype==np.uint16
        return f.astype('f')*(1/65535)
    ls={k:rd(k) for k in od}
    def blend(indices,neutral=0,pick=None,grain=False):
        image=np.full((H,W,3),neutral,'f')
        for k in od:
            if k not in indices:continue
            f=pick if k=='actor' and pick is not None else ls[k]
            image=image*(1-f[...,3:])+f[...,:3]
        if grain:image+=rd('grain_add')[...,:3]-rd('grain_sub')[...,:3]
        return to8(image)
    if i==36:
        fg=cv.imread('AE/third/ck/0036.png',-1).astype('f')/65535
        fg[...,:3]*=fg[...,3:]
        a=['actor'];bg=od[:od.index('actor')];world=bg+['actor','rope']
        key=world+['actor_shadow','actor_bounce','beam_near','ride']
        creature=key+['contact','axolotl','contact_toe']
        firing=creature+['muzzle','actor_muzzle','hearts','wish','crown']
        I=[blend(a,.132,pick=fg),blend(world,pick=fg),blend(key),blend(creature),blend(firing),blend(od,grain=True)]
        rgb=next(png(P/'v5b/v9/qhd',36,36))[0]
    else:
        a=['axolotl_pov'];bg=a+['bg','bg_light']
        boat=bg+['ship','life_far','axolotl']
        gun=boat+['rope','hands_gun','axolotl_shadow']
        fire=gun+['hits','smoke','muzzle','hearts','trail','gun_glow','muzzle_bloom']
        I=[blend(a,.145),blend(bg),blend(boat),blend(gun),blend(fire),blend(od,grain=True)]
        rgb=next(png(POV/'A11_qhd',i,i))[0]
    print('layer to film delta',i,np.mean(cv.absdiff(I[-1],rgb)),flush=True)
    I[-1]=rgb
    return I
def build(images,steps):
    # One frame stays locked. Each new layer group rolls in under or over it.
    prev=images[0]
    for ix,(a,(mixframes,hold)) in enumerate(zip(images,steps)):
        for k in range(mixframes):yield mix(prev,a,sm((k+1)/mixframes)),'passes',ix
        for k in range(hold):yield a,'passes',ix
        prev=a
def crop(f,x,y,w):
    z=W/w
    return cv.warpAffine(f,np.float32([[z,0,-x*z],[0,z,-y*z]]),(W,H),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
def align(src,dest,x,y,w,span=18,blend=8):
    # End the move before blending; use a settled, co-registered frame.
    for j,(a,p,t) in enumerate(src):
        u=sm((j-6)/(2*span-blend-7))
        if u>0:a=crop(a,u*x,u*y,W+(w-W)*u)
        yield a,p,t
    for k in range(blend):
        yield mix(a,dest,sm((k+1)/blend)),p,t
def graded_tracking():
    yield from track('T7',0,123,149)
    yield from track('S2',-1,150,178)
def keying():
    p=B/'parts/comfy/rec/comfy_take3.mp4'
    # Keep the recorded pans between the running keyer, alpha and RGB nodes.
    for i,(f,src,t) in enumerate(sample(p,2.72,6.95,30)):
        u=sm((i-15)/14)
        if u>0:f=crop(f,803*u,175*u,1920-1353*u)
        yield f,src,t
    lt=[(15,26.8,46.42),(18,65.65,70.57),(10,70.67,77.28),(12,77.4,79.84),(11,80.05,84.9)]
    for n,a,b in lt:yield from sample(p,a,b,n)
def first():
    I=plate(36)
    yield 'ComfyUI CorridorKey alpha and foreground',keying() # 96
    yield 'tracked plate to matched forest',graded_tracking() # 56
    dn=B/'recordings/Jungle_Blender_capture_09_Depth_Normal_2.mp4'
    kl=B/'recordings/Jungle_Blender_capture_10_Key_light_2.mp4'
    yield 'depth and normal',sample(dn,4.19,9.62,32)
    yield 'surface',sample(dn,19.35,21.16,16)
    yield 'area light to locked foreground',align(sample(kl,3.56,11.85,36),I[0],10.5,81.7,1556.84,22,8)
    # 244 + 81 + 35. The locked result is f36. The first new frame is f37.
    yield '36 foreground + forest + lighting + contact + FX',build(I,[(0,6),(11,5),(12,6),(10,6),(8,4),(8,5)])
    yield '36 rolls into 37',png(P/'v5b/v9/qhd',37,71)
def setview():
    p=B/'parts/layout/work/cap2.mp4'
    yield from sample(p,1.025,5.505,30)
    yield from sample(p,6.15,7.59,12)
    arr=[i for i,_,_ in seq(p,[12.6,16.5,20.8])]
    yield from build(arr,[(0,10),(5,6),(5,6)])
def second():
    I=plate(86)
    yield 'layout and depth planes',setview() # 74
    yield 'gun solid',poses('gunF2','clay',20)
    yield 'gun wire',poses('gunF2','wire',17)
    yield 'gun surface',poses('gunF2','mat',25,9,61)
    yield 'first person grip and aim',sample(B/'recordings/Jungle_Blender_capture_09_POV_Hands_A_orbit.mp4',.97,4.86,27) # 163
    yield 'creature solid',window(clay()) # 190
    yield 'creature topology',poses('look3','wire',12)
    yield 'pose controls',poses('look3','bone',12)
    yield 'scene lights',align(lights(30),I[0],73,152,1090,16,2)
    # 246 + 88 + 26. Hold on f86 as the layer stack resolves.
    yield '86 axolotl + water + ship + gun + contact + hearts',build(I,[(0,6),(11,6),(11,6),(11,6),(10,6),(9,6)])
    def play():
        for j in range(87,100):
            d=POV/'A11_qhd'
            if not (d/f'{j:04d}.png').exists():d=POV/'A11/A'
            v=next(png(d,j,j));yield v;yield v
    yield '86 rolls into 87',play()
if __name__=='__main__':
    encode(first() if sys.argv[1]=='1' else second(),sys.argv[2])
