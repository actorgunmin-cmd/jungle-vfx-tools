from refineThird import *
sys.path.insert(0,str(Path('QC/mix10').resolve()))
import angle2 as mx
def fixed(i=90):
    d=POV/'layers_A11/A'
    order=json.loads((d/'_order.json').read_text())
    def load(k):
        a=cv.imread(str(d/k/f'72/{i:04d}.png'),-1)
        assert a.shape==(H,W,3 if k.startswith('grain_') else 4) and a.dtype==np.uint16
        return a.astype('f')/65535
    layers={k:load(k) for k in order if not k.startswith('axolotl_')}
    grain=load('grain_add')[:,:,:3]-load('grain_sub')[:,:,:3]
    def composed(keys):
        b=np.zeros((H,W,3),'f') if keys else np.full((H,W,3),[.157,.131,.119],'f')
        for k,a in layers.items():
            if k in keys:b=b*(1-a[...,3:])+a[...,:3]
        if 'finish' in keys:b+=grain
        f=np.rint(b.clip(0,1)*65535).astype('u2')
        im=mx.reframe(f,mx.mtx(i),W,H)
        im=mx.creature(im,i,mx.mtx(i),W,H)
        return cv.convertScaleAbs(im,alpha=1/257)
    snapshots=[composed([])]
    keys=[]
    for group in [['bg','bg_light'],['ship','life_far','axolotl'],['rope','hands_gun'],['muzzle','gun_glow','muzzle_bloom','smoke'],['trail','hearts','hits'],['leaves_near','life_near','finish','fix']]:
        keys+=group
        snapshots.append(composed(keys))
    assert set(keys)==set(layers)
    ref=next(png(mx.D/'qhd',i,i))[0]
    err=cv.absdiff(snapshots[-1],ref).mean();print('frame 90 to master residual',err,flush=True);assert err<2.0
    snapshots[-1]=ref
    return snapshots
def resume():
    for i in range(91,100):
        v=next(png(mx.D/'qhd',i,i))
        for j in range(3):yield v
def pov():
    yield 'jungle rock, falls, canopy, vines and camera',sample_count(setview(),55)
    yield 'ship hull and sails',poses('shipPastel','clay',15)
    yield 'rigging to gunports',poses('shipPastel','wire',13)
    yield 'ship materials and practicals',poses('shipF2','mat',27,0,74)
    yield 'rifle orbit',poses('gunF2','clay',17)
    yield 'scope and bolt',poses('gunF2','wire',12)
    yield 'metal and reflections',poses('gunF2','mat',17,4,56)
    yield 'hands, rope and aim',sample(B/'recordings/Jungle_Blender_capture_09_POV_Hands_A_orbit.mp4',1.04,4.83,19)
    yield 'mesh contours',poses('look3','wire',12)
    yield 'face controls and expression',poses('look5','face',16)
    yield 'rigged launch and reach',poses('look5','move',12,0,5)
    m=fixed()
    yield 'practical lights to creature pass',align(lights(20),m[0],73,152,1090,12,6)
    yield '90 jungle and light, ship and butterfly, rope and gun, smoke and kick, heart tracers, foreground',build(m,[(0,8),(6,9),(6,10),(6,10),(5,7),(5,8),(5,7)])
    yield 'flight and recoil from the finished film',resume()
if __name__=='__main__':encode(pov(),'polish1c')
