import runpy
globals().update({k:v for k,v in runpy.run_path('BTS/finish6/edit.py',run_name='basecut').items() if not k.startswith('__')})
sys.path.insert(0,str((A/'../').resolve()))
from pick import marks
import av,io
def salvage(k):
    pa=Path('BTS/parts/model/work/axo/rec')
    with av.open(str(pa/'look3.mp4')) as c:x=c.streams.video[0].codec_context.extradata
    start=b'\0\0\0\1'
    w=int.from_bytes(x[6:8],'big');h=8+w
    res=[start+x[8:h],start+x[h+3:h+3+int.from_bytes(x[h+1:h+3],'big')]]
    b=(pa/(k+'.mp4')).read_bytes();p=b.index(b'mdat')+4
    while p+4<=len(b):
        n=int.from_bytes(b[p:p+4],'big')
        p+=4
        if n==0 or p+n>len(b):break
        res.append(start+b[p:p+n]);p+=n
    with av.open(io.BytesIO(b''.join(res)),format='h264') as c:
        c.streams.video[0].codec_context.thread_count=2
        for i,v in enumerate(c.decode(video=0)):
            assert v.width==1920 and v.height==1142 and not v.is_corrupt
            yield i,v

def window(it):
    for im,src,f in it:
        assert im.shape[:2]==(1142,1920)
        yield im[35:1115],src,f
def poses(k,g,n,begin=0,end=-1):
    ls=marks(k)[0][g];p=ls[begin:end+1 if end>=0 else None]
    assert all(j for i,j in p)
    yield from window(seq(A/f'{k}.mp4',[p[j][0]/30 for j in np.rint(np.linspace(0,len(p)-1,n)).astype(int)]))
def forest(a,b,ship):
    L=Path('AE/early/match1_layers/A')
    for i in range(a,b+1):
        def rd(n):return cv.imread(str(L/f'{n}/72/{i:04d}.png'),-1).astype('f4')/65535
        im=rd('bg')[...,:3]
        if ship:
            for n in ('bg_light','ship'):
                q=rd(n);im=im*(1-q[...,3:])+q[...,:3]*q[...,3:]
        yield np.rint(np.clip(im,0,1)*255).astype('u1'),str(L)+('/bg+light+ship' if ship else '/bg'),i
def clay():
    # Read only complete NALs from the stopped recording, using matching encoder headers.
    # Each position shown is a real Blender viewport. Use settled views, skip all waits.
    q=[71,75,82,86,90,95,99,104,107,111,116,120,123,127,131,135,138,142,145,148,153,156,160,162,166,170,174,179,183,185,189,193,196,199,203,207,210,214,218,222,226,230,233,238,243,247,251,254,258,263,266,270,275]
    keep=set([65]+q[1::2])
    for i,v in salvage('axoA1'):
        if i in keep:yield rgb(v),str(A/'axoA1.mp4'),i/30
def sim():
    for i in range(48,112,2):
        p=B/f'parts/sim/cap/{i:04d}.png'
        f=cv.imread(str(p));assert f.shape[:2]==(1061,1920)
        yield cv.resize(f[:,32:1888][8:1052],(W,H),interpolation=cv.INTER_CUBIC),str(p),i
def lights(n):
    p=B/'parts/creature_light/work/rec'
    m=json.loads((p/'log/w3.marks.json').read_text())['marks']
    t=[j[1] for j in json.loads((p/'log/w3.shots.json').read_text())]
    times=[]
    for i in np.linspace(0,len(m)-1,n).round().astype(int):
        a,e=m[i][2:4];j=bisect.bisect_right(t,e-.009)-1;assert t[j]>a
        times.append(j/30)
    yield from seq(p/'w3.mp4',times)
def last():
    # half speed for an unobstructed look at the actual 1P landing and subsequent release
    for v in png(Path('AE/early/axo5/A11_qhd'),77,94):
        yield v;yield v
def two():
    cap=B/'parts/layout/work/cap2.mp4'
    yield 'forest orbit',sample(cap,1.025,5.505,32)
    yield 'camera',sample(cap,6.15,7.94,14)
    yield 'waterfall',sample(cap,11.17,13.25,12)
    yield 'canopy',sample(cap,15.11,17.48,12)
    yield 'trunks',sample(cap,19.06,21.24,12)
    yield 'forest render',forest(72,83,False)
    yield 'ship and lights',forest(84,97,True)
    yield 'gun form',poses('gunF2','clay',24)
    yield 'gun mesh',poses('gunF2','wire',20)
    yield 'gun materials',poses('gunF2','mat',28,9,61)
    yield 'muzzle simulation',sim()
    yield 'muzzle composite',png(Path('AE/third/v5b/v6/qhd'),147,166)
    yield 'axolotl form',window(clay())
    yield 'axolotl topology',poses('look3','wire',12)
    yield 'pose controls',poses('look3','bone',17)
    yield 'backlights and muzzle light',lights(36)
    yield 'pov finish',last()
if __name__=='__main__':encode(two(),sys.argv[1])
