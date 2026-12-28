"""Actual recordings, matched breakdowns, final v11 plates. One shot at a time."""
from pathlib import Path
file=Path('BTS/finish6/shipCuts.py')
exec(compile(file.read_text(encoding='utf8').split("if sys.argv[1]=='1':encode")[0],str(file),'exec'),globals())

def slide(a,b,t):
    if t>=1: return b
    if t<=0: return a
    x=round(W*(.60*t+.40*sm(t)))
    q=a.copy();q[:,:x]=b[:,:x]
    q[:,x-2:x+1]=(230,239,234)
    return q

def linked():
    p=B/'parts/comfy/rec/comfy_take3.mp4'
    # The input, operation and both outputs stay inside the recorded ComfyUI canvas.
    yield from sample_count(keying(),66)
def trail():
    for i in np.rint(np.linspace(47,118,23)).astype(int):
        p=B/f'parts/sim/cap/{i:04d}.png'
        f=cv.imread(str(p));assert f.shape[:2]==(1061,1920)
        yield cv.resize(f[8:1052,32:1888],(W,H),interpolation=cv.INTER_CUBIC),str(p),int(i)

def third():
    yield 'ComfyUI graph - CorridorKey - alpha - keyed foreground',linked()
    # Track into the discharge from the same take. The shot in the simulation is 147.
    yield 'muzzle tracking + placed camera',track('T7',0,123,147)
    yield 'shot 147: muzzle vectors to heart paths',trail()
    yield 'matched scene',track('S2',-1,152,166)
    dn=B/'recordings/Jungle_Blender_capture_09_Depth_Normal_2.mp4'
    kl=B/'recordings/Jungle_Blender_capture_10_Key_light_2.mp4'
    yield 'depth and normals',sample(dn,4.19,9.62,19)
    yield 'geometry',sample(dn,19.35,21.16,10)
    m=plate(36)
    yield 'actor light into registered matte',align(sample(kl,3.56,11.85,24),m[0],10.5,81.7,1556.84,19,6)
    yield '36 set, relight and rope, contact and axolotl, fire and atmosphere',build(m,[(0,5),(5,6),(5,8),(5,8),(5,2),(5,1)])
    frames=list(track_cam());assert len(frames)==34
    yield 'ship and camera 288 to 315',frames
    n=tailplate()
    yield '315 lamp-lit ship, canyon, haze and foliage, actor, axolotl, foreground',build([frames[-1][0]]+n,[(0,0),(5,4),(5,5),(5,2),(5,5),(5,5),(5,1)])
    yield 'ship and flight resume',sample_count(roll(),31)

if __name__=='__main__':encode(third(),'polish3')
