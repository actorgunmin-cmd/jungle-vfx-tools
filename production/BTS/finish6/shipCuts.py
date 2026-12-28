"""Two 15 second breakdowns: the set and ship model, then the ship camera and finish. Read actual source footage and pass stack."""
from pathlib import Path
src2=Path('BTS/finish6/pastelSlide.py')
exec(compile(src2.read_text(encoding='utf8').split('encode(second()')[0],str(src2),'exec'),globals())
def sample_count(frames,n):
    out=list(frames);assert len(out)>=n
    for k in np.rint(np.linspace(0,len(out)-1,n)).astype(int):yield out[k]
def all1():
    I=plate(86)
    yield 'camera through set and jungle assembly',sample_count(setview(),61)
    for name in ('shipPastel','shipF2'):
        z=json.loads((A/f'log/{name}.json').read_text());assert z['source_sha1_before']==z['source_sha1_after'] and not z['hit_limit'] and not z['encode_error']
    yield 'ship model',poses('shipPastel','clay',15)
    yield 'deck wireframe',poses('shipPastel','wire',12)
    yield 'planks / fittings / sails / lanterns',poses('shipF2','mat',29,0,71)
    yield 'gun object shading',poses('gunF2','clay',16)
    yield 'gun wire',poses('gunF2','wire',13)
    yield 'gun surfacing',poses('gunF2','mat',21,9,61)
    yield 'hands and aim',sample(B/'recordings/Jungle_Blender_capture_09_POV_Hands_A_orbit.mp4',1.04,4.83,20)
    yield 'axolotl mesh',sample_count(window(clay()),19)
    yield 'topology',poses('look3','wire',10)
    yield 'rig',poses('look3','bone',10)
    yield 'light',align(lights(18),I[0],73,152,1090,12,6)
    yield '86 forest / ship / gun / trails / insects',build(I,[(0,6),(6,10),(6,10),(6,10),(6,9),(6,9)])
    for j in range(87,100):
        v=next(png(POV/'A11_qhd',j,j));yield 'roll into motion',(v,v)
def tailplate(i=315):
    od=json.loads((P/'v4_layers/_order.json').read_text())
    j=od.index('axolotl');od[j:j+1]=['contact','axolotl','contact_toe']
    def src(k):
        if k=='actor':return P/f'actorlight10/actor/288/{i:04d}.png'
        p=P/f'v5b/v6/{k}/{i:04d}.png'
        if p.exists():return p
        return next(P/d/k/f'288/{i:04d}.png' for d in ('v5b/ov_layers','v4f_layers','v4r_layers','v4_layers') if (P/d/k/f'288/{i:04d}.png').exists())
    def rd(k):
        f=cv.imread(str(src(k)),-1);assert f.dtype==np.uint16
        return f.astype('f')*(1/65535)
    img=np.zeros((1080,1920,3),'f');ls=[]
    for k in od:
        v=rd(k)
        if k=='ship':ls.append(to8(np.float32([.151,.131,.136])*(1-v[...,3:])+v[...,:3]))
        img*=1-v[...,3:];img+=v[...,:3]
        if k in ['ship','leaves_back','ride','wish']:ls.append(to8(img))
    img+=rd('grain_add')[:,:,:3]-rd('grain_sub')[:,:,:3]
    ref=next(png(P/'v5b/v9/qhd',i,i))[0]
    err=cv.absdiff(ref,to8(img)).mean();print('closing frame',i,'residual',err,flush=True);assert err<2
    ls.append(ref);assert len(ls)==6
    return ls
def track_cam():
    s=Path('BTS/recordings/log/thirdShipTrack')
    info=json.loads(s.with_suffix('.json').read_text())
    assert info['source_sha1_before']==info['source_sha1_after'] and not info['hit_limit'] and not info['encode_error']
    ev=dict((int(v),float(t)) for t,v in re.findall(r'EV ([.0-9]+) pos_(\d+)',s.with_suffix('.log').read_text()))
    # End of each redraw interval, before the next animation key is advanced.
    gen=seq('BTS/finish6/thirdShipTrack.mp4',[ev[i]-.036 for i in range(288,316)])
    for j,(b,p,ts) in enumerate(gen):
        u=sm((j-13)/14)
        if u>0:b=crop(b,98*u,130*u,1920-538*u)
        yield b,p,ts
    for z in range(6):yield b,p,ts
def roll():
    for i in range(316,360):
        d=P/'v5b/v9/qhd'
        if not (d/f'{i:04d}.png').is_file():d=P/'v5b/v9/3p'
        yield from png(d,i,i)
def all3():
    yield 'CorridorKey / matte / foreground',sample_count(keying(),80)
    yield 'matchmove',sample_count(graded_tracking(),44)
    dn=B/'recordings/Jungle_Blender_capture_09_Depth_Normal_2.mp4'
    kl=B/'recordings/Jungle_Blender_capture_10_Key_light_2.mp4'
    yield 'depth and normals',sample(dn,4.19,9.62,26)
    yield 'geometry',sample(dn,19.35,21.16,13)
    yield 'actor relight',align(sample(kl,3.56,11.85,32),plate(36)[0],10.5,81.7,1556.84,19,6)
    t=track_cam();frames=list(t);assert len(frames)==34
    yield 'pirate ship / original main camera / film 288-315',frames
    m=tailplate()
    yield '315 ship lighting, canyon, atmosphere, actor, axolotl, foreground',build([frames[-1][0]]+m,[(0,0),(6,6),(6,8),(6,7),(6,8),(6,8),(6,8)])
    yield '315 to 316',roll()
if sys.argv[1]=='1':encode(all1(),'ship1')
else:encode(all3(),'ship3')
