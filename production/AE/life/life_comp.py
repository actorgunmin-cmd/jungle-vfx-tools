"""Reference for the compositor: read the layers and drive their light with every shot.
from life_comp import layer, flash_gain, over, ORDER"""
import csv,numpy as np
P='E:/GreenScreen_3D/AE/life/plates/';CSV='E:/GreenScreen_3D/AE/early/flash_events.csv'
ORDER=dict(behind=['hazeB','hazeF','flyB','seedF','dustF','hazeM'],front=['hazeN','seedN','flyF','dustN','flyL'])   # the actor (or hands and gun) goes between the two
VIEW={'T':'3P','A':'POV_A','B':'POV_B'};_s={}
def BEAT(who):
    """the table holds a shot every one or two frames; only the main beat (every fourth or fifth frame) pulses fully, or the light would flicker"""
    if who=='T':return {int(r['i']) for r in csv.DictReader(open('E:/GreenScreen_3D/AE/events.csv')) if r['shot']=='1'}
    return set(range(75 if who=='A' else 260,300,5))
def fill(d,a):
    """dist is empty (0) on uncovered pixels; soft edges next to them would count as touching the muzzle and sparkle. Carry the nearest animal's value outwards"""
    import cv2 as cv
    m=((a>.004)&(d>1e-3)).astype('f4');o=np.where(m>0,d,0).astype('f4')
    for s in(1.5,4.,10.):
        w=cv.GaussianBlur(m,(0,0),s);v=cv.GaussianBlur(o*1.,(0,0),s)/np.maximum(w,1e-6);n=(m<=0)&(w>1e-3);o=np.where(n,v,o).astype('f4');m=np.where(n,1,m).astype('f4')
    return np.where(m>0,o,60.).astype('f4')
def layer(who,name,i):
    q=np.load(f'{P}{who}/{name}/npz/{name}_{i:04d}.npz');q={k:np.nan_to_num(q[k].astype('f4')) for k in q}
    if 'dist' in q:q['dist']=fill(q['dist'],q['rgba'][...,3])
    return q
over=lambda a,b:a[...,:3]+b*(1-np.clip(a[...,3:],0,1))
def shots(who):
    if who not in _s:S=sorted({int(r['shot']) for r in csv.DictReader(open(CSV,encoding='utf-8-sig')) if r['view']==VIEW[who] and r['kind']=='flash' and r['frame']==r['shot']});B=BEAT(who);_s[who]=[(b,1. if b in B else .22) for b in S]
    return _s[who]
def flash_gain(who,i,dist,strength=2.4):
    """extra glow, 0..strength. dist = distance from the muzzle: near animals answer first, the wave runs back at about one unit a frame and dies away"""
    e=np.zeros_like(dist,'f4')
    for b,k in shots(who):
        if not -1<i-b<30:continue
        q=i-b-dist/.95;a=np.clip(q+.6,0,1);e+=k/(1+(dist/3.4)**1.35)*a*a*(3-2*a)*np.exp(-np.maximum(q-.4,0)/2.1)*2.3
    return strength*(1-np.exp(-e))
def lit(who,name,i,strength=2.4):
    """layer with the shot light added"""
    q=layer(who,name,i);c=q['rgba'].copy()
    if 'glow' in q:c[...,:3]+=q['glow']*flash_gain(who,i,q['dist'],strength)[...,None]
    return c
