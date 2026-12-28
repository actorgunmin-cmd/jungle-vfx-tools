"""axo_light.csv : the creature as a moving light source, per frame"""
import numpy as np,csv,importlib,os,sys,types,re
src=open('cinema.py',encoding='utf8').read(); ns={'math':__import__('math'),'np':np}; exec(src[src.index('def mood'):src.index('def animate')],ns)
out=[]
for st,pre,tag in():
    G=importlib.import_module(st); mo={int(float(r[0])):r for r in np.loadtxt(pre+'motion.csv',delimiter=',',skiprows=1)}; hd={}
    if not pre: hd={int(r[0]):r for r in np.loadtxt('head.csv',delimiter=',',skiprows=1)}
    for i in sorted(mo):
        if (not pre and not 138<=i<=259) or (pre and not 288<=i<=324): continue
        x,y,s=mo[i][1:4]; h=hd[i][1:3] if i in hd else (x,y-90*s); d=2.3/s; e=ns['mood'](float(i),G); X=(x-960)/3744.8519*d; Z=(540-y)/3744.8519*d
        out.append([i,x,y,h[0],h[1],s,d,X,d-2.3,Z,.22*e,.14,1.,.74,145*s])
old=np.loadtxt('../../v3/axo_light.csv',delimiter=',',skiprows=1); new=[]
for st,pre,npz,f0,f1 in(('stage_a','a_','dA2',0,71),('stage_b','b_','dB2',100,162),('stage_c','c_','dC',166,183)):
    G=importlib.import_module(st); mo={int(float(r[0])):r for r in np.loadtxt(pre+'motion.csv',delimiter=',',skiprows=1)}; z=np.load(f'../temp/{npz}.npz'); k=list(z['n']).index('head')
    for i in range(f0,f1+1):
        x,y,s=mo[i][1:4]; h=z['p'][i-int(z['f'][0]),k,2:]; d=2.3/s; e=ns['mood'](float(i),G); X=(x-960)/3744.8519*d; Z=(540-y)/3744.8519*d; new.append([i,x,y,h[0],h[1],s,d,X,d-2.3,Z,.22*e,.14,1.,.74,145*s])
have={r[0] for r in new}; out=sorted(new+[list(r) for r in old if r[0] not in have],key=lambda r:r[0])
# one head point for every part: tip of the head bone (centre of the face), from the blend that renders the frame
for npz,f0,f1 in(('dP3',163,165),('dP5',184,259),('dR2',288,324)):
    z=np.load(f'../temp/{npz}.npz'); k=list(z['n']).index('head'); H={i:z['p'][i-int(z['f'][0]),k,2:] for i in range(f0,f1+1)}
    for r in out:
        if int(r[0]) in H: r[3],r[4]=H[int(r[0])]
np.savetxt('../axo_light4.csv',out,delimiter=',',fmt=['%d']+['%.4f']*14,header='i,body_x,body_y,head_x,head_y,scale,depth_m,world_x_m,world_y_m,world_z_m,energy,col_r,col_g,col_b,radius_px',comments=''); print(len(out),min(r[10] for r in out),max(r[10] for r in out))
