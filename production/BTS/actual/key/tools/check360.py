"""ck/0000..0359 against the plate: file, size, depth, frame identity (best match in time -2..+2), pixel offset, alpha statistics -> ../check_360.csv. CPU only. args lo hi"""
import cv2 as cv,numpy as np,sys,csv,os,time
from concurrent.futures import ThreadPoolExecutor
R='E:/GreenScreen_3D/';cv.setNumThreads(1);lo,hi=int(sys.argv[1]),int(sys.argv[2]);c=cv.VideoCapture(R+'Rope_Action_1080p_15s.mp4');a0=max(0,lo-2);c.set(1,a0);G={}
def low(f):b,g,r=[x.astype('f4') for x in cv.split(f)];return cv.resize(.5*b+.5*r,(960,540),interpolation=cv.INTER_AREA)       # red+blue: the despill leaves them almost alone
for i in range(a0,min(360,hi+2)):ok,f=c.read();assert ok,i;G[i]=low(f)
prev=None
def one(i):
    p=R+f'AE/third/ck/{i:04d}.png';k=cv.imread(p,-1);r=dict(frame=i,exists=int(k is not None))
    if k is None:return r
    a=k[:,:,3].astype('f4')/65535;K=low((k[:,:,:3]/257).astype('f4'));m=cv.erode((cv.resize(a,(960,540),interpolation=cv.INTER_AREA)>.995).astype(np.uint8),np.ones((9,9)))>0
    hp=lambda x:x-cv.GaussianBlur(x,(0,0),4);KH=hp(K)
    sc={q:float(abs(KH-hp(G[q]))[m].mean()) for q in range(i-2,i+3) if q in G};best=min(sc,key=sc.get)
    PH=hp(G[i]);o={(x,y):float(abs(KH-np.roll(PH,(y,x),(0,1)))[m].mean()) for x in(-1,0,1) for y in(-1,0,1)};bo=min(o,key=o.get)
    h=cv.imread(R+f'Roto/alpha/{i:04d}.png',-1).astype('f4')/65535
    r.update(size=f'{k.shape[1]}x{k.shape[0]}',channels=k.shape[2],dtype=str(k.dtype),bytes=os.path.getsize(p),written=time.strftime('%m-%d %H:%M:%S',time.localtime(os.path.getmtime(p))),best_frame=best,frame_ok=int(best==i),diff_same=round(sc[i],3),diff_next=round(min([v for q,v in sc.items() if q!=i]),3),offset_px=f'{bo[0]*2},{bo[1]*2}',offset_ok=int(bo==(0,0)),alpha_mean=round(float(a.mean()),5),alpha_full=round(float((a>.99).mean()),5),alpha_part=round(float(((a>.01)&(a<.99)).mean()),5),hint_mean=round(float(h.mean()),5),diff_to_hint=round(float(abs(a-h).mean()),5),hidden_rgb=int((k[:,:,:3][k[:,:,3]==0]>0).any()),block=i//32*32)
    A=(a*255).astype(np.uint8);np.save(f'E:/GreenScreen_3D/BTS/actual/key/temp/a_{i:04d}.npy',cv.resize(A,(480,270),interpolation=cv.INTER_AREA));return r
with ThreadPoolExecutor(3) as p:rows=list(p.map(one,range(lo,hi)))
w=csv.DictWriter(open(f'E:/GreenScreen_3D/BTS/actual/key/temp/c_{lo:04d}.csv','w',newline=''),list(rows[0]));w.writeheader();w.writerows(rows);print(lo,hi,'missing',[r['frame'] for r in rows if not r['exists']],'time wrong',[r['frame'] for r in rows if not r.get('frame_ok')],'offset',[(r['frame'],r['offset_px']) for r in rows if not r.get('offset_ok')])
