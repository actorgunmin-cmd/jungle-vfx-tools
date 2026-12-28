"""mask_raw -> mask.  Each frame is voted on by itself and 2 frames either side, carried over with optical flow of the plate (CPU). A frame whose area jumps out of its neighbourhood has no vote.  fix_mask.py a:b [a:b]   (one range per cut; half size, 2 threads)"""
import cv2 as cv,numpy as np,sys,os
cv.setNumThreads(2);dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST);gy,gx=np.mgrid[0:540,0:960].astype('f4');n5=np.ones((5,5),'u1')
TAB={int(r[0]):r[1:] for r in np.loadtxt('tab.csv',delimiter=',',skiprows=1)}
for rg in sys.argv[1:]:
    a,b=map(int,rg.split(':'));M={};P={}
    for i in range(a,b):
        m=cv.imread(f'mask_raw/{i:04d}.png',0)
        if m is None:continue
        al=cv.imread(f'../ck/{i:04d}.png',-1)[...,3]>9000;m=((m>127)&al).astype('u1');n,l,s,_=cv.connectedComponentsWithStats(cv.morphologyEx(m,cv.MORPH_OPEN,n5));m=np.isin(l,[k for k in range(1,n) if s[k,4]>1200]).astype('u1')      # the stand and the rope stay out: only what is on the actor's matte
        if i==235:m[740:,997:]=0                        # the canister touches the rifle here
        if i==236:m[740:815,1045:]=0
        n,l,s,_=cv.connectedComponentsWithStats(m)
        if n>2:
            k0=1+int(np.argmax(s[1:,4]));x1=s[k0,0]+s[k0,2]
            for k in range(1,n):
                if k!=k0 and s[k,0]>x1-25 and s[k,4]<.35*s[k0,4]:m[l==k]=0            # the canister on his belt is not the rifle
        M[i]=m;P[i]=cv.cvtColor(cv.resize(cv.imread(f'../platef/{i:04d}.png'),(960,540),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
    A={i:int(M[i].sum()) for i in M};ok={i:abs(A[i]-np.median([A[j] for j in range(i-4,i+5) if j in A]))<=max(.22*A[i],4000) for i in A};print(rg,'frames',len(M),'missing',[i for i in range(a,b) if i not in M],'no vote',[i for i in ok if not ok[i]],flush=True)
    for i in M:
        S=0;w=0
        for j in range(i-2,i+3):
            if j not in M or not (ok[j] or i==j and 230<=i<=240) or (230<=i<=240 and j!=i):continue            # f230-240: the rifle spins too fast for the flow, its own mask is right
            m=cv.resize(M[j]*255,(960,540),interpolation=cv.INTER_AREA).astype('f4');k=[2.2,1.,.6][abs(i-j)]
            if j!=i:f=dis.calc(P[i],P[j],None);m=cv.remap(m,gx+f[...,0],gy+f[...,1],cv.INTER_LINEAR)
            S=S+k*m;w+=k
        v=S/w if w else cv.resize(M[i]*255,(960,540)).astype('f4');v=cv.resize(v,(1920,1080),interpolation=cv.INTER_CUBIC);v=np.clip((v-127.5)*2.5+127.5,0,255)
        if i in TAB:                                     # the broken joint: SAM takes the stock in one frame and not in the next. Right of the plastic it is out from f164 to f213, in before and after, with a slow change
            x,_,w_=TAB[i][:3];k=float(np.interp(i,[152,164,213,225],[1,0,0,1]));v=v*(1-(1-k)*np.clip((np.arange(1920)-(x+w_/2+4))/8,0,1)[None])
        cv.imwrite(f'mask/{i:04d}.png',v.astype('u1'))
