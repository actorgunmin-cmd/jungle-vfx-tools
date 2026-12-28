"""f266-270 of first-person B: hollow light outline of the hanging vine -> filled with its surroundings. final3/B -> final4/B, only inside a narrow band along the vine"""
import cv2,numpy as np,sys,os
O={266:(1115,305),267:(1115,285),268:(1085,260),269:(1025,220),270:(1005,180)}     # crop origins (vine.jpg), +190,+60 ; vine points at 480/130 scale
V={266:[(340,40),(310,180),(285,270),(265,370),(265,540)],267:[(235,60),(200,200),(170,290),(150,360),(150,500)],268:[(210,60),(170,170),(150,260),(135,380),(170,500)],269:[(300,-40),(255,170),(235,250),(200,340),(195,450),(200,570),(130,800)],270:[(205,-40),(170,130),(130,230),(110,330),(90,440),(95,550),(25,780)]}
ST={269:[(264,105),(250,200),(228,290),(213,350),(195,450),(172,560),(152,680),(133,790)],270:[(168,110),(140,200),(115,280),(102,350),(80,470),(65,560),(45,680),(30,765)]}
V[269][:2]=[(262,150),(255,170)];V[270][:2]=[(172,140),(165,160)]
sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1));k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
def fix(a,i):
    f=a.astype('f4');ox,oy=O[i][0]+190,O[i][1]+60;q=130/480
    p=np.array([(ox+x*q,oy+y*q) for x,y in V[i]]).round().astype(int);m=np.zeros(a.shape[:2],'u1');cv2.polylines(m,[p.reshape(-1,1,2)],False,255,56);band=cv2.GaussianBlur(m,(0,0),4).astype('f4')/255
    g=cv2.GaussianBlur(f,(0,0),.8);op=cv2.GaussianBlur(np.dstack([cv2.morphologyEx(g[...,c],cv2.MORPH_OPEN,k) for c in range(3)]),(0,0),2.)
    L=g@np.array([.114,.587,.299],'f4');r=L-cv2.morphologyEx(L,cv2.MORPH_OPEN,k);w=sm((r-2.5)/5)*(1-sm((r-75)/25));w=cv2.GaussianBlur(cv2.dilate(w,np.ones((3,3))),(0,0),.9)*band
    n=np.random.default_rng(i).normal(0,.9,a.shape[:2])[...,None];o=f*(1-w[...,None])+(op+2.+n)*w[...,None];o=np.clip(o,0,255).round().astype('u1');pass
    if i in ST:                                      # the stem itself stays: a thin line in the colour it has in f271, the leaves' hollow outlines are gone
        z=np.zeros(a.shape[:2],'u1');q8=np.array([((ox+x*q)*16,(oy+y*q)*16) for x,y in ST[i]]).round().astype(np.int32);cv2.polylines(z,[q8.reshape(-1,1,2)],False,255,4,cv2.LINE_AA,4);sa=cv2.GaussianBlur(z.astype('f4')/255,(0,0),.9)*.62*np.clip((oy+800*q-np.arange(1080)[:,None])/30,0,1)
        o=np.clip(o.astype('f4')*(1-sa[...,None])+(np.array([104.,94.,82.],'f4')+n)*sa[...,None],0,255).round().astype('u1');pass
    return o
