"""small extra motion blur of the axolotl only, f112-116, along the real movement of the shoulder. All four premultiplied channels together"""
import cv2,numpy as np
L={112:(2.,1.2,-4.5),113:(4.,4.5,-6.8),114:(6.,8.9,-9.2),115:(5.,11.8,-9.3),116:(2.,12.7,-5.9)}
def mblur(i,X):
    if i not in L:return X
    n,dx,dy=L[i];k=np.hypot(dx,dy);ux,uy=dx/k,dy/k;R=9;S=8;K=np.zeros((2*R+1,2*R+1));T=np.linspace(-n/2,n/2,int(n*S)+1)
    for t in T:
        x,y=R+ux*t,R+uy*t;x0,y0=int(np.floor(x)),int(np.floor(y));fx,fy=x-x0,y-y0
        for a,b,w in((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):K[y0+b,x0+a]+=w
    return cv2.filter2D(X,-1,(K/K.sum()).astype('f4'),borderType=cv2.BORDER_REPLICATE)
