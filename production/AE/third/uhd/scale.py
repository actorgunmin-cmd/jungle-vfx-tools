"""2x scale of a finished 8 bit picture, float result 0-255. No sharpening: Lanczos-4 whose overshoot is limited to the range of the source pixels around it (no halos on outlines, eyes, crown), blended with a soft cubic"""
import cv2,numpy as np
S=(3840,2160);K3=np.ones((3,3),'u1')
def up(p,mix=.75,slack=.06):
    f=p.astype('f4');a=cv2.resize(f,S,interpolation=cv2.INTER_LANCZOS4)
    if mix<1:a=a*mix+cv2.resize(f,S,interpolation=cv2.INTER_LINEAR)*(1-mix)*.5+cv2.resize(f,S,interpolation=cv2.INTER_CUBIC)*(1-mix)*.5
    lo=cv2.erode(f,K3);hi=cv2.dilate(f,K3);m=(hi-lo)*slack;lo=cv2.resize(lo-m,S,interpolation=cv2.INTER_LINEAR);hi=cv2.resize(hi+m,S,interpolation=cv2.INTER_LINEAR)
    return np.clip(np.clip(a,lo,hi),0,255)
