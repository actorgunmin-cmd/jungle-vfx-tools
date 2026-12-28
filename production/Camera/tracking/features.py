import cv2 as cv,numpy as np,glob
cv.setNumThreads(3)
def detect(im):
    B,G,R=cv.split(im)
    mask=((G>91)&(G-B>27)&(G-R>27)&(G>B)&(G>R)).astype('uint8')
    mask=cv.erode(mask,np.ones((25,25),'uint8'))
    # Positive contrast in BR and negative contrast in G denote wall markers
    channels=cv.resize(im,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA).astype('float32')
    delta=cv.GaussianBlur(channels,(0,0),1.6)-cv.GaussianBlur(channels,(25,25),4.5)
    sig=np.max(np.abs(delta),axis=2)
    peak=((sig==cv.dilate(sig,np.ones((11,11),'uint8')))&(sig>5))&mask[::2,::2].astype(bool)
    yy,xx=np.where(peak)
    pts=np.column_stack([xx*2+0.5,yy*2+0.5,delta[yy,xx],sig[yy,xx]])
    return pts[pts[:,5].argsort()[::-1]]
