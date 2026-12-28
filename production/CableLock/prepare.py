from pathlib import Path
import numpy as np, cv2 as cv
cv.setNumThreads(1)
R=Path(__file__).resolve().parent
track=np.loadtxt(R.parent/'Relight/track.csv',delimiter=',',skiprows=1)
S=120
y=np.arange(1080,dtype='f')
def anchor(i):
 a,b=track[i,1:3]
 return np.round(np.linspace(a,b,1080)).astype(np.int32)
def strip(i,f):
 return f[np.arange(1080)[:,None],anchor(i)[:,None]+np.arange(-S,S)]
if __name__=='__main__':
 cap=cv.VideoCapture(str(R.parent/'Rope_Action_1080p_15s.mp4'))
 (R/'cache').mkdir(exist_ok=True)
 (R/'rgba').mkdir(exist_ok=True)
 for i in range(360):
  ok,f=cap.read();assert ok
  im=strip(i,f);cv.imwrite(str(R/f'cache/{i}.png'),im,[16,1])
