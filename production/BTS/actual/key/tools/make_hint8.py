"""8 bit copies of Roto/alpha (16 bit) for the KJNodes folder loader, which clips 16 bit gray to white. Originals are only read."""
import cv2 as cv,numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
S=Path('E:/GreenScreen_3D/Roto/alpha');K=Path('E:/GreenScreen_3D/BTS/actual/key/input');(K/'hint_alpha8').mkdir(exist_ok=True)
def one(i):
    a=cv.imread(str(S/f'{i:04d}.png'),-1);assert a.dtype==np.uint16 and a.shape==(1080,1920),i
    q=np.rint(a/257).astype(np.uint8);assert cv.imwrite(str(K/f'hint_alpha8/{i:04d}.png'),q);return abs(q/255-a/65535).max()
with ThreadPoolExecutor(4) as p:e=list(p.map(one,range(360)))
print('hint copies',len(e),'max rounding error',max(e)*255,'/255')
(K/'plate_cv2_348_359').mkdir(exist_ok=True);c=cv.VideoCapture(str(K/'Rope_Action_1080p_15s.mp4'));c.set(1,348)          # only for the "same pixels as the script" check
for i in range(348,360):ok,f=c.read();assert ok;cv.imwrite(str(K/f'plate_cv2_348_359/{i:04d}.png'),f)
