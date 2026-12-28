"""Small synthetic alpha-edge test. Runs locally with no model or network."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from jungle import passes, write_movie, slides, display

def save(p, image):
    if not cv.imwrite(str(p), np.rint(image.clip(0,1)*65535).astype(np.uint16)):
        raise OSError(p)

def demo(folder):
    folder.mkdir(parents=True,exist_ok=False)
    layers = []
    for name, mode in [('plate','straight'),('shadow','premultiplied'),
                       ('subject','straight'),('rim','add')]:
        (folder/name).mkdir()
        layers.append({'path':name+'/{frame:04d}.png','mode':mode})
    cfg = folder/'layers.json'
    cfg.write_text(json.dumps({'layers':layers},indent=2),encoding='utf8')
    y,x=np.indices((360,640),dtype=np.float32)
    for n in range(48):
        f=f'{n:04d}.png'
        light=.28+.36*x/640+.35*y/360
        save(folder/'plate'/f, light[...,None]*np.float32([.55,.33,.07]))
        dx=x-175-n*6
        dy=y-165
        r=np.hypot(dx,dy)
        mask=np.clip((94-r)*.5,0,1)
        shadow=.7*np.exp(-((dx-32)/101)**2-((y-261)/18)**2)
        save(folder/'shadow'/f,np.dstack([shadow*0]*3+[shadow]))
        nz=np.sqrt(np.maximum(0,1-(r/94)**2))
        shade=np.clip(.15+.7*nz-.32*dx/94-.5*dy/94,0,1)
        save(folder/'subject'/f,np.dstack([shade*.65,shade*.84,shade*.32,mask]))
        rim=mask*np.exp(-((r-89)/7)**2)*np.clip((dx-dy)/135,0,1)
        save(folder/'rim'/f,rim[...,None]*np.float32([.35,.5,.92]))
    movie=(display(list(passes(cfg,i))[-1]) for i in range(48))
    print(write_movie(movie,folder/'demo.mp4',24))
    print(write_movie(slides(passes(cfg,24),6,12),folder/'slides.mp4',24))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    demo(p.parse_args().folder)
