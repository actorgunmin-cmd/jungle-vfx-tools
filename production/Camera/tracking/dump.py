import cv2 as cv,numpy as np
from features import detect
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
v=cv.VideoCapture("../../Rope_Action_1080p_15s.mp4")
A=[]
for f in range(360):
 ok,im=v.read()
 z=detect(im)
 z=z[(z[:,2]>3.5)|(z[:,4]>4.5)]
 A.append(z)
 if f%60==0:print("Frame",f)
np.savez('detections.npz',*A)
