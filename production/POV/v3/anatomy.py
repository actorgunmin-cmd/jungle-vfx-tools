"""A squeezed cylindrical grasp in millimeters. Joint positions are local to the cable."""
import numpy as np
from math import sin,cos,pi
F=np.float32
def unit(v):v=np.array(v,dtype=F);return v/np.linalg.norm(v)
def axes(t,n):
 t=unit(t)
 # Lateral positive, distal, dorsal.
 u=unit(np.cross(t,n));n=unit(np.cross(u,t))
 return u,t,n
def box(origin,axes):
 return np.asarray(origin,'f'),np.asarray(axes,'f')
def point(frame,U,T,N):
 p,M=frame
 return p+np.stack(np.broadcast_arrays(U,T,N),-1)@M
def local(frame,X,Y,Z):
 p,M=frame
 x=X-p[0];y=Y-p[1];z=Z-p[2]
 return tuple(x*r[0]+y*r[1]+z*r[2] for r in M)
def sat(x):return np.clip(x,0.,1.)
def smooth(x):x=sat(x);return (3.-2.*x)*x*x
def gauss(x,s):return np.exp(-.5*(x/s)**2)
def smin(a,b,r):
 d=np.maximum(r-np.abs(a-b),0.)
 return np.minimum(a,b)-d*d/(4.*r)
def smax(a,b,r):return -smin(-a,-b,r)
# Joint arc for the four curled digits. Proximal heads sit on the far side of the cable.
# Metacarpal head, first bend, last bend, terminal axis, thumbnail width/length.
digits=[
 ((-16.,31.6,-23.),(21.6,30.,-15.5),(25.9,27.2,11.3),(9.22,25.99,23.2),(-.90,-.093,.434),(.54,.51,.76),10.51,5.76,11.82,7.27),
 ((-14.,10.4,-25.6),(24.6,8.8,-18.1),(23.8,6.9,16.8),(1.07,7.72,25.72),(-.968,.052,.241),(.21,.008,.98),10.75,6.44,13.3,7.54),
 ((-13.,-10.2,-24.),(21.,-10.9,-18.),(24.3,-12.1,11.65),(6.47,-10.64,24.91),(-.886,.138,.448),(.485,-.241,.842),10.04,5.88,12.92,7.2),
 ((-17.,-27.8,-20.6),(14.5,-28.56,-20.3),(23.35,-29.7,4.8),(14.46,-26.84,19.61),(-.669,.244,.702),(.694,-.227,.697),8.68,4.63,9.95,5.88),
 ((-38.,-21.,25.),(-28.9,10.3,35.2),(-6.1,21.2,44.5),(12.9,12.44,41.4),(.84,-.437,-.29),(.24,-.31,.934),11.65,6.86,14.57,8.25)]
nails=[box(d[3],axes(d[4],d[5]))for d in digits]
def nail_height(j,u,t):
 r,w,L,h=digits[j][-4:]
 q=t/L
 return h-(.0312+j*.00085)*u*u-.0141*t*t-.048*t+.051*np.sin(.31*t+.87*j)+.061*np.cos(u*.48+j)-.111*np.sin(u*.228+.84*j)*np.cos(.253*t)
def plate_edge(j,u,t):
 r,w,L,h=digits[j][-4:]
 # Round proximal fold, trimmed distal edge. The pressure side and lateral folds are different.
 xu=u/w
 drift=(.041*sin(j*1.77)+.041)*t
 xi=(u+drift+.217*np.cos(.382*t+.73*j)+.069*np.cos(.78*t-j*.57))/w
 q=t/(L*.5)+.031*np.cos(xi*3.2+j)-(.038+.053*cos(j*1.81))*xi+.008*np.sin(1.93*u+j)
 power=np.where(q>0,2.72+.21*sin(j*1.9),2.39+.27*cos(j))
 return ((np.abs(xi*(1.-.045*q+.032*q*q+.043*np.sin(.27*t+j)))**power+np.abs(q)**power)**(1./power)-1.)*(w*.51+L*.245)
