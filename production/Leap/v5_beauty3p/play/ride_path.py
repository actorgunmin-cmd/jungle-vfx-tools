"""One flight for both rigs. Plate px (1920x1080), zero-based plate frames. s = 37.448519/depth. numpy only."""
import numpy as np, math
DIST,FOC=37.448519,3744.8519; K=.0615; LOC=np.array([0.,-.56,4.25])          # butterfly scale, dorsal seat (same as Ride/build.py)
def cub(rows):
    a=np.asarray(rows,float); x,y=a[:,0],a[:,1:]; n=len(x); h=np.diff(x); A=np.zeros((n,n)); B=np.zeros_like(y); A[0,0]=A[-1,-1]=1
    for i in range(1,n-1): A[i,i-1]=h[i-1]; A[i,i]=2*(h[i-1]+h[i]); A[i,i+1]=h[i]; B[i]=6*((y[i+1]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1])
    M=np.linalg.solve(A,B)
    def f(t):
        t=min(max(t,x[0]),x[-1]); i=min(np.searchsorted(x,t,'right')-1,n-2); p,q=x[i+1]-t,t-x[i]; H=h[i]
        return M[i]*p**3/(6*H)+M[i+1]*q**3/(6*H)+(y[i]/H-M[i]*H/6)*p+(y[i+1]/H-M[i+1]*H/6)*q
    return f
# in from the upper right, a falling arc under the canopy, wings brake, settles beside the actor and keeps drifting
ROUTE=cub([(314,3150,-900,.70),(322,2720,-420,.74),(328,2330,-75,.78),(332,2050,118,.82),(336,1790,276,.87),(340,1585,394,.92),(344,1452,464,.965),(348,1388,484,1.0),(352,1378,470,1.025),(356,1392,452,1.04),(361,1414,444,1.05),(366,1434,444,1.055)])      # 55-65 px higher over the head from f344 on, and a little to the right of the hanging leaf
ATT=cub([(314,-50,-6,-34),(322,-52,-12,-34),(328,-54,-20,-34),(333,-47,-29,-36),(338,-24,-30,-40),(342,-1,-20,-36),(346,17,-5,-29),(349.5,24,5,-33),(353,20,7,-42),(357,14,3,-41),(361,10,-3,-38),(366,8,-3,-38)])   # yaw, bank, pitch (deg)
CYC=cub([(314,-1.6),(326,-.35),(331,.12),(336.5,.55),(340.4,1.05),(343.0,1.5),(345.6,2.),(348.3,2.5),(351.2,3.),(354.3,3.5),(357.4,4.),(360.6,4.5),(363.8,5.),(366,5.35)])                                                      # integer = wings up, half = wings down
AMP=cub([(314,14,22),(330,14,22),(335,15,21),(340,34,13),(343.5,42,11),(348,37,11),(352,30,13),(357,28,14),(366,28,14)])
def phase(t): return float(CYC(t)[0])*2*math.pi
def rz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def ry(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s],[0,1.,0],[-s,0,c]])
def rx(a): c,s=math.cos(a),math.sin(a); return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def RB(t): a,b,c=np.radians(ATT(t)); return rz(math.pi+a)@ry(b)@rx(c)
def seat(t):
    x,y,s=ROUTE(t); A=AMP(t)[0]/36.; p=phase(t); k=min(max((t-344.)/8.,0.),1.); return np.array([x,y+A*(7.-4.*k*k*(3-2*k))*math.cos(p-.7)*s,s])      # body is lifted by the down stroke
def world(x,y,s): return np.array([(x-960)/FOC*DIST/s,DIST/s-DIST,(540-y)/FOC*DIST/s])
def wing(t,side,hind):
    u=t-.295*hind+.069*side*math.sin(t*.83); p=phase(u); A,mid=AMP(u); st=math.cos(p)+.057*math.sin(2*p-.8)
    th=math.radians((mid+(A-.84*hind)*st+1.8*side*math.sin(.922*t))*(.923 if hind else 1.))
    return (math.radians(2.9*math.sin(p-.45)+hind*1.32),-side*th,side*math.radians((1.2 if hind else -1.63)+4.95*math.sin(p-.49))),-.741*math.sin(p-.34)+.089*side,.86*math.cos(p-.91),th
def hold(t,side,X,Y,Z,ride=0.):
    """point of the butterfly in world space; side +1 = the rider's near side. ride: how much of the wing root's swing it follows"""
    th=wing(t,-side,0)[3]; s=seat(t)[2]; q=np.array([-side*X,Y,Z+ride*X*math.sin(th)])-LOC; return world(*seat(t))+RB(t)@q*K
