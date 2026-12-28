import numpy as np
NV=[15,17,14,16]
def phase(u,v,k):
    """Lateral vein coordinate, shared with build.py: veins leave the midrib and sweep toward the tip."""
    a=np.abs(v);return NV[k]*(u-.115*a**1.3-.05*a**4)*1.03+np.where(v<0,0.,.46)+.16*np.sin(9*u+k)+.09*np.sin(23*u+2.1*k+np.sign(v))
