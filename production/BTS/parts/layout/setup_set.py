"""Applies the same in-memory set-up as the final background render (AE/bgq/plates_P.py), up to but not including rendering."""
import sys,os
B='E:/GreenScreen_3D/AE/bgq'
def setup():
    os.environ['GLOW']='0';os.environ['HEAD']='early/head_smooth.csv';os.environ['OUTP']='../../BTS/parts/layout/work/none'
    src=open(B+'/plates_P.py',encoding='utf8').read();k=src.index('\nfor i in fr:\n')
    old=sys.argv;sys.argv=['x','--','A','72:100:1','8','100'];sys.dont_write_bytecode=True
    g={'__file__':B+'/plates_P.py','__name__':'plates_setup'};exec(compile(src[:k],B+'/plates_P.py','exec'),g);sys.argv=old
    return g
