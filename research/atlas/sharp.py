"""An exact three-layer lower bound. No solver or third-party dependencies."""
from fractions import Fraction as F
from itertools import product
from math import sqrt
def check():
    sets=range(8)
    def members(s):return [i for i in range(3) if s>>i&1]
    def cost(s):return sum((1,7,7)[i] for i in members(s))
    def value(s,t):
        p=[4-2*t,4-t,2+3*t]
        return sum(p[i]*p[j]*(17-cost(1<<i | 1<<j)) for i,j in product(members(s),repeat=2))
    # Value polynomials scaled by 7*17*100, including the cost of gathering.
    def poly(i,j,x):
        def f(t):return 7*(x*value(i,t)+(1-x)*value(j,t))
        return ((f(1)+f(-1))/2-f(0),(f(1)-f(-1))/2,f(0))
    vertices={(i,i):poly(i,i,F(1)) for i in sets if cost(i)<=9}
    for i,j in product(sets,repeat=2):
        if cost(i)<9<cost(j):
            vertices[i,j]=poly(i,j,F(cost(j)-9,cost(j)-cost(i)))
    v=vertices[1,7];u=vertices[5,7]
    assert v==(488,-1680,4512) and u==(350,-180,3576)
    a,b=F(66464,100000),F(66465,100000)
    assert 23*a*a-250*a+156>0>23*b*b-250*b+156
    assert 2*v[0]*b+v[1]<0<2*u[0]*a+u[1]
    # Interval bound on the entire isolating interval, with rational endpoints.
    def limits(p):
        lo=hi=p[2]
        for k,degree in [(0,2),(1,1)]:
            l,r=p[k]*a**degree,p[k]*b**degree
            lo+=min(l,r);hi+=max(l,r)
        return lo,hi
    gap=min(limits(v)[0],limits(u)[0])-max(limits(z)[1] for k,z in vertices.items() if k not in [(1,7),(5,7)])
    assert gap>0
    t=(250-sqrt(250**2-4*23*156))/46
    print('vertices',len(vertices),'mixture',t,'net',(488*t*t-1680*t+4512)/11900,'other vertex gap >',float(gap/11900))
if __name__=='__main__':check()
