"""Finite checks of hit counts and adaptive targeting under a two-slot strict vote."""
from itertools import product
from fractions import Fraction

def vote(pair):
    return pair[0] if pair[0]==pair[1] else None

def check(q):
    p = 2*q*(1-q)
    tally = dict(expected=0,block=0,fixed=0,targeted=0)
    # Only the first bit of a tape pair affects H, which copies it into both slots.
    # a and b are first-slot bits in the two anchors. f is the fresh first
    # companion for the second target in a single-target reference.
    for a,b,f in product([0,1],repeat=3):
        weight = q**(a+b+f)*(1-q)**(3-a-b-f)
        n = (vote((a,b))!=a)+(vote((b,a))!=b)
        s = max(a,b)
        tally['expected'] += weight*n
        tally['block'] += weight*(n>0)
        tally['fixed'] += weight*(vote((a,f))!=a)
        tally['targeted'] += weight*(vote((s,f))!=s)
    assert tally == dict(expected=2*p,block=p,fixed=p,targeted=p+q*(1-q)*(1-2*q)), tally

if __name__=='__main__':
    for i in range(1,100):
        check(Fraction(i,100))
    print('Two-slot example verified at 99 rational probabilities.')
