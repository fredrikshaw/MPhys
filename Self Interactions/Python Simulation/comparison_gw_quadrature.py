"""Moment-matched compression of the legacy 10000-point angular trapezoid.

For angular polynomials in x=cos(theta) of degree <=63 this evaluates the
same discrete integration functional, rather than replacing it by a new
continuum quadrature convention. No GW coefficient is otherwise modified.
"""
from functools import lru_cache
from contextlib import contextmanager
import numpy as np
from numpy.polynomial.legendre import leggauss,legvander

@lru_cache(maxsize=8)
def compressed_angular_quadrature(Ntheta=10000,nodes=64):
    theta=np.linspace(0.0,np.pi,int(Ntheta))
    x,w_gauss=leggauss(int(nodes))
    vandermonde=legvander(x,int(nodes)-1)
    moments=2*np.pi*np.trapezoid(np.sin(theta)[:,None]*legvander(np.cos(theta),int(nodes)-1),theta,axis=0)
    weights=np.linalg.solve(vandermonde.T,moments)
    return np.arccos(x),weights

def solid_angle_integral_compressed(dPdtheta_func,Ntheta=10000):
    theta,weights=compressed_angular_quadrature(int(Ntheta))
    values=np.asarray(dPdtheta_func(theta))
    return float(values*weights.sum()) if values.ndim==0 else float(weights @ values)

@contextmanager
def use_compressed_gw_quadrature(param_calculator):
    original=param_calculator.solid_angle_integral_from_dPdOmega
    param_calculator.solid_angle_integral_from_dPdOmega=solid_angle_integral_compressed
    try:yield
    finally:param_calculator.solid_angle_integral_from_dPdOmega=original
