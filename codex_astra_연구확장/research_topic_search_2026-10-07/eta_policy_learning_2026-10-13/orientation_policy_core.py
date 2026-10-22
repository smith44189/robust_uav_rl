"""Known critical geometry, unknown safe direction: fixed-gain learner.

This is not the eta-safe-optimal regret task in run_eta_learning.py.
"""
import numpy as np

GAMMA=.8
Q=np.full(4,.25)
G=np.array([1.,1.,-1.,-1.])/2
B=np.array([1.,-1.,1.,-1.])/2
K_AXIS=np.array([1.,-1.,-1.,1.])/2
N_AXIS=(-17*G+4*B)/np.sqrt(305)
M_AXIS=(4*G+17*B)/np.sqrt(305)
V=(N_AXIS+M_AXIS)/np.sqrt(2)
E_AXIS=(M_AXIS-N_AXIS)/np.sqrt(2)
STATE=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
P_BASE=np.array([[.8,.6,.4,.2],[.2,.4,.6,.8]])
E_BASE=STATE-GAMMA*P_BASE
CONTRAST_INVERSE=np.sqrt(160/61)
TAU=.2
SCALE=.2
LOW=1/np.sqrt(2)
HIGH=.9


def rotation(theta):
    plane=np.outer(E_AXIS,E_AXIS)+np.outer(K_AXIS,K_AXIS)
    generator=np.outer(K_AXIS,E_AXIS)-np.outer(E_AXIS,K_AXIS)
    return np.eye(4)+(np.cos(theta)-1)*plane+np.sin(theta)*generator


def model(theta):
    E=E_BASE@rotation(theta)
    P=(STATE-E)/GAMMA
    return P,E


def axis_policy(estimated_theta):
    axis=rotation(estimated_theta).T@M_AXIS
    proposed=Q+.5*TAU*axis
    pi=proposed.reshape(2,2)
    pi=pi/pi.sum(axis=1,keepdims=True)
    return pi


def infer(counts,method):
    counts=np.asarray(counts)
    if method=='reference':return np.full((2,2),.5),0.
    if method=='no_data_axis_zero':return axis_policy(0.),0.
    if method=='estimated_axis':
        phat=counts[:,1]/counts.sum(axis=1)
        sine=np.clip(-CONTRAST_INVERSE*(K_AXIS@phat),-np.sin(.1),np.sin(.1))
        theta=float(np.arcsin(sine))
        return axis_policy(theta),theta
    raise ValueError(method)


def evaluate(true_theta,pi):
    """Population evaluation of the deployed policy, not proposed occupancy."""
    P,_=model(true_theta)
    T=(P.reshape(2,2,2)*np.asarray(pi)[None,:,:]).sum(axis=2)
    d=np.linalg.solve(np.eye(2)-GAMMA*T,np.full(2,(1-GAMMA)/2))
    mu=(d[:,None]*pi).reshape(-1)
    z=2*(mu-Q);x=float(V@z)
    y=float(np.sqrt(max(0.,z@z-x*x)))
    low=SCALE*(LOW*x-np.sqrt(1-LOW*LOW)*y)
    high=SCALE*(HIGH*x-np.sqrt(1-HIGH*HIGH)*y)
    return {'occupancy':mu.tolist(),'worst_low_improvement':low,'worst_high_improvement':high}
