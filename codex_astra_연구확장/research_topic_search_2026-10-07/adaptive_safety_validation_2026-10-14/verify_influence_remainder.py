"""Deterministic derivative/remainder arithmetic audit; no environment data."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKS = 0
MAX_NUMERICAL_DERIVATIVE_ERROR = 0.


def check(value, label):
    global CHECKS
    CHECKS += 1
    if not bool(value):
        raise AssertionError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def occupancy_jet(P, H, policy, rho, gamma):
    transition = np.einsum('sa,sat->st', policy, P)
    derivative = np.einsum('sa,sat->st', policy, H)
    resolvent = np.eye(len(rho))-gamma*transition.T
    d = np.linalg.solve(resolvent, (1-gamma)*rho)
    d1 = np.linalg.solve(resolvent, gamma*derivative.T@d)
    d2 = np.linalg.solve(resolvent, 2*gamma*derivative.T@d1)
    return tuple((v[:, None]*policy).ravel() for v in [d, d1, d2])


def functional_jet(P, H, policy, ref, rho, gamma, raw, ell):
    mu, mu1, mu2 = occupancy_jet(P, H, policy, rho, gamma)
    q, q1, q2 = occupancy_jet(P, H, ref, rho, gamma)
    m, m1, m2 = raw@q, raw@q1, raw@q2
    variance = raw**2@q-m*m
    variance1 = raw**2@q1-2*m*m1
    variance2 = raw**2@q2-2*m1*m1-2*m*m2
    numerator, num1, num2 = raw@(mu-q), raw@(mu1-q1), raw@(mu2-q2)
    inv = variance**-.5
    inv1 = -.5*variance**-1.5*variance1
    inv2 = .75*variance**-2.5*variance1**2-.5*variance**-1.5*variance2
    x = numerator*inv
    x1 = num1*inv+numerator*inv1
    x2 = num2*inv+2*num1*inv1+numerator*inv2
    chi = np.sum(mu*mu/q)-1
    chi1 = np.sum(2*mu*mu1/q-mu*mu*q1/q**2)
    chi2 = np.sum(2*mu1*mu1/q+2*mu*mu2/q-4*mu*mu1*q1/q**2-mu*mu*q2/q**2+2*mu*mu*q1*q1/q**3)
    z, z1, z2 = chi-x*x, chi1-2*x*x1, chi2-2*x1*x1-2*x*x2
    y = np.sqrt(z)
    y1 = z1/(2*y)
    y2 = z2/(2*y)-z1*z1/(4*y**3)
    beta = np.sqrt(1-ell*ell)
    return {'F':ell*x-beta*y, 'F1':ell*x1-beta*y1, 'F2':ell*x2-beta*y2,
            'x':x, 'x1':x1, 'x2':x2, 'chi1':chi1, 'chi2':chi2,
            'y':y, 'var':variance, 'numerator':numerator,
            'mu':mu, 'mu1':mu1, 'mu2':mu2, 'q':q, 'q1':q1, 'q2':q2}


def constants(B, R, qfloor, sigmafloor, yfloor, ell):
    x0 = min(2*R/sigmafloor, np.sqrt(1/qfloor-1))
    x1 = 2*R*B/sigmafloor+3*R**3*B/sigmafloor**3
    x2 = B**2*(4*R/sigmafloor+14*R**3/sigmafloor**3+13.5*R**5/sigmafloor**5)
    w1 = B*(2/qfloor+1/qfloor**2)
    w2 = B**2*(6/qfloor+6/qfloor**2+2/qfloor**3)
    z1 = w1+2*x0*x1
    z2 = w2+2*x1*x1+2*x0*x2
    h = ell*x2+np.sqrt(1-ell*ell)*(z2/(2*yfloor)+z1*z1/(4*yfloor**3))
    return {'X0':x0,'X1':x1,'X2':x2,'W1':w1,'W2':w2,'Z1':z1,'Z2':z2,'H':h}


def main():
    global MAX_NUMERICAL_DERIVATIVE_ERROR
    fixed = [ROOT/'adaptive_core.py', ROOT/'exact_family_certificate.py', ROOT/'exact_family_certificate.md']
    before = {str(p):sha(p) for p in fixed}
    S,A=3,2
    grid=np.arange(S*A*S).reshape(S,A,S)
    P=.2+(1+np.sin(grid*.83))/4
    P=P/P.sum(axis=2,keepdims=True)
    H=np.cos(grid*1.17)
    H-=H.mean(axis=2,keepdims=True)
    H/=np.abs(H).sum(axis=2).max()
    rho=np.array([.2,.5,.3]); ref=np.full((S,A),.5)
    gamma=.6;B=gamma/(1-gamma);ell=.65
    raw=np.array([-.7,.8,-.4,.6,-.9,.3]);R=float(np.max(np.abs(raw)))
    summaries=[]
    for index in range(12):
        prob=np.array([.62,.68,.71])+.01*index
        pi=np.column_stack((1-prob,prob))
        jet=functional_jet(P,H,pi,ref,rho,gamma,raw,ell)
        check(jet['numerator']>0 and jet['y']>0,'nondegenerate smooth candidate')
        for name in ['mu1','q1']:
            check(np.abs(jet[name]).sum()<=B+1e-12,'first occupancy derivative')
        for name in ['mu2','q2']:
            check(np.abs(jet[name]).sum()<=2*B*B+1e-12,'second occupancy derivative')
        step=1e-5
        plus=functional_jet(P+step*H,H,pi,ref,rho,gamma,raw,ell)
        minus=functional_jet(P-step*H,H,pi,ref,rho,gamma,raw,ell)
        error1=abs((plus['F']-minus['F'])/(2*step)-jet['F1'])
        error2=abs((plus['F1']-minus['F1'])/(2*step)-jet['F2'])
        MAX_NUMERICAL_DERIVATIVE_ERROR=max(MAX_NUMERICAL_DERIVATIVE_ERROR,error1,error2)
        check(error1<1e-8 and error2<1e-8,'finite difference derivative validation')

        # Choose a deterministic radius small enough for the stated local-floor lemma.
        radius=1e-3
        for attempt in range(30):
            qfloor=jet['q'].min()-B*radius
            variancefloor=jet['var']-3*R*R*B*radius
            if qfloor<=0 or variancefloor<=0:
                radius/=2;continue
            preliminary=constants(B,R,qfloor,np.sqrt(variancefloor),1.,ell)
            yfloor2=jet['y']**2-preliminary['Z1']*radius
            if yfloor2>0 and jet['numerator']-2*R*B*radius>=0:
                break
            radius/=2
        check(yfloor2>0,'computable y floor attained')
        cs=constants(B,R,qfloor,np.sqrt(variancefloor),np.sqrt(yfloor2),ell)
        for t in np.linspace(-radius,radius,21):
            at=functional_jet(P+t*H,H,pi,ref,rho,gamma,raw,ell)
            check(at['q'].min()>=qfloor-1e-12,'q floor along segment')
            check(at['var']>=variancefloor-1e-12,'variance floor along segment')
            check(at['y']**2>=yfloor2-1e-12,'y floor along segment')
            for key,bound in [('x',cs['X0']),('x1',cs['X1']),('x2',cs['X2']),('chi1',cs['W1']),('chi2',cs['W2']),('F2',cs['H'])]:
                check(abs(at[key])<=bound+1e-10,'explicit unit-direction derivative bound')
            remainder=abs(at['F']-jet['F']-t*jet['F1'])
            check(remainder<=.5*cs['H']*t*t+2e-14,'explicit Taylor remainder')
        summaries.append({'case':index,'anchor_y':float(jet['y']),'radius':radius,
                          'H_bound':cs['H'],'actual_anchor_second_derivative':float(jet['F2']),
                          'worst_declared_remainder':.5*cs['H']*radius*radius})
    huge=constants(4.,1.,.02,.5,.1,.65)
    for p,digest in before.items():
        check(sha(Path(p))==digest,'producer and certificate unchanged')
    result={'status':'passed','checks':CHECKS,'max_numerical_derivative_error':MAX_NUMERICAL_DERIVATIVE_ERROR,
            'environment_observations_generated':0,'new_policy_training':0,
            'deterministic_models':12,'source_sha256':sha(Path(__file__)),
            'proof_sha256':sha(ROOT/'influence_remainder_audit.md'),
            'protected_source_hashes':before,'local_floor_cases':summaries,
            'conservative_constants_example':huge,
            'conclusion':'Conditional training-fixed influence plus model-ball remainder yields a finite sufficient safety certificate. Current validation-plug-in Gaussian screen is asymptotic; these large constants do not establish practical utility.',
            'scope':'Arithmetic and finite-difference support; statistical coverage follows the proof, not this deterministic test. No empirical coverage or sample-efficiency claim.'}
    (ROOT/'influence_remainder_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':CHECKS,'max_derivative_error':MAX_NUMERICAL_DERIVATIVE_ERROR,'new_observations':0}))


if __name__=='__main__':
    main()
