"""Population-only multiplier and two-row geometry checks; no sampled transitions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import mpmath as mp
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
mp.mp.dps=80
COUNT=0
MAX_ERROR=0.
MP_MAX_ERROR=mp.mpf(0)


def check(ok,label):
    global COUNT
    COUNT+=1
    if not bool(ok):raise AssertionError(label)


def close(a,b,label,tol=2e-10):
    global MAX_ERROR
    err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    MAX_ERROR=max(MAX_ERROR,err)
    check(err<=tol,f'{label}: {err}')


def mpclose(a,b,scale,label):
    global MP_MAX_ERROR
    err=abs(a-b)/scale
    MP_MAX_ERROR=max(MP_MAX_ERROR,err)
    check(err<mp.mpf('1e-45'),f'{label}: {mp.nstr(err,10)}')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def multiplier_checks():
    ell=1/mp.sqrt(2);h=mp.mpf(9)/10;bh=mp.sqrt(1-h*h);bl=ell
    tau0=mp.sqrt(305)/21
    ah0=(h-bh)/mp.sqrt(2)
    asymptotic=ah0*tau0*mp.sqrt(tau0/2)

    def geometry(phi):
        c=(mp.cos(phi)-mp.sin(phi))/mp.sqrt(2)
        s=(mp.cos(phi)+mp.sin(phi))/mp.sqrt(2)
        a=(21*mp.cos(phi)+13*mp.sin(phi))/(2*mp.sqrt(305))
        tau=1/(2*a)
        return c,s,a,tau

    def root(phi,eta):
        c,s,a,tau=geometry(phi)
        aa=1+mp.sin(2*phi)*tau*tau
        bb=2*mp.sin(2*phi)*tau*tau-2*mp.sqrt(2)*c*eta*tau
        cc=mp.sin(2*phi)*tau*tau-2*mp.sqrt(2)*c*eta*tau-2*eta*eta
        return (-bb+mp.sqrt(bb*bb-4*aa*cc))/(2*aa)

    def f(phi,eta):
        c,s,a,tau=geometry(phi);e=root(phi,eta);alpha=tau*(1+e)
        return h*c*alpha-bh*mp.sqrt(s*s*alpha*alpha+e*e)

    records=[]
    for eta_text in ['1e-6','1e-8','1e-10','1e-12','1e-16','1e-24']:
        eta=mp.mpf(eta_text)
        for mode in ['exact_critical','narrow_normal']:
            phi=mp.mpf(0) if mode=='exact_critical' else eta/1000
            c,s,a,tau=geometry(phi);e=root(phi,eta);alpha=tau*(1+e)
            radius=mp.sqrt(s*s*alpha*alpha+e*e)
            Fa=h*c-bh*s*s*alpha/radius;Fe=-bh*e/radius
            La=-ell*c+bl*s*s*alpha/radius;Le=bl*e/radius
            fh_prime=Fa*tau+Fe;loss_prime=La*tau+Le
            lam=fh_prime/loss_prime
            nu=2*(lam*Le-Fe)
            mpclose(-Fa+lam*La+nu*a,0,1,'full reduced KKT alpha stationarity')
            mpclose(-Fe+lam*Le-nu/2,0,1,'full reduced KKT e stationarity')
            check(lam>0 and nu>0,'positive safety and facet multipliers')
            mpclose(-ell*c*alpha+bl*radius,eta,eta,'active safety constraint')
            mpclose(a*alpha-e/2,mp.mpf('.5'),1,'active occupancy facet')
            # Crucial: phi is fixed during the differentiation, even for the narrow sequence.
            numerical_slope=mp.diff(lambda t:f(phi,t),eta)
            mpclose(lam,numerical_slope,lam,'fixed-model envelope derivative')
            if mode=='exact_critical':
                explicit=tau0*eta+mp.sqrt(2*tau0*eta+(tau0*tau0+2)*eta*eta)
                ep=tau0+(tau0+(tau0*tau0+2)*eta)/mp.sqrt(2*tau0*eta+(tau0*tau0+2)*eta*eta)
                mpclose(e,explicit,mp.sqrt(eta),'exact critical root formula')
                mpclose(lam,fh_prime*ep,lam,'exact critical multiplier formula')
                check(abs(lam*mp.sqrt(eta)-asymptotic)<mp.mpf('.001'),'critical asymptotic coefficient envelope')
            # e=.1 is feasible and gives high-deficit dominance, independently of V_h computation.
            witness=mp.mpf('.1');aw=tau*(1+witness)
            fw=h*c*aw-bh*mp.sqrt(s*s*aw*aw+witness*witness)
            check(fw-f(phi,eta)>eta,'high regret endpoint dominates low endpoint')
            records.append({'mode':mode,'eta':eta_text,'phi':mp.nstr(phi,25),'lambda':mp.nstr(lam,30),
                            'lambda_times_sqrt_eta':mp.nstr(lam*mp.sqrt(eta),30),
                            'facet_multiplier':mp.nstr(nu,30)})
        A=mp.mpf(2)/5;phi=mp.asin(eta/A);c,s,a,tau=geometry(phi)
        ah=h*c-bh*s;lam=ah/mp.sin(phi)
        check(A<tau,'wide cap is interior to ray feasibility')
        check(ah*(tau-A)>eta,'wide cap high regret endpoint dominates')
        mpclose(-ah+lam*mp.sin(phi),0,1,'wide cap KKT stationarity')
        fixed_model_slope=mp.diff(lambda t:ah*t/mp.sin(phi),eta)
        mpclose(lam,fixed_model_slope,lam,'wide cap fixed-model value derivative')
        mpclose(lam*eta,ah*A,1,'wide multiplier inverse-eta sequence identity')
        records.append({'mode':'wide_active_cap','eta':eta_text,'phi':mp.nstr(phi,25),
                        'lambda':mp.nstr(lam,30),'lambda_times_eta':mp.nstr(lam*eta,30)})
    return {'arithmetic_digits':mp.mp.dps,'critical_limit_lambda_sqrt_eta':mp.nstr(asymptotic,40),
            'wide_limit_lambda_eta_A_point4':mp.nstr(ah0*mp.mpf('.4'),40),
            'max_relative_KKT_or_derivative_error':mp.nstr(MP_MAX_ERROR,20),'records':records}


RAW=np.array([8.,-34.,34.,-8.])/np.sqrt(610)
C=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
GAMMA=.8


def row_geometry(t):
    t=np.asarray(t)
    probs=np.array([.2+t[0],.4,.6,.8+t[1]])
    E=C-GAMMA*np.array([1-probs,probs])
    d=(.34+.4*t[0])/(.68+.4*t[0]-.4*t[1])
    q=np.array([1-d,1-d,d,d])/2
    sigma=np.sqrt(q@(RAW-q@RAW)**2)
    v=np.sqrt(q)*(RAW-q@RAW)/sigma
    A=E*np.sqrt(q)
    projected=v-A.T@np.linalg.solve(A@A.T,A@v)
    c=np.sqrt(projected@projected);s=np.sqrt(1-c*c);u=projected/c
    # Algebraic complex extension uses transpose, not conjugate transpose,
    # solely for complex-step differentiation of the real smooth formulas.
    return np.r_[d,s,sigma,u]


def derivative(t):
    return np.column_stack([np.imag(row_geometry(np.asarray(t,dtype=complex)+1e-25j*np.eye(2)[i]))/1e-25 for i in range(2)])


def two_row_checks():
    J=derivative([0.,0.])
    exact=np.array([[5/17,5/17],[-42/(61*np.sqrt(2)),42/(61*np.sqrt(2))]])
    close(J[:2],exact,'analytic intrinsic Jacobian',tol=2e-13)
    close(np.linalg.det(J[:2]),420/(1037*np.sqrt(2)),'exact nonzero Jacobian determinant',tol=2e-13)
    close(J[2],0,'proxy sigma first derivative vanishes only at center',tol=2e-13)
    constant_tangent=np.ones(2)/np.sqrt(2)
    normal=np.array([-1.,1.])/np.sqrt(2)
    close(J[1]@constant_tangent,0,'constant critical scalar tangent')
    close(J[0]@constant_tangent,5*np.sqrt(2)/17,'reference variation on critical tangent')
    close(J[0]@normal,0,'reference first-order constant normal direction')
    close(J[1]@normal,42/61,'normal critical derivative')
    check(np.linalg.norm(J[3:]@constant_tangent)>.1,'unit axis changes on critical tangent')
    rows=[];min_det=np.inf;min_sv=np.inf;projection_identity_error=0.
    for t0 in np.linspace(-.03,.03,13):
        for t1 in np.linspace(-.03,.03,13):
            geometry=row_geometry([t0,t1]);d,s,sigma=geometry[:3]
            probs=np.array([.2+t0,.4,.6,.8+t1])
            q=np.array([1-d,1-d,d,d])/2
            hh=np.array([0.,0.,1.,1.])-.8*probs-.1
            close(q@hh,0,'two-state flow centered potential')
            identity=(q@(RAW*hh))/(sigma*np.sqrt(q@(hh*hh)))
            close(identity,s,'two-state critical scalar versus projector',tol=2e-13)
            projection_identity_error=max(projection_identity_error,abs(identity-s))
            close(sigma*sigma,1-169/610*(2*d-1)**2,'raw proxy normalization identity')
            jac=derivative([t0,t1])
            determinant=np.linalg.det(jac[:2]);singular=np.linalg.svd(jac[:2],compute_uv=False)[-1]
            check(determinant>0 and singular>0,'population grid intrinsic rank two')
            min_det=min(min_det,determinant);min_sv=min(min_sv,singular)
            # A separate real centered difference checks the complex-step implementation.
            finite=np.column_stack([(row_geometry(np.array([t0,t1])+1e-5*np.eye(2)[i])-row_geometry(np.array([t0,t1])-1e-5*np.eye(2)[i]))/(2e-5) for i in range(2)])
            close(jac,finite,'independent centered difference of full geometry',tol=2e-8)
            fisher=np.array([1/(probs[0]*(1-probs[0])),1/(probs[3]*(1-probs[3]))])
            check(np.min(fisher)>0,'both rows separately identifiable')
            rows.append([t0,t1,d,s,sigma,determinant,singular])
    target=1/np.sqrt(2);curve=[]
    for t0 in np.linspace(-.025,.025,11):
        t1=brentq(lambda x:row_geometry([t0,x])[1]-target,-.03,.03,xtol=2e-14,rtol=1e-14)
        geometry=row_geometry([t0,t1]);jac=derivative([t0,t1])
        close(geometry[1],target,'population exact constant-critical level curve',tol=2e-13)
        implicit_tangent=np.array([1.,-jac[1,0]/jac[1,1]])
        close(jac[1]@implicit_tangent,0,'implicit-function tangent')
        check(abs(jac[0]@implicit_tangent)>.4,'reference changes on exact critical curve')
        curve.append({'t0':float(t0),'t1':float(t1),'d1':float(geometry[0]),'s':float(geometry[1]),
                      'sigma':float(geometry[2]),'u':geometry[3:].tolist(),
                      'curve_slope':float(implicit_tangent[1])})
    check(np.ptp([x['d1'] for x in curve])>.02,'constant-critical curve q variation is nontrivial')
    check(np.max(np.linalg.norm(np.array([x['u'] for x in curve])-row_geometry([0,0])[3:],axis=1))>.001,'constant-critical curve axis variation is nontrivial')
    arr=np.array(rows)
    return {'origin_geometry':row_geometry([0,0]).tolist(),'origin_full_jacobian':J.tolist(),
            'origin_intrinsic_jacobian_exact':exact.tolist(),'origin_intrinsic_determinant':float(np.linalg.det(exact)),
            'origin_axis_derivative_constant_s_direction':(J[3:]@constant_tangent).tolist(),
            'grid_points':len(rows),'grid_min_intrinsic_determinant':float(min_det),'grid_min_intrinsic_singular_value':float(min_sv),
            'grid_range_d1_s_sigma':{'lower':arr[:,2:5].min(axis=0).tolist(),'upper':arr[:,2:5].max(axis=0).tolist()},
            'max_projection_identity_error':float(projection_identity_error),'constant_critical_curve':curve,
            'rank_scope':'Exact rank two is proved at the origin; the surrounding grid is numerical evidence, not a global injectivity theorem.'}


def main():
    relative=['joint_regime_varying_q_2026-10-14/anisotropic_transfer.md',
              'joint_regime_varying_q_2026-10-14/anisotropic_transfer_checks.py',
              'joint_regime_varying_q_2026-10-14/anisotropic_transfer_checks.json',
              'calibration_robustness_2026-10-14/normal_hard_pair_same_family.md',
              'geometry_certification_2026-10-14/geometry_safe_transfer.md']
    protected={str(ROOT.parent/p):sha(ROOT.parent/p) for p in relative}
    multipliers=multiplier_checks();two_rows=two_row_checks()
    for path,digest in protected.items():check(sha(Path(path))==digest,'prior immutable source unchanged')
    result={'status':'passed','date':'2026-10-15','checks':COUNT,'source_sha256':sha(Path(__file__)),
            'proof_sha256':sha(ROOT/'reduction_theorem.md'),'max_numeric_absolute_error':MAX_ERROR,
            'multipliers':multipliers,'two_row_geometry':two_rows,'prior_sources_unchanged':protected,
            'environment_observations_generated':0,'policy_training_runs':0,
            'scope':['Multiplier derivatives hold the transition model fixed; evaluating the derivative along a hard family is a separate operation.',
                     'Pointwise KKT sensitivity does not automatically imply the prior uniform unknown-q deployment theorem.',
                     'Fixed-model endpoint SOCP exactness is an optimizer/Pareto claim; arbitrary deployed policies still need full-correlation certification.',
                     'The two-row model has local intrinsic dimension two, not a redundant reparameterization.',
                     'No novelty, empirical coverage, sampling-efficiency improvement or global rank-two theorem is claimed.']}
    (ROOT/'reduction_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':COUNT,'max_numeric_absolute_error':MAX_ERROR,
                      'MP_relative_error':multipliers['max_relative_KKT_or_derivative_error'],
                      'origin_rank2_det':two_rows['origin_intrinsic_determinant'],'new_observations':0}))


if __name__=='__main__':main()
