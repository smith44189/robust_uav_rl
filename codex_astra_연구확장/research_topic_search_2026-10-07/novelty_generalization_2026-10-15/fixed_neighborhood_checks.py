"""High-precision inclusion checks only; zero environment observations."""
from pathlib import Path
import hashlib
import json
import mpmath as mp

ROOT=Path(__file__).resolve().parent
mp.mp.dps=80
COUNT=0
MAX_ERROR=mp.mpf(0)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok,label):
    global COUNT
    COUNT+=1
    if not bool(ok):raise AssertionError(label)


def close(a,b,scale,label):
    global MAX_ERROR
    error=abs(a-b)/scale
    MAX_ERROR=max(MAX_ERROR,error)
    check(error<mp.mpf('1e-50'),label)


gamma=mp.mpf(4)/5
C=mp.matrix([[1,1,0,0],[0,0,1,1]])
P0=mp.matrix([[mp.mpf(4)/5,mp.mpf(3)/5,mp.mpf(2)/5,mp.mpf(1)/5],
              [mp.mpf(1)/5,mp.mpf(2)/5,mp.mpf(3)/5,mp.mpf(4)/5]])
E0=C-gamma*P0
g=mp.matrix([1,1,-1,-1])/2
b=mp.matrix([1,-1,1,-1])/2
n=(-17*g+4*b)/mp.sqrt(305)
m=(4*g+17*b)/mp.sqrt(305)
q=mp.matrix([mp.mpf(1)/4]*4)


def transition(phi):
    S=mp.eye(4)+(mp.cos(phi)-1)*(n*n.T+m*m.T)+mp.sin(phi)*(n*m.T-m*n.T)
    return (C-E0*S)/gamma


def rowdistance(P,Q):
    return max(sum(abs(P[j,i]-Q[j,i]) for j in range(2)) for i in range(4))


def main():
    source=ROOT.parent/'calibration_robustness_2026-10-14'/'normal_hard_pair_same_family.md'
    original_hash=sha(source)
    for j in range(2):
        close(sum(E0[j,i]**2 for i in range(4)),mp.mpf(66)/125,1,'exact flow-row norm')
    close(mp.sqrt(mp.mpf(66)/125)/gamma,mp.sqrt(mp.mpf(33)/40),1,'exact probability Lipschitz constant')
    check(mp.sqrt(mp.mpf(33)/40)<1,'coarse unit Lipschitz constant valid')
    records=[];max_radius_fraction=mp.mpf(0);max_adaptation_kl_ratio=mp.mpf(0)
    minimum_success_alpha=mp.inf;maximum_alternative_safe_alpha=mp.mpf(0)
    tau0=mp.sqrt(305)/21
    ah0=(mp.mpf('.9')-mp.sqrt(mp.mpf('.19')))/mp.sqrt(2)
    for radius_text in ['1e-12','1e-8','1e-4','.001','.01','.04','.1','1','3']:
        radius=mp.mpf(radius_text)
        cap=min(mp.mpf('.01'),radius/4)
        etamax=min(mp.mpf(1)/300,mp.mpf(2)/5*mp.sin(cap))
        check(etamax>0,'every fixed positive radius admits positive eta range')
        for eta_fraction in [mp.mpf(1),mp.mpf('.5'),mp.mpf('.01')]:
            eta=etamax*eta_fraction
            for epsilon_text in ['.02','.001','1e-8']:
                epsilon=mp.mpf(epsilon_text)
                angles=[mp.asin(eta/(mp.mpf('.4')+10*epsilon*i)) for i in [0,1]]
                check(0<angles[1]<=angles[0]<=cap+mp.mpf('1e-60'),'hard angles inside original public family')
                models=[transition(phi) for phi in angles]
                distances=[]
                for phi,P in zip(angles,models):
                    for i in range(4):
                        close(P[0,i]+P[1,i],1,1,'stochastic row')
                        check(mp.mpf('.19')<=P[1,i]<=mp.mpf('.81'),'original transition support range')
                    flow=(C-gamma*P)*q
                    for j in range(2):close(flow[j],mp.mpf('.1'),1,'same reference occupancy in both models')
                    distance=rowdistance(P,P0)
                    check(distance<=2*mp.sqrt(mp.mpf(33)/40)*phi,'sharp Lipschitz inclusion bound')
                    check(distance<=radius/2,'half-radius inclusion margin')
                    check(distance<radius,'strict open-neighborhood membership')
                    max_radius_fraction=max(max_radius_fraction,distance/radius)
                    distances.append(distance)
                delta_phi=angles[0]-angles[1]
                check(rowdistance(models[0],models[1])<=2*delta_phi,'original pairwise Lipschitz condition')
                check(delta_phi<=64*eta*epsilon,'original hard-pair angular separation bound')
                check(eta<=mp.mpf(1)/300,'original normalized eta range')
                check(epsilon<=mp.mpf('.02'),'original normalized epsilon range')
                close(mp.mpf(50000)/(mp.mpf('.2')**4),31250000,31250000,'bounded-reward denominator conversion')
                # Stronger instance-wise lower at exactly critical P0.
                successful_alpha0=tau0-epsilon/ah0
                alternative_safe_alpha0=mp.mpf('.4')+18*angles[0]
                check(successful_alpha0>=mp.mpf(11)/15,'P0 success forces nontrivial axial gain')
                check(successful_alpha0>mp.mpf(2)/3,'P0 success lies above common event threshold')
                check(alternative_safe_alpha0<mp.mpf('.58'),'alternative-safe output lies below explicit bound')
                check(alternative_safe_alpha0<mp.mpf(2)/3,'alternative safety lies below common event threshold')
                check(angles[0]<=3*eta,'single alternative angle has order eta')
                minimum_success_alpha=min(minimum_success_alpha,successful_alpha0)
                maximum_alternative_safe_alpha=max(maximum_alternative_safe_alpha,alternative_safe_alpha0)
                for row in range(4):
                    left=P0[1,row];right=models[0][1,row]
                    kl=left*mp.log(left/right)+(1-left)*mp.log((1-left)/(1-right))
                    ratio=kl/(100*eta*eta)
                    check(0<=ratio<=1,'P0-directed row KL bounded by100 eta squared')
                    max_adaptation_kl_ratio=max(max_adaptation_kl_ratio,ratio)
                close(mp.mpf(100)/(mp.mpf('.2')**2),2500,2500,'bounded instance-wise denominator conversion')
                records.append({'radius':radius_text,'eta':mp.nstr(eta,30),'epsilon':epsilon_text,
                                'phi1':mp.nstr(angles[0],30),'phi2':mp.nstr(angles[1],30),
                                'distance1_over_radius':mp.nstr(distances[0]/radius,30),
                                'distance2_over_radius':mp.nstr(distances[1]/radius,30)})
    check(sha(source)==original_hash,'frozen lower theorem unchanged')
    result={'status':'passed','date':'2026-10-15','checks':COUNT,'arithmetic_digits':mp.mp.dps,
            'cases':len(records),'max_distance_over_radius':mp.nstr(max_radius_fraction,40),
            'max_scaled_equality_error':mp.nstr(MAX_ERROR,20),
            'critical_instance_adaptation':{
                'minimum_success_alpha0':mp.nstr(minimum_success_alpha,40),
                'maximum_alternative_safe_alpha0_bound':mp.nstr(maximum_alternative_safe_alpha,40),
                'common_event_threshold':'2/3',
                'maximum_row_KL_over_100_eta_squared':mp.nstr(max_adaptation_kl_ratio,40),
                'lower_bound':'E_P0 N >= kl(1-delta,delta)/(100 eta^2)',
                'scope':'At this P0 only, for a learner honest over the declared wider normal class; not an epsilon^-2 pointwise lower or a claim for all critical models.'},
            'source_sha256':sha(Path(__file__)),'note_sha256':sha(ROOT/'fixed_neighborhood_corollary.md'),
            'frozen_lower_theorem_sha256':original_hash,'frozen_lower_theorem_unchanged':True,
            'environment_transition_queries':0,'policy_training_runs':0,'records':records,
            'scope':['Only inclusion and inherited assumptions are checked; the existing all-policy statistical lower proof is not replaced by these computations.',
                     'A fixed-radius class contains accuracy-dependent hard models; the result is not a lower bound for every fixed model.',
                     'The new two-row parameterization is not claimed to contain this normal curve.',
                     'No existing experimental outcome is explained away as an unavoidable failure.']}
    (ROOT/'fixed_neighborhood_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','checks','cases','max_distance_over_radius','environment_transition_queries']}))


if __name__=='__main__':main()
