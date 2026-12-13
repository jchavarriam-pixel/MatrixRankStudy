"""Define time and reliability designs, deterministic case identities and independent spectral diagnostics."""
from pathlib import Path
import hashlib
import itertools
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
METHODS = {
    'M1': 'NumPy matrix_rank',
    'M10': 'RankQR GEQP3',
    'M11': 'RankQR GEQP3RK BLAS3',
    'M14': 'RankGram SYRK DPSTRF',
    'M17': 'RankLU multistart con respaldo QR',
    'M21': 'RankGram con respaldo QR',
}
PARAMETRIC = {'gaussian', 'latms_rank_deficient', 'column_permuted'}
PROFILES = ('separado', 'gram_debil', 'gram_fuerte',
            'umbral_debajo', 'umbral_cerca', 'umbral_encima')


def default_plan():
    """Return the default design. Use the distributed JSON for replication."""
    return dict(schema=1, repetitions=4, warmup=2, threads=1, timeout_seconds=120,
        temporal=dict(seed=20260922, sessions=3, matrices=30,
            methods=['M1', 'M10', 'M11', 'M17', 'M21'],
            shapes=[[400,400],[700,700],[1500,1500],[500,2000],[2000,500]],
            fractions=[.1,.5,.9,1.], families=['gaussian','latms_rank_deficient',
                'column_permuted','latms_geometric','random_gaussian_full','grcar']),
        fiabilidad=dict(seed=20260923, sessions=1, matrices=10,
            methods=['M1','M10','M14','M17','M21'],
            shapes=[[200,200],[700,700],[200,700],[700,200]],
            fractions=[.1,.5,.9,1.], profiles=list(PROFILES),
            layouts=['diagonal_permutada','densa_ortogonal'], scales=[1.,1e-8,1e8]))


def validate(plan):
    """Check the additional design before allocating matrices."""
    if plan.get('schema') != 1:
        raise ValueError('Versión de plan desconocida.')
    for key in ('repetitions','threads'):
        if not isinstance(plan[key], int) or plan[key] < 1:
            raise ValueError(f'{key} debe ser entero positivo.')
    if plan['warmup'] < 0 or plan['timeout_seconds'] <= 0:
        raise ValueError('Calentamiento no negativo y límite de llamada positivo.')
    import math
    if not math.isfinite(plan['timeout_seconds']):
        raise ValueError('Límite de llamada finito.')
    for kind in ('temporal','fiabilidad'):
        part=plan[kind]
        if min(part['matrices'],part['sessions']) < 1 or part['seed'] < 0:
            raise ValueError('Cantidades positivas y semilla no negativa.')
        if not part['shapes'] or not part['methods'] or not part['fractions']:
            raise ValueError('Faltan formas, métodos o fracciones.')
        if len(set(part['methods'])) != len(part['methods']) or 'M1' not in part['methods'] or set(part['methods'])-set(METHODS):
            raise ValueError('Métodos únicos y conocidos, incluyendo M1.')
        if len(set(map(tuple,part['shapes']))) != len(part['shapes']):
            raise ValueError('No repita dimensiones.')
        if any(min(m,n)<2 for m,n in part['shapes']):
            raise ValueError('Dimensiones de al menos 2.')
        if len(set(part['fractions'])) != len(part['fractions']) or any(not 0<f<=1 for f in part['fractions']):
            raise ValueError('Fracciones únicas en (0,1].')
    from matrices_literatura import FAMILIES
    if not plan['temporal']['families'] or set(plan['temporal']['families'])-set(FAMILIES):
        raise ValueError('Familias temporales desconocidas o vacías.')
    r=plan['fiabilidad']
    if not r['profiles'] or set(r['profiles'])-set(PROFILES):
        raise ValueError('Perfil espectral desconocido o vacío.')
    if not r['layouts'] or set(r['layouts'])-{'diagonal_permutada','densa_ortogonal'}:
        raise ValueError('Construcción espectral desconocida o vacía.')
    if 1. not in r['scales'] or any(x<=0 or not math.isfinite(x) for x in r['scales']):
        raise ValueError('Escalas positivas finitas incluyendo 1.')
    for key, part in [('families',plan['temporal']),('profiles',r),('layouts',r),('scales',r)]:
        if len(set(part[key])) != len(part[key]):
            raise ValueError(f'Valores duplicados: {key}.')


def digest(value):
    """Hash a canonical case description for reproducible pairing."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',',':')).encode()).hexdigest()


def base_cases(plan, kind):
    """Enumerate seeded bases before applying the scale factors."""
    part=plan[kind]
    for m,n in part['shapes']:
        families=part['families'] if kind=='temporal' else part['profiles']
        for family in families:
            fractions=part['fractions'] if kind!='temporal' or family in PARAMETRIC else [1.]
            layouts=['literatura'] if kind=='temporal' else part['layouts']
            for fraction,layout,sample in itertools.product(fractions,layouts,range(1,part['matrices']+1)):
                key=[kind,part['seed'],m,n,family,fraction,layout,sample]
                identifier=digest(key)
                yield dict(base_id=identifier,kind=kind,m=m,n=n,family=family,
                    fraction=fraction,layout=layout,sample=sample,
                    seed=str(int(identifier[:16],16)),ideal=max(1,round(fraction*min(m,n))))


def sizes(plan):
    """Count configurations, sessions, matrices and measurement calls."""
    out={}
    for kind in ('temporal','fiabilidad'):
        bases=sum(1 for _ in base_cases(plan,kind))
        part=plan[kind]
        scales=1 if kind=='temporal' else len(part['scales'])
        out[kind]=dict(bases=bases,matrices=bases*scales,sessions=part['sessions'],
            blocks=bases*scales*part['sessions'],
            calls=bases*scales*part['sessions']*len(part['methods'])*plan['repetitions'])
    return out


def spectral_values(case):
    """Construct the ideal spectrum for the requested threshold profile."""
    import numpy as np
    p=min(case['m'],case['n']);r=case['ideal'];q=max(case['m'],case['n'])
    eps=np.finfo(float).eps
    values=np.zeros(p)
    if case['family']=='separado':
        values[:r]=np.geomspace(1.,1e-4,r) if r>1 else [1.]
    else:
        level={'gram_debil':.1*np.sqrt(p*eps), 'gram_fuerte':10*np.sqrt(p*eps),
               'umbral_debajo':.1*q*eps, 'umbral_cerca':q*eps,
               'umbral_encima':10*q*eps}[case['family']]
        values[:r]=1.
        if r>1:
            values[max(1,r//2):r]=level
    return values


def build_base(case):
    """Build one unscaled matrix so all scales share the same realization."""
    import numpy as np
    if case['kind']=='temporal':
        from experimento_10_matrices import make_trial_matrix
        return make_trial_matrix(case['family'],case['m'],case['n'],case['ideal'],int(case['seed'])),None
    s=spectral_values(case)
    rng=np.random.default_rng(int(case['seed']));m,n=case['m'],case['n'];p=min(m,n)
    if case['layout']=='diagonal_permutada':
        A=np.zeros((m,n));A[np.arange(p),np.arange(p)]=s
        A=A[rng.permutation(m),:][:,rng.permutation(n)]
    else:
        U,_=np.linalg.qr(rng.standard_normal((m,p)),mode='reduced')
        V,_=np.linalg.qr(rng.standard_normal((n,p)),mode='reduced')
        A=(U*s)@V.T
    return np.asarray(A,order='F'),s


def reference(A, spectrum, scale):
    """Compare GESDD and GESVD ranks outside timing and flag near-threshold spectra."""
    import numpy as np
    from scipy.linalg import svd
    q=max(A.shape);eps=np.finfo(float).eps
    nominal=spectrum*scale;nominal_tau=q*eps*float(nominal.max())

    # Use the same input for two numerical diagnostics outside the timer.
    one=svd(A,compute_uv=False,lapack_driver='gesdd',check_finite=False)
    two=svd(A,compute_uv=False,lapack_driver='gesvd',check_finite=False)
    tau=q*eps*float(one[0]);tau2=q*eps*float(two[0])
    r1=int((one>tau).sum());r2=int((two>tau2).sum())
    distance=min(float(np.min(np.abs(one-tau))/tau),float(np.min(np.abs(two-tau2))/tau2))
    nominal_margin=float(np.min(np.abs(nominal-nominal_tau))/nominal_tau)
    clear=r1==r2 and min(distance,nominal_margin)>.25
    return dict(numeric_rank=r1,gesdd_rank=r1,gesvd_rank=r2,tau=tau,
        nominal_numeric_rank=int((nominal>nominal_tau).sum()),
        margin_relative=distance,nominal_margin_relative=nominal_margin,
        driver_difference=float(np.max(np.abs(one-two))),
        reference_status='SEPARADA' if clear else 'FRONTERIZA',
        criterion='q*eps*sigma_max; dos drivers float64, no certificación exacta')
