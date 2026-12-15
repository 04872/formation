"""Check negated pointwise claims over the reals via libz3's SMT-LIB interface."""
import ctypes as ct
from ctypes.util import find_library


def query(text):
    lib = ct.CDLL(find_library('z3'))
    lib.Z3_mk_config.restype = ct.c_void_p
    lib.Z3_mk_context.argtypes = [ct.c_void_p]
    lib.Z3_mk_context.restype = ct.c_void_p
    lib.Z3_eval_smtlib2_string.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.Z3_eval_smtlib2_string.restype = ct.c_char_p
    lib.Z3_del_config.argtypes = [ct.c_void_p]
    lib.Z3_del_context.argtypes = [ct.c_void_p]
    config = lib.Z3_mk_config()
    ctx = lib.Z3_mk_context(config)
    lib.Z3_del_config(config)
    try:
        return lib.Z3_eval_smtlib2_string(ctx,text.encode()).decode().strip()
    finally:
        lib.Z3_del_context(ctx)


def main():
    variables = 'w v a z l g r d b s k'
    prelude = '(set-logic QF_NRA)\n' + ''.join(
        f'(declare-const {name} Real)\n' for name in variables.split())
    prelude += """
    (define-fun pos ((x Real)) Real (ite (> x 0) x 0))
    (define-fun P () Real (pos (+ w (* g v))))
    (define-fun M () Real (pos (- w (* g v))))
    (define-fun closing () Real (pos (- (* (- l a) w) (* z v))))
    (assert (<= (+ (* a a) (* z z)) 1))
    (assert (> l 1))
    (assert (> g 0))
    """
    checks = {
        'default closing bound': '(and (= l 2) (= g 1) (> closing (* 3 (+ P M))))',
        'critical slope bound': '''(and (>= (* g g (- (* l l) 1)) 1)
            (> (* z z) (* g g (- l a) (- l a))))''',
        'general closing bound': '''(and (<= (* z z) (* g g (- l a) (- l a)))
            (> closing (* (+ l 1) (+ P M))))''',
        'subcritical example': '(and (= l 2) (= g (/ 1 2)) (= w (- g)) (= v 1) (= (+ P M) 0) (> closing 0))',
        'exit geometry': '(and (> d 0) (> r 0) (< (* l l d d) (* (- r d) (- r d))) (<= r (* (+ l 1) d)))',
        'small distance split': '(and (> b 0) (>= (+ s d) b) (< (* 2 (+ l 1) d) b) (< (* 2 (- s (* l d))) b))',
        'velocity ball': '(and (> k 0) (> r k) (<= (+ (* w w) (* v v)) (* r r)) (>= (* k v) (* r r)))',
        'both active': '(and (= g 1) (> v 0) (> P 0) (> M 0))',
        'both inactive': '(and (= g 1) (> v 0) (= P 0) (= M 0))',
    }
    for name, claim in checks.items():
        result = query(prelude+f'(assert {claim})(check-sat-using qfnra-nlsat)')
        print(name, result)
        expected = 'sat' if name in ('both active','both inactive','subcritical example') else 'unsat'
        if result != expected:
            raise ArithmeticError(name)


if __name__ == '__main__':
    main()
