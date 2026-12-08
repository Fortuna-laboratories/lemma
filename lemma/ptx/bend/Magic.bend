# Division by a constant through a magic multiplier (Granlund and Montgomery), proved once.
#
# nvcc writes x / d, for a constant d, as (x * M) >> (32 + s). That is floor(x M / S) with
# S = 2^(32+s). If M d = S + e and e A <= S, then floor(a M / S) = floor(a / d) for every
# a < A. Nothing here computes with S or M: the two premises about the constants are
# checked by Python on the numbers, as Lemma's sz_ facts are.
import Base
import ../../../lemma/bend/Lemmas.bend as Lem
import ./NatLt.bend as Lt
import ./NatLe.bend as Le
import ./NatRing.bend as Ring

law ae_lt:
  for +a: Nat
  for +e: Nat
  for +A: Nat
  for +S: Nat
  for ha: {Nat.is_lt(a, A) == True{} : Bool}
  for hp2: {Nat.is_le(Nat.mul(A, e), S) == True{} : Bool}
  for hp3: {Nat.is_lt(0n, S) == True{} : Bool}
  {Nat.is_lt(Nat.mul(a, e), S) == True{} : Bool}

def ae_lt(a, e, A, S, ha, hp2, hp3):
  match e:
    case 0n:
      Le.eq_lt(Nat.mul(a, 0n), 0n, S, Ring.mul_zero_r(a), hp3)
    case 1n+ep:
      Le.lt_le_trans(Nat.mul(a, 1n+ep), Nat.mul(A, 1n+ep), S, Lt.lt_mul(a, A, ep, ha), hp2)

law magic:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~f_floor: @x: Nat -> @D: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, D), x) == True{} : Bool} -> {Nat.is_lt(x, Nat.mul(1n+q, D)) == True{} : Bool} -> {io(0n, x, D) == q : Nat}
  for ~f_qr: @k: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, k, 1n+b), 1n+b), io(1n, k, 1n+b)) == k : Nat}
  for ~f_modlt: @k: Nat -> @b: Nat -> {Nat.is_lt(io(1n, k, 1n+b), 1n+b) == True{} : Bool}
  for +M: Nat
  for +dp: Nat
  for +S: Nat
  for +e: Nat
  for +A: Nat
  for +hp1: {Nat.mul(M, 1n+dp) == Nat.add(S, e) : Nat}
  for +hp2: {Nat.is_le(Nat.mul(A, e), S) == True{} : Bool}
  for +hp3: {Nat.is_lt(0n, S) == True{} : Bool}
  for +a: Nat
  for +ha: {Nat.is_lt(a, A) == True{} : Bool}
  {io(0n, Nat.mul(a, M), S) == io(0n, a, 1n+dp) : Nat}

def magic(io, f_floor, f_qr, f_modlt, M, dp, S, e, A, hp1, hp2, hp3, a, ha):
  +Q = io(0n, a, 1n+dp)
  +R = io(1n, a, 1n+dp)
  +Qd = Nat.mul(Q, 1n+dp)
  +aM = Nat.mul(a, M)
  +aS = Nat.mul(a, S)
  +ae = Nat.mul(a, e)
  # (a M) 1n+dp == a S + a e
  +key = Equal.trans(Nat, Nat.mul(aM, 1n+dp), Nat.mul(a, Nat.mul(M, 1n+dp)), Nat.add(aS, ae),
           Ring.mul_assoc(a, M, 1n+dp),
           Equal.trans(Nat, Nat.mul(a, Nat.mul(M, 1n+dp)), Nat.mul(a, Nat.add(S, e)), Nat.add(aS, ae),
             Equal.cong(Nat, Nat, v => Nat.mul(a, v), Nat.mul(M, 1n+dp), Nat.add(S, e), hp1),
             Ring.mul_add(a, S, e)))
  +qr = f_qr(a, dp)
  # lower: (Q S) 1n+dp == (Q 1n+dp) S <= a S <= a S + a e == (a M) 1n+dp
  +swapA = Equal.trans(Nat, Nat.mul(Nat.mul(Q, S), 1n+dp), Nat.mul(Q, Nat.mul(S, 1n+dp)), Nat.mul(Qd, S),
             Ring.mul_assoc(Q, S, 1n+dp),
             Equal.trans(Nat, Nat.mul(Q, Nat.mul(S, 1n+dp)), Nat.mul(Q, Nat.mul(1n+dp, S)), Nat.mul(Qd, S),
               Equal.cong(Nat, Nat, v => Nat.mul(Q, v), Nat.mul(S, 1n+dp), Nat.mul(1n+dp, S), Ring.mul_comm(S, 1n+dp)),
               Equal.sym(Nat, Nat.mul(Qd, S), Nat.mul(Q, Nat.mul(1n+dp, S)), Ring.mul_assoc(Q, 1n+dp, S))))
  +qd_le = Le.le_eq(Qd, Nat.add(Qd, R), a, Le.le_add_r(Qd, R), qr)
  +lower_d = Le.eq_le(Nat.mul(Nat.mul(Q, S), 1n+dp), Nat.mul(Qd, S), Nat.mul(aM, 1n+dp), swapA,
               Le.le_trans(Nat.mul(Qd, S), aS, Nat.mul(aM, 1n+dp), Le.le_mul(Qd, a, S, qd_le),
                 Le.le_eq(aS, Nat.add(aS, ae), Nat.mul(aM, 1n+dp), Le.le_add_r(aS, ae),
                   Equal.sym(Nat, Nat.mul(aM, 1n+dp), Nat.add(aS, ae), key))))
  +lower = Le.le_cancel(Nat.mul(Q, S), aM, dp, lower_d)
  # upper: (a M) 1n+dp == a S + a e < a S + S == (1 + a) S <= ((1 + Q) 1n+dp) S == ((1 + Q) S) 1n+dp
  +X = Nat.mul(Nat.mul(1n+Q, S), 1n+dp)
  +swapB = Equal.trans(Nat, Nat.mul(Nat.mul(1n+Q, 1n+dp), S), Nat.mul(1n+Q, Nat.mul(1n+dp, S)), X,
             Ring.mul_assoc(1n+Q, 1n+dp, S),
             Equal.trans(Nat, Nat.mul(1n+Q, Nat.mul(1n+dp, S)), Nat.mul(1n+Q, Nat.mul(S, 1n+dp)), X,
               Equal.cong(Nat, Nat, v => Nat.mul(1n+Q, v), Nat.mul(1n+dp, S), Nat.mul(S, 1n+dp), Ring.mul_comm(1n+dp, S)),
               Equal.sym(Nat, X, Nat.mul(1n+Q, Nat.mul(S, 1n+dp)), Ring.mul_assoc(1n+Q, S, 1n+dp))))
  # 1 + a == 1 + (Q 1n+dp + R) <= 1 + (dp + Q 1n+dp) == (1 + Q) 1n+dp
  +r_le = Le.lt_succ_le(R, dp, f_modlt(a, dp))
  +inner = Le.le_eq(Nat.add(Qd, R), Nat.add(Qd, dp), Nat.add(dp, Qd), Le.le_add_both(Qd, R, dp, r_le), Lem.add_comm(Qd, dp))
  +succ_le = Le.eq_le(1n+a, 1n+Nat.add(Qd, R), Nat.mul(1n+Q, 1n+dp),
               Equal.cong(Nat, Nat, v => 1n+v, a, Nat.add(Qd, R), Equal.sym(Nat, Nat.add(Qd, R), a, qr)), inner)
  +step = Lt.lt_eq(Nat.add(aS, ae), Nat.add(aS, S), Nat.mul(1n+a, S), Lt.lt_add_both(aS, ae, S, ae_lt(a, e, A, S, ha, hp2, hp3)),
            Lem.add_comm(aS, S))
  +upper_d = Le.eq_lt(Nat.mul(aM, 1n+dp), Nat.add(aS, ae), X, key,
               Le.lt_le_trans(Nat.add(aS, ae), Nat.mul(1n+a, S), X, step,
                 Le.le_eq(Nat.mul(1n+a, S), Nat.mul(Nat.mul(1n+Q, 1n+dp), S), X, Le.le_mul(1n+a, Nat.mul(1n+Q, 1n+dp), S, succ_le), swapB)))
  +upper = Le.lt_cancel(aM, Nat.mul(1n+Q, S), dp, upper_d)
  f_floor(aM, S, Q, lower, upper)

# nvcc's form of the same division: the high word of a M (a // W, W = 2^32), then a shift
# by P = 2^s. Through f_divdiv it is a M // (W P), and with S = W P the law above gives
# a // d. Both nvcc's unsigned multiplier and its signed one (once the dividend is added
# back, bitproof.py's f_mulhis) reach this form.
law magic_hi:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~f_floor: @x: Nat -> @D: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, D), x) == True{} : Bool} -> {Nat.is_lt(x, Nat.mul(1n+q, D)) == True{} : Bool} -> {io(0n, x, D) == q : Nat}
  for ~f_qr: @k: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, k, 1n+b), 1n+b), io(1n, k, 1n+b)) == k : Nat}
  for ~f_modlt: @k: Nat -> @b: Nat -> {Nat.is_lt(io(1n, k, 1n+b), 1n+b) == True{} : Bool}
  for ~f_divdiv: @x: Nat -> @b: Nat -> @c: Nat -> {io(0n, io(0n, x, b), c) == io(0n, x, Nat.mul(b, c)) : Nat}
  for +M: Nat
  for +dp: Nat
  for +W: Nat
  for +P: Nat
  for +S: Nat
  for +e: Nat
  for +A: Nat
  for +hs: {Nat.mul(W, P) == S : Nat}
  for +hp1: {Nat.mul(M, 1n+dp) == Nat.add(S, e) : Nat}
  for +hp2: {Nat.is_le(Nat.mul(A, e), S) == True{} : Bool}
  for +hp3: {Nat.is_lt(0n, S) == True{} : Bool}
  for +a: Nat
  for +ha: {Nat.is_lt(a, A) == True{} : Bool}
  {io(0n, io(0n, Nat.mul(a, M), W), P) == io(0n, a, 1n+dp) : Nat}

def magic_hi(io, f_floor, f_qr, f_modlt, f_divdiv, M, dp, W, P, S, e, A, hs, hp1, hp2, hp3, a, ha):
  +aM = Nat.mul(a, M)
  Equal.trans(Nat, io(0n, io(0n, aM, W), P), io(0n, aM, Nat.mul(W, P)), io(0n, a, 1n+dp),
    f_divdiv(aM, W, P),
    Equal.trans(Nat, io(0n, aM, Nat.mul(W, P)), io(0n, aM, S), io(0n, a, 1n+dp),
      Equal.cong(Nat, Nat, v => io(0n, aM, v), Nat.mul(W, P), S, hs),
      magic(~io, ~f_floor, ~f_qr, ~f_modlt, M, dp, S, e, A, hp1, hp2, hp3, a, ha)))

# For generated certificates, which import this file and not Lemmas.bend.
law add_zero_r:
  for +a: Nat
  {Nat.add(a, 0n) == a : Nat}

def add_zero_r(a):
  Lem.add_zero_r(a)

# A quotient with a part its divisor divides: (Y c + R) // c == Y + R // c (c = 1 + cp),
# from f_floor at Y + R // c, through R == (R // c) c + R % c and R % c < c. bitproof.py
# takes such a part out of a quotient as ints.div does (nvcc's add-back division).
law div_add_mul:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~f_floor: @x: Nat -> @D: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, D), x) == True{} : Bool} -> {Nat.is_lt(x, Nat.mul(1n+q, D)) == True{} : Bool} -> {io(0n, x, D) == q : Nat}
  for ~f_qr: @k: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, k, 1n+b), 1n+b), io(1n, k, 1n+b)) == k : Nat}
  for ~f_modlt: @k: Nat -> @b: Nat -> {Nat.is_lt(io(1n, k, 1n+b), 1n+b) == True{} : Bool}
  for +Y: Nat
  for +R: Nat
  for +cp: Nat
  {io(0n, Nat.add(Nat.mul(Y, 1n+cp), R), 1n+cp) == Nat.add(Y, io(0n, R, 1n+cp)) : Nat}

def div_add_mul(io, f_floor, f_qr, f_modlt, Y, R, cp):
  +Q = io(0n, R, 1n+cp)
  +M = io(1n, R, 1n+cp)
  +Yc = Nat.mul(Y, 1n+cp)
  +Qc = Nat.mul(Q, 1n+cp)
  +x = Nat.add(Yc, R)
  +YQc = Nat.mul(Nat.add(Y, Q), 1n+cp)
  +qr = f_qr(R, cp)
  # x == Yc + (Qc + M) == (Yc + Qc) + M == (Y + Q) 1n+cp + M
  +e1 = Equal.cong(Nat, Nat, v => Nat.add(Yc, v), R, Nat.add(Qc, M), Equal.sym(Nat, Nat.add(Qc, M), R, qr))
  +e2 = Equal.sym(Nat, Nat.add(Nat.add(Yc, Qc), M), Nat.add(Yc, Nat.add(Qc, M)), Lem.add_assoc_nat(Yc, Qc, M))
  +e3 = Equal.cong(Nat, Nat, v => Nat.add(v, M), Nat.add(Yc, Qc), YQc,
          Equal.sym(Nat, YQc, Nat.add(Yc, Qc), Ring.add_mul(Y, Q, 1n+cp)))
  +ex = Equal.trans(Nat, x, Nat.add(Yc, Nat.add(Qc, M)), Nat.add(YQc, M), e1,
          Equal.trans(Nat, Nat.add(Yc, Nat.add(Qc, M)), Nat.add(Nat.add(Yc, Qc), M), Nat.add(YQc, M), e2, e3))
  # lower: (Y + Q) 1n+cp <= (Y + Q) 1n+cp + M == x
  +lower = Le.le_eq(YQc, Nat.add(YQc, M), x, Le.le_add_r(YQc, M), Equal.sym(Nat, x, Nat.add(YQc, M), ex))
  # upper: x == (Y + Q) 1n+cp + M < (Y + Q) 1n+cp + 1n+cp == 1n+cp + (Y + Q) 1n+cp == (1 + (Y + Q)) 1n+cp
  +up1 = Lt.lt_add_both(YQc, M, 1n+cp, f_modlt(R, cp))
  +up2 = Lt.lt_eq(Nat.add(YQc, M), Nat.add(YQc, 1n+cp), Nat.add(1n+cp, YQc), up1, Lem.add_comm(YQc, 1n+cp))
  +upper = Le.eq_lt(x, Nat.add(YQc, M), Nat.add(1n+cp, YQc), ex, up2)
  f_floor(x, 1n+cp, Nat.add(Y, Q), lower, upper)
