# A division nvcc wrote in examples/proposals/codex/image_resnet.cu (a / 196, a >= 0):
#   mul.hi.s32 r5, a, 1402438301; shr.u32 r6, r5, 31; shr.s32 r7, r5, 6; add.s32 r8, r7, r6
# Codes: 0 //, 5 shr.u32, 6 shr.s32, 7 32-bit wrap, 9 mul.hi.s32. Constants above 2^14 are
# opaque; the c_ facts about them are checked by Python on the numbers.
import Base
import ../../../lemma/bend/Lemmas.bend as Lem
import ./NatLt.bend as Lt
import ./NatLe.bend as Le
import ./Magic.bend as Mg

law div196:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~M: Nat
  for ~W: Nat
  for ~S: Nat
  for ~T31: Nat
  for ~A: Nat
  for ~Wmax: Nat
  # the instructions (true of all naturals)
  for ~f_mulhi: @a: Nat -> @m: Nat -> {Nat.is_lt(a, T31) == True{} : Bool} -> {Nat.is_lt(m, T31) == True{} : Bool} -> {io(9n, a, m) == io(0n, Nat.mul(a, m), W) : Nat}
  for ~f_sshr: @x: Nat -> @k: Nat -> {Nat.is_lt(x, T31) == True{} : Bool} -> {io(6n, x, k) == io(0n, x, Nat.pow(2n, k)) : Nat}
  for ~f_shr31: @x: Nat -> {io(5n, x, 31n) == io(0n, x, T31) : Nat}
  for ~f_divdiv: @x: Nat -> @b: Nat -> @c: Nat -> {io(0n, io(0n, x, b), c) == io(0n, x, Nat.mul(b, c)) : Nat}
  for ~f_divsmall: @x: Nat -> @b: Nat -> {Nat.is_lt(x, b) == True{} : Bool} -> {io(0n, x, b) == 0n : Nat}
  for ~f_divlt: @a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> {Nat.is_lt(io(0n, a, b), c) == True{} : Bool}
  for ~f_wrap: @x: Nat -> {Nat.is_lt(x, Wmax) == True{} : Bool} -> {io(7n, x, 0n) == x : Nat}
  for ~f_floor: @x: Nat -> @D: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, D), x) == True{} : Bool} -> {Nat.is_lt(x, Nat.mul(1n+q, D)) == True{} : Bool} -> {io(0n, x, D) == q : Nat}
  for ~f_qr: @k: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, k, 1n+b), 1n+b), io(1n, k, 1n+b)) == k : Nat}
  for ~f_modlt: @k: Nat -> @b: Nat -> {Nat.is_lt(io(1n, k, 1n+b), 1n+b) == True{} : Bool}
  # the constants: M = 1402438301, W = 2^32, S = 2^38, T31 = 2^31, A = 2^31, Wmax = 2^32 - 1
  for ~c_magic: {Nat.mul(M, 196n) == Nat.add(S, 52n) : Nat}
  for ~c_err: {Nat.is_le(Nat.mul(A, 52n), S) == True{} : Bool}
  for ~c_pos: {Nat.is_lt(0n, S) == True{} : Bool}
  for ~c_m: {Nat.is_lt(M, T31) == True{} : Bool}
  for ~c_mpos: {Nat.is_lt(0n, M) == True{} : Bool}
  for ~c_prod: {Nat.is_le(Nat.mul(A, M), Nat.mul(T31, W)) == True{} : Bool}
  for ~c_s: {Nat.mul(W, 64n) == S : Nat}
  for ~c_a: {Nat.is_le(A, T31) == True{} : Bool}
  for ~c_a196: {Nat.is_le(A, Nat.mul(A, 196n)) == True{} : Bool}
  for ~c_aw: {Nat.is_lt(A, Wmax) == True{} : Bool}
  for +a: Nat
  for +ha: {Nat.is_lt(a, A) == True{} : Bool}
  {io(7n, Nat.add(io(6n, io(9n, a, M), 6n), io(5n, io(9n, a, M), 31n)), 0n) == io(0n, a, 196n) : Nat}

def div196(io, M, W, S, T31, A, Wmax, f_mulhi, f_sshr, f_shr31, f_divdiv, f_divsmall, f_divlt, f_wrap, f_floor, f_qr, f_modlt,
           c_magic, c_err, c_pos, c_m, c_mpos, c_prod, c_s, c_a, c_a196, c_aw, a, ha):
  +aM = Nat.mul(a, M)
  +Y = io(0n, aM, W)
  +q = io(0n, a, 196n)
  +hi = f_mulhi(a, M, Le.lt_le_trans(a, A, T31, ha, c_a), c_m)
  # Y < 2^31: a M < A M <= 2^31 2^32
  +y_small = f_divlt(aM, W, T31, Le.lt_le_trans(aM, Nat.mul(A, M), Nat.mul(T31, W), Lt.lt_mul_pos(a, A, M, ha, c_mpos), c_prod))
  # Y >> 6 == a M / 2^38 == a / 196
  +p6 = Equal.trans(Nat, io(6n, Y, 6n), io(0n, Y, 64n), q, f_sshr(Y, 6n, y_small),
          Equal.trans(Nat, io(0n, Y, 64n), io(0n, aM, Nat.mul(W, 64n)), q, f_divdiv(aM, W, 64n),
            Equal.trans(Nat, io(0n, aM, Nat.mul(W, 64n)), io(0n, aM, S), q,
              Equal.cong(Nat, Nat, v => io(0n, aM, v), Nat.mul(W, 64n), S, c_s),
              Mg.magic(~io, ~f_floor, ~f_qr, ~f_modlt, M, 195n, S, 52n, A, c_magic, c_err, c_pos, a, ha))))
  # the sign bit: Y >> 31 == 0
  +p31 = Equal.trans(Nat, io(5n, Y, 31n), io(0n, Y, T31), 0n, f_shr31(Y), f_divsmall(Y, T31, y_small))
  +sum = Equal.trans(Nat, Nat.add(io(6n, io(9n, a, M), 6n), io(5n, io(9n, a, M), 31n)), Nat.add(io(6n, Y, 6n), io(5n, Y, 31n)), q,
           Equal.cong(Nat, Nat, v => Nat.add(io(6n, v, 6n), io(5n, v, 31n)), io(9n, a, M), Y, hi),
           Equal.trans(Nat, Nat.add(io(6n, Y, 6n), io(5n, Y, 31n)), Nat.add(q, 0n), q,
             Equal.trans(Nat, Nat.add(io(6n, Y, 6n), io(5n, Y, 31n)), Nat.add(q, io(5n, Y, 31n)), Nat.add(q, 0n),
               Equal.cong(Nat, Nat, v => Nat.add(v, io(5n, Y, 31n)), io(6n, Y, 6n), q, p6),
               Equal.cong(Nat, Nat, v => Nat.add(q, v), io(5n, Y, 31n), 0n, p31)),
             Lem.add_zero_r(q)))
  # q < A < 2^32 - 1: the 32-bit add does not wrap
  +q_small = Lt.lt_trans(q, A, Wmax, f_divlt(a, 196n, A, Le.lt_le_trans(a, A, Nat.mul(A, 196n), ha, c_a196)), c_aw)
  Equal.trans(Nat, io(7n, Nat.add(io(6n, io(9n, a, M), 6n), io(5n, io(9n, a, M), 31n)), 0n), io(7n, q, 0n), q,
    Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add(io(6n, io(9n, a, M), 6n), io(5n, io(9n, a, M), 31n)), q, sum),
    f_wrap(q, q_small))
