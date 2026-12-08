"""The trusted facts about PTX's integer instructions, in one list, each tested against
Python's own operators over small ranges. A sanity test of the statements (it catches a
swapped i and j), not a proof: the facts are assumed, as Lemma's qr_b and dm_b are.

Codes of io(code, a, b): 0 //, 1 %, 2 and, 3 or, 4 shl, 5 shr.u, 6 shr.s, 7 wrap to 32 bits,
8 sign-extend 32 to 64 bits, 9 mul.hi.s32, 10 sub.s32 (wraps), 11 rem.s32, 12 div.s32 (both
truncate toward zero, as C does), 13 rem.u32, 14 div.u32. bitproof.py models shr.s as shr
of a sext; MagicUse.bend uses code 6 directly; both are below. Operands are 32-bit words: a
negative immediate is its bits, 2^32 - |v|, so a signed multiplier m >= 2^31 stands for m - 2^32.
"""
import itertools

W32, T31 = 2 ** 32, 2 ** 31


def sext(x):   return x if x < T31 else x - W32
def wrap(x):   return x % W32
def sshr(x, k): return wrap(sext(x) >> k)
def mulhi(a, m): return wrap((sext(a) * sext(m)) >> 32)
def sub(x, y):  return wrap(x - y)
def sdiv(x, y):                       # div.s32: the quotient truncated toward zero
    a, b = sext(x), sext(y)
    q = abs(a) // abs(b)
    return wrap(q if (a < 0) == (b < 0) else -q)
def srem(x, y): return wrap(sext(x) - sext(sdiv(x, y)) * sext(y))

N = range(0, 300)
SCHEMAS = {
    # name: (premise, conclusion) over the variables it quantifies; the Bend text is in
    # bitproof.facts, Tile*.bend and MagicUse.bend
    "f_wrap   x < 2^32-1 -> wrap(x) = x": lambda x: x >= W32 - 1 or wrap(x) == x,
    "f_sext   x < 2^31-1 -> sext(x) = x": lambda x: x >= T31 - 1 or sext(x) == x,
    "f_shl    shl(a, k) = a 2^k (before the wrap)": lambda a, k: (a << k) == a * 2 ** k,
    "f_shr    shr(a, k) = a // 2^k": lambda a, k: (a >> k) == a // 2 ** k,
    "f_sshr   a < 2^31 -> shr.s(a, k) = a // 2^k": lambda a, k: a >= T31 or sshr(a, k) == a // 2 ** k,
    "f_shr31  shr(x, 31) = x // 2^31": lambda x: (x >> 31) == x // T31,
    "f_low    a & (2^k - 1) = a % 2^k": lambda a, k: (a & (2 ** k - 1)) == a % 2 ** k,
    "f_field  a & ((2^j-1) 2^i) = ((a // 2^i) % 2^j) 2^i": lambda a, i, j: (a & ((2 ** j - 1) * 2 ** i)) == ((a // 2 ** i) % 2 ** j) * 2 ** i,
    # and over or, and a mask on a product by 2^s or a value below 2^n (several runs of
    # bits: route's (32 tx | tx) & 0x7C1F). bitproof states f_andlow and f_andshl at their
    # constants, checked in Python; f_andor is stated as is
    "f_andor  (a | b) & m = (a & m) | (b & m)": lambda a, b, m: ((a | b) & m) == ((a & m) | (b & m)),
    "f_andlow x < 2^n -> x & m = x & (m % 2^n)": lambda x, m, n: x >= 2 ** n or (x & m) == (x & (m % 2 ** n)),
    "f_andshl (y 2^s) & m = (y & (m >> s)) 2^s": lambda y, m, s: ((y * 2 ** s) & m) == ((y & (m >> s)) * 2 ** s),
    "f_or     b < 2^k -> b | a 2^k = a 2^k + b": lambda a, b, k: b >= 2 ** k or (b | (a * 2 ** k)) == a * 2 ** k + b,
    "f_orhi   b < 2^k -> a 2^k | b = a 2^k + b": lambda a, b, k: b >= 2 ** k or ((a * 2 ** k) | b) == a * 2 ** k + b,
    "f_modlt  a % (b+1) < b+1": lambda a, b: a % (b + 1) < b + 1,
    "f_divlt  a < c b -> a // b < c": lambda a, b, c: b == 0 or a >= c * b or a // b < c,
    "f_cancel (a (k+1)) // ((b+1)(k+1)) = a // (b+1)": lambda a, b, k: (a * (k + 1)) // ((b + 1) * (k + 1)) == a // (b + 1),
    "f_lo     r < b -> r % b = r": lambda r, b: r >= b or r % b == r,
    "f_divdiv (x // b) // c = x // (b c)": lambda x, b, c: b == 0 or c == 0 or (x // b) // c == x // (b * c),
    "f_divsmall x < b -> x // b = 0": lambda x, b: x >= b or x // b == 0,
    "f_qr     (k // (b+1)) (b+1) + k % (b+1) = k": lambda k, b: (k // (b + 1)) * (b + 1) + k % (b + 1) == k,
    "f_floor  q D <= x < (q+1) D -> x // D = q": lambda x, D, q: not (q * D <= x < (q + 1) * D) or x // D == q,
    "f_mulhi  a, m < 2^31 -> mulhi(a, m) = (a m) // 2^32": lambda a, m: a >= T31 or m >= T31 or mulhi(a, m) == (a * m) // W32,
    # nvcc's signed magic for a // d: a multiplier word m >= 2^31 is m - 2^32, so the high
    # word is (a m) // 2^32 - a; nvcc adds the dividend back
    "f_mulhis a < 2^31 <= m < 2^32 -> wrap(mulhi(a, m) + a) = (a m) // 2^32":
        lambda a, m: a >= T31 or not T31 <= m < W32 or wrap(mulhi(a, m) + a) == (a * m) // W32,
    "f_sub    b + r < 2^32 -> sub(b + r, b) = r": lambda b, r: b + r >= W32 or sub(b + r, b) == r,
    # x plus the word m = 2^32 - k of a negative immediate -k (times q, the product wrapped
    # first, as mad's lowering computes it), where x - k or x - q k is a natural number
    "f_aneg   k <= x < 2^32, m + k = 2^32 -> wrap(x + m) = sub(x, k)":
        lambda x, k: not k <= x < W32 or wrap(x + (W32 - k)) == sub(x, k),
    "f_mneg   q k <= x < 2^32, m + k = 2^32 -> wrap(wrap(q m) + x) = sub(x, q k)":
        lambda q, x, k: not (q * k <= x < W32 and k <= W32) or wrap(wrap(q * (W32 - k)) + x) == sub(x, q * k),
    # a bit field b 2^i inserted between the parts of x 2^(i+j) + y (y < 2^i, b < 2^j), at
    # every i < 5, j < 4 of the grid (bitproof states one instance per i, j; and swapped)
    "f_orins  y < 2^i, b < 2^j -> (x 2^(i+j) + y) | b 2^i = x 2^(i+j) + (b 2^i + y)":
        lambda x, y, b: all(((x * 2 ** (i + j) + y) | (b * 2 ** i)) == x * 2 ** (i + j) + b * 2 ** i + y
                            and ((b * 2 ** i) | (x * 2 ** (i + j) + y)) == x * 2 ** (i + j) + b * 2 ** i + y
                            for i in range(1, 5) for j in range(1, 4) if y < 2 ** i and b < 2 ** j),
    # rem/div by a positive divisor of a dividend that fits are the floor remainder/quotient
    "f_srem   a < 2^31, 0 < b < 2^31 -> rem.s32(a, b) = a % b":
        lambda a, b: a >= T31 or not 0 < b < T31 or srem(a, b) == a % b,
    "f_sdiv   a < 2^31, 0 < b < 2^31 -> div.s32(a, b) = a // b":
        lambda a, b: a >= T31 or not 0 < b < T31 or sdiv(a, b) == a // b,
    "f_urem   a < 2^32, 0 < b < 2^32 -> rem.u32(a, b) = a % b":
        lambda a, b: a >= W32 or not 0 < b < W32 or wrap(a - (a // b) * b) == a % b,
    "f_udiv   a < 2^32, 0 < b < 2^32 -> div.u32(a, b) = a // b":
        lambda a, b: a >= W32 or not 0 < b < W32 or wrap(a // b) == a // b,
    # xor.b32 (code 15) of naturals. f_xorbits<k> is what bitproof states, one instance
    # per width k (bitproof.xor_expansion): the bits of a ^ b as parities of sums, the part
    # of a above b's width untouched; the rest are its algebra, checked here beside it
    "f_xorbits b < 2^k -> a ^ b = 2^k (a // 2^k) + sum_{i<k} 2^i ((a // 2^i + b // 2^i) % 2)":
        lambda a, b: all(a ^ b == (a >> k << k) + sum(((a // 2 ** i + b // 2 ** i) % 2) << i for i in range(k))
                         for k in range(0, 13) if b < 2 ** k),
    "f_xor_lt a < 2^k, b < 2^k -> a ^ b < 2^k": lambda a, b, k: a >= 2 ** k or b >= 2 ** k or (a ^ b) < 2 ** k,
    "f_xor_comm a ^ b = b ^ a": lambda a, b: a ^ b == b ^ a,
    "f_xor_inv (a ^ b) ^ b = a": lambda a, b: (a ^ b) ^ b == a,
    "f_xor_zero a ^ 0 = a": lambda a: a ^ 0 == a,
    "f_xor_self a ^ a = 0": lambda a: a ^ a == 0,
    "f_xor_shl (a 2^s) ^ (b 2^s) = (a ^ b) 2^s": lambda a, b, s: (a * 2 ** s) ^ (b * 2 ** s) == (a ^ b) * 2 ** s,
    # the swizzle of a row's column: the row's part above k bits passes through (the
    # brief's f_xor_lo is this law)
    "f_xor_add c < 2^k, b < 2^k -> (a 2^k + c) ^ b = a 2^k + (c ^ b)":
        lambda a, c, b: all((a * 2 ** k + c) ^ b == a * 2 ** k + (c ^ b)
                            for k in range(0, 9) if c < 2 ** k and b < 2 ** k),
}

# Where a premise is rarely met on the small grids: the points that meet it, so the test
# reaches the conclusion (it fails if none does).
MULTS = [T31, T31 + 1, 2454267027, 2290649225, W32 - 2, W32 - 1]   # 2454267027: -1840700269, a // 896
PREMISE = {
    "f_mulhis": (lambda a, m: a < T31 and T31 <= m < W32,
                 lambda: itertools.product([*range(0, 3000), T31 - 2, T31 - 1, 12345678 * 64], MULTS)),
    # the words of -1, -23, -3456 (fa1330's and mnist_mlp's immediates) and of -2^31,
    # against dividends near 2^32
    "f_aneg": (lambda x, k: k <= x < W32,
               lambda: itertools.product([0, 1, 23, 3455, 3456, T31, W32 - 2, W32 - 1], [1, 23, 3456, T31, W32 - 1])),
    "f_mneg": (lambda q, x, k: q * k <= x < W32,
               lambda: itertools.product([0, 1, 2, 27, 1 << 20], [0, 23, 3456, 3456 * 27 + 127, T31, W32 - 1],
                                         [1, 23, 3456, T31])),
    # wide masks of several runs (route's 0x7C1F, a mask above SMALL, alternating bits)
    "f_andor": (lambda a, b, m: True,
                lambda: itertools.product(range(0, 1100, 7), [0, 1, 31, 33, 1023, 32 * 1023, W32 - 1],
                                          [0x7C1F, 0x3E0, 0x55555555, 0xFFFF0F0F])),
    "f_andlow": (lambda x, m, n: x < 2 ** n,
                 lambda: itertools.product(range(0, 2100, 3), [0x7C1F, 0x55555555, 0xFFFF0F0F], [5, 10, 11, 31])),
    "f_andshl": (lambda y, m, s: True,
                 lambda: itertools.product(range(0, 1100, 3), [0x7C1F, 0x55555555, 0xFFFF0F0F], [1, 5, 10])),
    # every width k up to 12 met, and 32-bit operands beside small keys
    "f_xorbits": (lambda a, b: b < 2 ** 12,
                  lambda: itertools.product([*range(0, 5000, 7), T31 - 1, W32 - 1, 0xDEADBEEF],
                                            [0, 1, 7, 8, 112, 127, 255, 1023, 4095])),
    "f_xor_lt": (lambda a, b, k: a < 2 ** k and b < 2 ** k,
                 lambda: itertools.product(range(0, 600, 3), range(0, 300, 7), range(0, 11))),
    "f_xor_add": (lambda a, c, b: True,
                  lambda: itertools.product([0, 1, 5, 1 << 20, W32 >> 9], range(0, 256, 3), range(0, 256, 5))),
    "f_sub": (lambda b, r: b + r < W32,
              lambda: itertools.product([0, 1, 895, 896, T31, W32 - 897, W32 - 2], [0, 1, 895, 896])),
}

if __name__ == "__main__":
    small = {1: [range(0, 3000)], 2: [range(0, 300), range(0, 20)], 3: [range(0, 200), range(0, 12), range(0, 12)]}
    edge = [0, 1, T31 - 2, T31 - 1, T31, W32 - 2, W32 - 1, 1402438301, 12345678 * 64]
    for name, f in SCHEMAS.items():
        n = f.__code__.co_argcount
        grid = list(itertools.product(*small[n]))
        if n == 1:                                       # values near the 32-bit edges
            grid += [(e,) for e in edge]
        elif name.split()[0] in ("f_mulhi", "f_lo", "f_divsmall", "f_modlt", "f_qr", "f_srem", "f_sdiv", "f_urem", "f_udiv",
                                 "f_xorbits", "f_xor_comm", "f_xor_inv"):
            grid += list(itertools.product(edge, repeat=2))
        met = None
        if name.split()[0] in PREMISE:
            premise, points = PREMISE[name.split()[0]]
            grid += list(points())
            met = sum(premise(*g) for g in grid)
        bad = [g for g in grid if not f(*g)]
        if met == 0:
            bad = bad or ["the premise holds at no grid point"]
        print(("ok  " if not bad else "FALSE ") + name + ("" if not bad else f"  e.g. {bad[:3]}")
              + ("" if met is None else f"  (premise met at {met} points)"))
