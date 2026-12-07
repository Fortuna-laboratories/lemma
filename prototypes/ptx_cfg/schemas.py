"""The trusted facts about PTX's integer instructions, in one list, each tested against
Python's own operators over small ranges. A sanity test of the statements (it catches a
swapped i and j), not a proof: the facts are assumed, as Lemma's qr_b and dm_b are.

Codes of io(code, a, b): 0 //, 1 %, 2 and, 3 or, 4 shl, 5 shr.u, 6 shr.s, 7 wrap to 32 bits,
8 sign-extend 32 to 64 bits, 9 mul.hi.s32. bitproof.py models shr.s as shr of a sext;
MagicUse.bend uses code 6 directly; both are below.
"""
import itertools

W32, T31 = 2 ** 32, 2 ** 31


def sext(x):   return x if x < T31 else x - W32
def wrap(x):   return x % W32
def sshr(x, k): return wrap(sext(x) >> k)
def mulhi(a, m): return wrap((sext(a) * sext(m)) >> 32)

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
}

if __name__ == "__main__":
    small = {1: [range(0, 3000)], 2: [range(0, 300), range(0, 20)], 3: [range(0, 200), range(0, 12), range(0, 12)]}
    edge = [0, 1, T31 - 2, T31 - 1, T31, W32 - 2, W32 - 1, 1402438301, 12345678 * 64]
    for name, f in SCHEMAS.items():
        n = f.__code__.co_argcount
        grid = list(itertools.product(*small[n]))
        if n == 1:                                       # values near the 32-bit edges
            grid += [(e,) for e in edge]
        elif name.split()[0] in ("f_mulhi", "f_lo", "f_divsmall", "f_modlt", "f_qr"):
            grid += list(itertools.product(edge, repeat=2))
        bad = [g for g in grid if not f(*g)]
        print(("ok  " if not bad else "FALSE ") + name + ("" if not bad else f"  e.g. {bad[:3]}"))
