import Base
import ./CudaGrid.bend as G
import ./Prelude.bend as P
import ./Lemmas.bend as Laws

# Count the physical (block,thread) pairs whose flattened address equals at.
# This specifies actual launch ownership independently of the scalar body.
def one_if(flag: Bool) -> Nat:
  P.sel(~Nat,flag,1n,0n)

def owners(~at: Nat, +blocks: Nat, +width: Nat) -> Nat:
  P.sum(~Nat,~Nat.add,~0n,~(+b =>
    P.sum(~Nat,~Nat.add,~0n,~(+t => one_if(Nat.is_eq(at,G.flat(b,width,t)))),width)),blocks)

# Every cell inside the launch has exactly one owner; every other cell has
# zero. The statement covers all block counts and widths, including zero.
def coverage(~at: Nat, +blocks: Nat, +width: Nat) ->
    {owners(~at,blocks,width) == one_if(Nat.is_lt(at,Nat.mul(blocks,width))) : Nat}:
  +size = Nat.mul(blocks,width)
  +linear = P.sum(~Nat,~Nat.add,~0n,~(+j => one_if(Nat.is_eq(at,j))),size)
  split = Laws.sum_split(~Nat,~Nat.add,~0n,~(x => y => z => Laws.add_assoc_nat(x,y,z)),
                         ~(x => Laws.add_zero_r(x)),~(+j => one_if(Nat.is_eq(at,j))),blocks,width)
  count = Laws.sum_select(~Nat,~Nat.add,~0n,~(x => y => Laws.add_comm(x,y)),
                          ~(x => Laws.add_zero_r(x)),~one_if,~{==},size,at)
  Equal.trans(Nat,owners(~at,blocks,width),linear,one_if(Nat.is_lt(at,size)),
              Equal.sym(Nat,linear,owners(~at,blocks,width),split),count)

# A physical block of a one-block launch necessarily has coordinate zero.
def physical_block(+blocks: Nat, +block: Nat, inside: {Nat.is_lt(block,blocks) == True{} : Bool}) ->
    G.first(Nat.is_eq(blocks,1n),block):
  match blocks:
    case 0n: Unit{}
    case 1n+n:
      match n:
        case 0n: Laws.lt_one_zero(block,inside)
        case 1n+p: Unit{}
