# Fusion rules for the executable list operations in Lower.
import Base
import ./Prelude.bend as P
import ./Lower.bend as W
import ./Loop.bend as L
import ./Lemmas.bend as Lem

def use(~A: Type, ~x: A) -> A:
  x

def Le(a: Nat, b: Nat) -> Type:
  match a b:
    case 0n b: Unit
    case 1n+p 0n: Empty
    case 1n+p 1n+q: Le(p, q)

def refl(+a: Nat) -> Le(a, a):
  match a:
    case 0n: Unit{}
    case 1n+p: refl(p)

def weaken(+a: Nat, +b: Nat, h: Le(a,b)) -> Le(a,1n+b):
  match a b:
    case 0n b: Unit{}
    case 1n+p 0n: W.impossible(Le(p,0n),h)
    case 1n+p 1n+q: weaken(p,q,h)

def trans(+a: Nat, +b: Nat, +c: Nat, h: Le(a,b), g: Le(b,c)) -> Le(a,c):
  match a b c:
    case 0n b c: Unit{}
    case 1n+p 0n c: W.impossible(Le(1n+p,c),h)
    case 1n+p 1n+q 0n: g
    case 1n+p 1n+q 1n+r: trans(p,q,r,h,g)

def unit_index(+k: Nat, h: Le(1n+k,1n)) -> {k == 0n : Nat}:
  match k:
    case 0n: {==}
    case 1n+p: W.impossible({1n+p == 0n : Nat},h)

def sub_zero(+k: Nat) -> {Nat.sub(k,0n) == k : Nat}:
  match k:
    case 0n: {==}
    case 1n+p: {==}

def sub_sum(+a: Nat, +b: Nat) -> {Nat.sub(Nat.add(a,b),a) == b : Nat}:
  match a:
    case 0n: sub_zero(b)
    case 1n+p: sub_sum(p,b)

def le_sum(+a: Nat, +b: Nat) -> Le(a,Nat.add(a,b)):
  match a:
    case 0n: Unit{}
    case 1n+p: le_sum(p,b)

def add_swap(+a: Nat, +b: Nat, +c: Nat) ->
    {Nat.add(a,Nat.add(b,c)) == Nat.add(b,Nat.add(a,c)) : Nat}:
  %Lem.add_assoc_nat(a,b,c) : {_ == Nat.add(b,Nat.add(a,c)) : Nat}
  %Equal.sym(Nat,Nat.add(a,b),Nat.add(b,a),Lem.add_comm(a,b)) : {Nat.add(_,c) == Nat.add(b,Nat.add(a,c)) : Nat}
  Lem.add_assoc_nat(b,a,c)

# The normal form is still an eager list. Its element function is used only
# in proofs, and only at positions inside the actual list.
def tab(~f: @+i: Nat -> W.Val, count: Nat) -> +List<W.Val>:
  match count:
    case 0n: []
    case 1n+p: f(0n) <> tab(~(+i => f(1n+i)),p)

def cons_eq(+a: W.Val, +b: W.Val, +xs: +List<W.Val>, +ys: +List<W.Val>,
            h: {a == b : W.Val}, g: {xs == ys : +List<W.Val>}) -> {a <> xs == b <> ys : +List<W.Val>}:
  %h : {a <> xs == _ <> ys : +List<W.Val>}
  %g : {a <> xs == a <> _ : +List<W.Val>}
  {==}

def len_tab(~f: @+i: Nat -> W.Val, +m: Nat) -> {W.length(tab(~f,m)) == m : Nat}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(Nat,Nat,x => 1n+x,W.length(tab(~(+i => f(1n+i)),p)),p,len_tab(~(+i => f(1n+i)),p))

def nth_tab(~f: @+i: Nat -> W.Val, +m: Nat, +k: Nat, h: Le(1n+k,m)) -> {W.nth(tab(~f,m),k) == f(k) : W.Val}:
  match m k:
    case 0n k: W.impossible({W.VNone{} == f(k) : W.Val},h)
    case 1n+p 0n: {==}
    case 1n+p 1n+j: nth_tab(~(+i => f(1n+i)),p,j,h)

def range_tab(~f: @+i: Nat -> W.Val, +m: Nat, +a: Nat,
              row: @+i: Nat -> {W.VInt{Nat.add(i,a)} == f(i) : W.Val}) -> {W.range(m,a) == tab(~f,m) : +List<W.Val>}:
  match m:
    case 0n: {==}
    case 1n+p:
      cons_eq(W.VInt{a}, f(0n), W.range(p,1n+a), tab(~(+i => f(1n+i)),p), use(~{W.VInt{a} == f(0n) : W.Val},~(row(0n))),
        range_tab(~(+i => f(1n+i)),p,1n+a,(+i =>
          %Equal.sym(Nat,Nat.add(i,1n+a),1n+Nat.add(i,a),Lem.add_succ_r(i,a)) : {W.VInt{_} == f(1n+i) : W.Val}; row(1n+i))))

def map_tab(~f: @+i: Nat -> W.Val, ~body: @+v: W.Val -> W.Val, ~g: @+i: Nat -> W.Val, +m: Nat,
            row: @+i: Nat -> @h: Le(1n+i,m) -> {body(f(i)) == g(i) : W.Val}) ->
            {W.map_vals(~body, tab(~f,m)) == tab(~g,m) : +List<W.Val>}:
  match m:
    case 0n: {==}
    case 1n+p:
      cons_eq(body(f(0n)),g(0n),W.map_vals(~body,tab(~(+i => f(1n+i)),p)),tab(~(+i => g(1n+i)),p),
              use(~{body(f(0n)) == g(0n) : W.Val},~(row(0n,Unit{}))),map_tab(~(+i => f(1n+i)),~body,~(+i => g(1n+i)),p,(+i => h => row(1n+i,h))))

def append_tab(~f: @+i: Nat -> W.Val, ~body: @+v: W.Val -> W.Val, ~g: @+i: Nat -> W.Val, +m: Nat,
            row: @+i: Nat -> @h: Le(1n+i,m) -> {body(f(i)) == g(i) : W.Val}) ->
            {W.append_loop(~body, tab(~f,m)) == tab(~g,m) : +List<W.Val>}:
  match m:
    case 0n: {==}
    case 1n+p:
      cons_eq(body(f(0n)),g(0n),W.append_loop(~body,tab(~(+i => f(1n+i)),p)),tab(~(+i => g(1n+i)),p),
              use(~{body(f(0n)) == g(0n) : W.Val},~(row(0n,Unit{}))),append_tab(~(+i => f(1n+i)),~body,~(+i => g(1n+i)),p,(+i => h => row(1n+i,h))))

def zip_tab(~f: @+i: Nat -> W.Val, ~g: @+i: Nat -> W.Val, +m: Nat) ->
    {W.zip_vals(tab(~f,m),tab(~g,m)) == tab(~(+i => W.VTup{f(i) <> W.items(g(i))}),m) : +List<W.Val>}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(+List<W.Val>,+List<W.Val>, xs => W.VTup{f(0n) <> W.items(g(0n))} <> xs,
        W.zip_vals(tab(~(+i => f(1n+i)),p),tab(~(+i => g(1n+i)),p)),
        tab(~(+i => W.VTup{f(1n+i) <> W.items(g(1n+i))}),p),zip_tab(~(+i => f(1n+i)),~(+i => g(1n+i)),p))

def take_tab(~f: @+i: Nat -> W.Val, +k: Nat, +m: Nat, h: Le(k,m)) ->
    {W.take_vals(k,tab(~f,m)) == tab(~f,k) : +List<W.Val>}:
  match k m:
    case 0n m: {==}
    case 1n+j 0n: W.impossible({[] == tab(~f,1n+j) : +List<W.Val>},h)
    case 1n+j 1n+p:
      Equal.cong(+List<W.Val>,+List<W.Val>, xs => f(0n) <> xs,
        W.take_vals(j,tab(~(+i => f(1n+i)),p)),tab(~(+i => f(1n+i)),j),take_tab(~(+i => f(1n+i)),j,p,h))

def slice_tab(~f: @+i: Nat -> W.Val, +a: Nat, +k: Nat, +m: Nat, h: Le(Nat.add(a,k),m)) ->
    {W.slice_vals(tab(~f,m),a,k) == tab(~(+i => f(Nat.add(a,i))),k) : +List<W.Val>}:
  match a m:
    case 0n m: take_tab(~f,k,m,h)
    case 1n+j 0n: W.impossible({W.slice_vals([],1n+j,k) == tab(~(+i => f(Nat.add(1n+j,i))),k) : +List<W.Val>},h)
    case 1n+j 1n+p:
      slice_tab(~(+i => f(1n+i)),j,k,p,h)

# Moving the first element of a left fold into its seed.
def first(~A: Data, ~op: A -> A -> A, ~z: A, ~f: @+i: Nat -> A, +m: Nat) ->
    {P.sum(~A,~op,~(op(z,f(0n))),~(+i => f(1n+i)),m) == P.sum(~A,~op,~z,~f,1n+m) : A}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(A,A,v => op(v,f(1n+p)),P.sum(~A,~op,~(op(z,f(0n))),~(+i => f(1n+i)),p),
        P.sum(~A,~op,~z,~f,1n+p),first(~A,~op,~z,~f,p))

def fold_tab(~maximum: Bool, ~swap: Bool, ~f: @+i: Nat -> W.Val, +m: Nat, +z: W.Ten) ->
    {W.fold_vals(maximum,swap,tab(~f,m),z) == P.sum(~W.Ten,~(a => b => W.combine(maximum,swap,a,b)),~z,~(+i => W.tensor(f(i))),m) : W.Ten}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.trans(W.Ten,W.fold_vals(maximum,swap,tab(~f,1n+p),z),
        P.sum(~W.Ten,~(a => b => W.combine(maximum,swap,a,b)),~(W.combine(maximum,swap,z,W.tensor(f(0n)))),~(+i => W.tensor(f(1n+i))),p),
        P.sum(~W.Ten,~(a => b => W.combine(maximum,swap,a,b)),~z,~(+i => W.tensor(f(i))),1n+p),
        fold_tab(~maximum,~swap,~(+i => f(1n+i)),p,W.combine(maximum,swap,z,W.tensor(f(0n)))),first(~W.Ten,~(a => b => W.combine(maximum,swap,a,b)),~z,~(+i => W.tensor(f(i))),p))

def project_fold(~A: Data, ~B: Data, ~eval: @+v: A -> B, ~op: A -> A -> A, ~combine: B -> B -> B,
                 ~step: @+a: A -> @+b: A -> {eval(op(a,b)) == combine(eval(a),eval(b)) : B},
                 ~z: A, ~f: @+i: Nat -> A, +m: Nat) ->
    {eval(P.sum(~A,~op,~z,~f,m)) == P.sum(~B,~combine,~(eval(z)),~(+i => eval(f(i))),m) : B}:
  match m:
    case 0n: {==}
    case 1n+p:
      +acc = P.sum(~A,~op,~z,~f,p)
      +out = P.sum(~B,~combine,~(eval(z)),~(+i => eval(f(i))),p)
      Equal.trans(B,eval(op(acc,f(p))),combine(eval(acc),eval(f(p))),combine(out,eval(f(p))),step(acc,f(p)),
        Equal.cong(B,B,v => combine(v,eval(f(p))),eval(acc),out,project_fold(~A,~B,~eval,~op,~combine,~step,~z,~f,p)))

def history(~R: Data, ~f: @+i: Nat -> R, +m: Nat, +h: L.Hist<R>) -> L.Hist<R>:
  match m:
    case 0n: h
    case 1n+p: L.Snoc{history(~R,~f,p,h),f(p)}

def hist_first(~R: Data, ~f: @+i: Nat -> R, +m: Nat, +h: L.Hist<R>) ->
    {history(~R,~(+i => f(1n+i)),m,L.Snoc{h,f(0n)}) == history(~R,~f,1n+m,h) : L.Hist<R>}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(L.Hist<R>,L.Hist<R>,v => L.Snoc{v,f(1n+p)},history(~R,~(+i => f(1n+i)),p,L.Snoc{h,f(0n)}),
        history(~R,~f,1n+p,h),hist_first(~R,~f,p,h))

def observe_tab(~R: Data, ~read: @+at: +List<Nat> -> @+v: W.Val -> R, ~f: @+i: Nat -> W.Val, ~g: @+i: Nat -> R,
                ~at: +List<Nat>, +m: Nat, +h: L.Hist<R>, rows: @+i: Nat -> @p: Le(1n+i,m) -> {read(at,f(i)) == g(i) : R}) ->
    {W.observe(~R,~read,at,tab(~f,m),h) == history(~R,~g,m,h) : L.Hist<R>}:
  match m:
    case 0n: {==}
    case 1n+p:
      +x = read(at,f(0n))
      +y = g(0n)
      %Equal.sym(R,x,y,use(~{x == y : R},~(rows(0n,Unit{})))) : {W.observe(~R,~read,at,tab(~(+i => f(1n+i)),p),L.Snoc{h,_}) == history(~R,~g,1n+p,h) : L.Hist<R>}
      Equal.trans(L.Hist<R>,W.observe(~R,~read,at,tab(~(+i => f(1n+i)),p),L.Snoc{h,y}),
        history(~R,~(+i => g(1n+i)),p,L.Snoc{h,y}),history(~R,~g,1n+p,h),
        observe_tab(~R,~read,~(+i => f(1n+i)),~(+i => g(1n+i)),~at,p,L.Snoc{h,y},(+i => q => rows(1n+i,q))),hist_first(~R,~g,p,h))

def collect_history(~R: Data, ~f: @+i: Nat -> R, +m: Nat) ->
    {history(~R,~f,m,L.Empty{}) == W.collect(~R,~f,m) : L.Hist<R>}:
  match m:
    case 0n: {==}
    case 1n+p:
      Equal.cong(L.Hist<R>,L.Hist<R>,v => L.Snoc{v,f(p)},history(~R,~f,p,L.Empty{}),W.collect(~R,~f,p),collect_history(~R,~f,p))

def tab_ext(~f: @+i: Nat -> W.Val, ~g: @+i: Nat -> W.Val, +m: Nat,
            row: @+i: Nat -> @h: Le(1n+i,m) -> {f(i) == g(i) : W.Val}) ->
            {tab(~f,m) == tab(~g,m) : +List<W.Val>}:
  match m:
    case 0n: {==}
    case 1n+p:
      cons_eq(f(0n),g(0n),tab(~(+i => f(1n+i)),p),tab(~(+i => g(1n+i)),p),
              use(~{f(0n) == g(0n) : W.Val},~(row(0n,Unit{}))),
              tab_ext(~(+i => f(1n+i)),~(+i => g(1n+i)),p,(+i => h => row(1n+i,h))))

def rewrite_val(~f: @+v: W.Val -> W.Val, ~a: W.Val, ~b: W.Val, ~c: W.Val,
                h: {a == b : W.Val}, p: {f(b) == c : W.Val}) -> {f(a) == c : W.Val}:
  %Equal.sym(W.Val,a,b,h) : {f(_) == c : W.Val}
  p

def sequence(~xs: +List<W.Val>, ~ys: +List<W.Val>, h: {xs == ys : +List<W.Val>}) -> {W.VSeq{xs} == W.VSeq{ys} : W.Val}:
  Equal.cong(+List<W.Val>,W.Val,vs => W.VSeq{vs},xs,ys,h)

# Project a left fold over an actual eager list of rows. The input function
# enumerates that list and the result is Kernel's scalar P.sum at one point.
def project_rows(~R: Data, ~eval: @+v: W.Ten -> R, ~maximum: Bool, ~swap: Bool, ~combine: R -> R -> R,
                 ~step: @+a: W.Ten -> @+b: W.Ten -> {eval(W.combine(maximum,swap,a,b)) == combine(eval(a),eval(b)) : R},
                 ~z: W.Ten, ~f: @+i: Nat -> W.Val, +m: Nat) ->
    {eval(W.fold_vals(maximum,swap,tab(~f,m),z)) == P.sum(~R,~combine,~(eval(z)),~(+i => eval(W.tensor(f(i)))),m) : R}:
  +fold = W.fold_vals(maximum,swap,tab(~f,m),z)
  +sum = P.sum(~W.Ten,~(a => b => W.combine(maximum,swap,a,b)),~z,~(+i => W.tensor(f(i))),m)
  Equal.trans(R,eval(fold),eval(sum),P.sum(~R,~combine,~(eval(z)),~(+i => eval(W.tensor(f(i)))),m),
    Equal.cong(W.Ten,R,v => eval(v),fold,sum,fold_tab(~maximum,~swap,~f,m,z)),
    project_fold(~W.Ten,~R,~eval,~(a => b => W.combine(maximum,swap,a,b)),~combine,~step,~z,~(+i => W.tensor(f(i))),m))

def fold_sum_eq_psum(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
           ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, ~z: W.Ten, ~f: @+i: Nat -> W.Val,
           +at: +List<Nat>, +m: Nat) ->
    {W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,W.fold_vals(False{},False{},tab(~f,m),z),at) ==
     P.sum(~R,~add,~(W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,z,at)),
       ~(+i => W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,W.tensor(f(i)),at)),m) : R}:
  project_rows(~R,~(+v => W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,v,at)),~False{},~False{},~add,~(+a => +b => {==}),~z,~f,m)

def fold_max_eq_pmax(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R,
           ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~n: Nat -> Nat, ~z: W.Ten, ~f: @+i: Nat -> W.Val,
           +at: +List<Nat>, +m: Nat) ->
    {W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,W.fold_vals(True{},False{},tab(~f,m),z),at) ==
     P.sum(~R,~(+x => +y => add(y,fn(4n,add(x,neg(y))))),~(W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,z,at)),
       ~(+i => W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,W.tensor(f(i)),at)),m) : R}:
  project_rows(~R,~(+v => W.teval(~R,~add,~mul,~neg,~fn,~c,~t,~n,v,at)),~True{},~False{},
    ~(+x => +y => add(y,fn(4n,add(x,neg(y))))),~(+a => +b => {==}),~z,~f,m)

# A fixed subexpression executes on the head frame and continues on the
# tail. Both premises reduce by computation at each concrete syntax node.
def batch_tab(~run: @+xs: +List<W.Val> -> +List<W.Val>, ~body: @+v: W.Val -> W.Val,
              ~empty: {run([]) == [] : +List<W.Val>},
              ~step: @+v: W.Val -> @+xs: +List<W.Val> -> {run(v <> xs) == body(v) <> run(xs) : +List<W.Val>},
              ~f: @+i: Nat -> W.Val, ~g: @+i: Nat -> W.Val, +m: Nat,
              row: @+i: Nat -> @h: Le(1n+i,m) -> {body(f(i)) == g(i) : W.Val}) ->
    {run(tab(~f,m)) == tab(~g,m) : +List<W.Val>}:
  match m:
    case 0n: empty
    case 1n+p:
      +tail = tab(~(+i => f(1n+i)),p)
      Equal.trans(+List<W.Val>,run(f(0n) <> tail),body(f(0n)) <> run(tail),tab(~g,1n+p),step(f(0n),tail),
        cons_eq(body(f(0n)),g(0n),run(tail),tab(~(+i => g(1n+i)),p),
                use(~{body(f(0n)) == g(0n) : W.Val},~(row(0n,Unit{}))),
                batch_tab(~run,~body,~empty,~step,~(+i => f(1n+i)),~(+i => g(1n+i)),p,(+i => h => row(1n+i,h)))))

# Length and lookup commute with the list operations. The two fusion
# steps above let a caller reuse these observations for a whole chain.
def len_range(+m: Nat, +a: Nat) -> {W.length(W.range(m,a)) == m : Nat}:
  match m:
    case 0n: {==}
    case 1n+p: Equal.cong(Nat,Nat,v => 1n+v,W.length(W.range(p,1n+a)),p,len_range(p,1n+a))

def nth_range(+m: Nat, +a: Nat, +k: Nat, h: Le(1n+k,m)) ->
    {W.nth(W.range(m,a),k) == W.VInt{Nat.add(k,a)} : W.Val}:
  match m k:
    case 0n k: W.impossible({W.VNone{} == W.VInt{Nat.add(k,a)} : W.Val},h)
    case 1n+p 0n: {==}
    case 1n+p 1n+j:
      %Lem.add_succ_r(j,a) : {W.nth(W.range(p,1n+a),j) == W.VInt{_} : W.Val}
      nth_range(p,1n+a,j,h)

def len_map(~f: @+v: W.Val -> W.Val, +xs: +List<W.Val>) ->
    {W.length(W.map_vals(~f,xs)) == W.length(xs) : Nat}:
  match xs:
    case Nil{}: {==}
    case Con{x,vs}: Equal.cong(Nat,Nat,k => 1n+k,W.length(W.map_vals(~f,vs)),W.length(vs),len_map(~f,vs))

def nth_map(~f: @+v: W.Val -> W.Val, +xs: +List<W.Val>, +k: Nat, h: Le(1n+k,W.length(xs))) ->
    {W.nth(W.map_vals(~f,xs),k) == f(W.nth(xs,k)) : W.Val}:
  match xs k:
    case Nil{} k: W.impossible({W.VNone{} == f(W.VNone{}) : W.Val},h)
    case Con{x,vs} 0n: {==}
    case Con{x,vs} 1n+j: nth_map(~f,vs,j,h)

def len_append_loop(~f: @+v: W.Val -> W.Val, +xs: +List<W.Val>) ->
    {W.length(W.append_loop(~f,xs)) == W.length(xs) : Nat}:
  match xs:
    case Nil{}: {==}
    case Con{x,vs}: Equal.cong(Nat,Nat,k => 1n+k,W.length(W.append_loop(~f,vs)),W.length(vs),len_append_loop(~f,vs))

def nth_append_loop(~f: @+v: W.Val -> W.Val, +xs: +List<W.Val>, +k: Nat, h: Le(1n+k,W.length(xs))) ->
    {W.nth(W.append_loop(~f,xs),k) == f(W.nth(xs,k)) : W.Val}:
  match xs k:
    case Nil{} k: W.impossible({W.VNone{} == f(W.VNone{}) : W.Val},h)
    case Con{x,vs} 0n: {==}
    case Con{x,vs} 1n+j: nth_append_loop(~f,vs,j,h)

def last_append_loop(~f: @+v: W.Val -> W.Val, +xs: +List<W.Val>, +j: Nat, len: {W.length(xs) == 1n+j : Nat}) ->
    {W.nth(W.append_loop(~f,xs),Nat.sub(W.length(W.append_loop(~f,xs)),1n)) == f(W.nth(xs,j)) : W.Val}:
  +m = W.length(W.append_loop(~f,xs))
  %Equal.sym(Nat,m,1n+j,Equal.trans(Nat,m,W.length(xs),1n+j,len_append_loop(~f,xs),use(~{W.length(xs) == 1n+j : Nat},~len))) :
    {W.nth(W.append_loop(~f,xs),Nat.sub(_,1n)) == f(W.nth(xs,j)) : W.Val}
  %Equal.sym(Nat,Nat.sub(j,0n),j,sub_zero(j)) : {W.nth(W.append_loop(~f,xs),_) == f(W.nth(xs,j)) : W.Val}
  nth_append_loop(~f,xs,j,(%Equal.sym(Nat,W.length(xs),1n+j,len) : Le(1n+j,_); refl(1n+j)))

def len_zip(+xs: +List<W.Val>, +ys: +List<W.Val>, fit: Le(W.length(xs),W.length(ys))) ->
    {W.length(W.zip_vals(xs,ys)) == W.length(xs) : Nat}:
  match xs ys:
    case Nil{} ys: {==}
    case Con{x,vs} Nil{}: W.impossible({0n == 1n+W.length(vs) : Nat},fit)
    case Con{x,vs} Con{y,ws}:
      Equal.cong(Nat,Nat,k => 1n+k,W.length(W.zip_vals(vs,ws)),W.length(vs),len_zip(vs,ws,fit))

def nth_zip(+xs: +List<W.Val>, +ys: +List<W.Val>, +k: Nat, h: Le(1n+k,W.length(xs)), g: Le(1n+k,W.length(ys))) ->
    {W.nth(W.zip_vals(xs,ys),k) == W.VTup{W.nth(xs,k) <> W.items(W.nth(ys,k))} : W.Val}:
  match xs ys k:
    case Nil{} ys k: W.impossible({W.VNone{} == W.VTup{W.VNone{} <> W.items(W.nth(ys,k))} : W.Val},h)
    case Con{x,vs} Nil{} k: W.impossible({W.VNone{} == W.VTup{W.nth(x <> vs,k) <> []} : W.Val},g)
    case Con{x,vs} Con{y,ws} 0n: {==}
    case Con{x,vs} Con{y,ws} 1n+j: nth_zip(vs,ws,j,h,g)

def len_take(+n: Nat, +xs: +List<W.Val>, fit: Le(n,W.length(xs))) ->
    {W.length(W.take_vals(n,xs)) == n : Nat}:
  match n xs:
    case 0n xs: {==}
    case 1n+p Nil{}: W.impossible({0n == 1n+p : Nat},fit)
    case 1n+p Con{x,vs}:
      Equal.cong(Nat,Nat,k => 1n+k,W.length(W.take_vals(p,vs)),p,len_take(p,vs,fit))

def len_slice(+a: Nat, +n: Nat, +xs: +List<W.Val>, fit: Le(Nat.add(a,n),W.length(xs))) ->
    {W.length(W.slice_vals(xs,a,n)) == n : Nat}:
  match a xs:
    case 0n xs: len_take(n,xs,fit)
    case 1n+p Nil{}: W.impossible({W.length(W.take_vals(n,[])) == n : Nat},fit)
    case 1n+p Con{x,vs}: len_slice(p,n,vs,fit)

def nth_take(+n: Nat, +xs: +List<W.Val>, +k: Nat, h: Le(1n+k,n)) ->
    {W.nth(W.take_vals(n,xs),k) == W.nth(xs,k) : W.Val}:
  match n xs k:
    case 0n xs k: W.impossible({W.VNone{} == W.nth(xs,k) : W.Val},h)
    case 1n+p Nil{} k: {==}
    case 1n+p Con{x,vs} 0n: {==}
    case 1n+p Con{x,vs} 1n+j: nth_take(p,vs,j,h)

def nth_slice(+a: Nat, +n: Nat, +xs: +List<W.Val>, +k: Nat, fit: Le(Nat.add(a,n),W.length(xs)), h: Le(1n+k,n)) ->
    {W.nth(W.slice_vals(xs,a,n),k) == W.nth(xs,Nat.add(a,k)) : W.Val}:
  match a xs:
    case 0n xs: nth_take(n,xs,k,h)
    case 1n+p Nil{}: W.impossible({W.nth(W.take_vals(n,[]),k) == W.VNone{} : W.Val},fit)
    case 1n+p Con{x,vs}: nth_slice(p,n,vs,k,fit,h)

def ten_at(xs: +List<W.Ten>, i: Nat) -> W.Ten:
  match xs i:
    case Nil{} i: W.TConst{0n}
    case Con{t,ts} 0n: t
    case Con{t,ts} 1n+p: ten_at(ts,p)

def scan_tab(~run: @+xs: +List<W.Val> -> @+s: W.Val -> W.Val,
             ~body: @+s: W.Val -> @+v: W.Val -> W.Val,
             ~empty: @+s: W.Val -> {run([],s) == W.VTup{[s,W.VSeq{[]}]} : W.Val},
             ~step: @+v: W.Val -> @+xs: +List<W.Val> -> @+s: W.Val ->
                {run(v <> xs,s) == W.push(W.emitted(body(s,v)),run(xs,W.updated(body(s,v)))) : W.Val},
             ~f: @+i: Nat -> W.Val, ~state: @+i: Nat -> W.Val, ~row: @+i: Nat -> W.Val, +m: Nat,
             next: @+i: Nat -> @h: Le(1n+i,m) -> {body(state(i),f(i)) == W.VTup{[state(1n+i),row(i)]} : W.Val}) ->
    {run(tab(~f,m),state(0n)) == W.VTup{[state(m),W.VSeq{tab(~row,m)}]} : W.Val}:
  match m:
    case 0n: empty(state(0n))
    case 1n+p:
      +tail = tab(~(+i => f(1n+i)),p)
      +v = body(state(0n),f(0n))
      +expected = {W.VTup{[state(1n),row(0n)]} : W.Val}
      +rest = {W.VTup{[state(1n+p),W.VSeq{tab(~(+i => row(1n+i)),p)}]} : W.Val}
      +end = W.push(row(0n),rest)
      Equal.trans(W.Val,run(f(0n) <> tail,state(0n)),W.push(W.emitted(v),run(tail,W.updated(v))),end,
        step(f(0n),tail,state(0n)),
        Equal.trans(W.Val,W.push(W.emitted(v),run(tail,W.updated(v))),W.push(row(0n),run(tail,state(1n))),end,
          Equal.cong(W.Val,W.Val,x => W.push(W.emitted(x),run(tail,W.updated(x))),v,expected,
            use(~{v == expected : W.Val},~(next(0n,Unit{})))),
          Equal.cong(W.Val,W.Val,x => W.push(row(0n),x),run(tail,state(1n)),rest,
            scan_tab(~run,~body,~empty,~step,~(+i => f(1n+i)),~(+i => state(1n+i)),~(+i => row(1n+i)),p,
                     (+i => h => next(1n+i,h))))))
