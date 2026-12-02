"""Simulate single-header while and tail-recursive graphs from their raw bytecode.

The two arms each terminate at either entry with an empty stack or a return.
All straight instruction paths and the source of the guard are validated in the
generated proof. Tensor/scalar primitives are shared abstract pure functions.
"""
from pathlib import Path

from . import prove


LIBRARY = Path(__file__).with_name('bend') / 'RawTail.bend'
_PURE = {'add', 'sub', 'mul', 'div', 'floordiv', 'mod', 'pow', 'neg', 'pos', 'gt', 'ge', 'lt', 'le',
         'eq', 'ne', 'not', 'item', 'pack', 'sqrt', 'exp', 'log', 'relu', 'maximum', 'linear', 'affine'}
_DECL = '~V:Data, ~undef:Nat -> V, ~atom:Nat -> V, ~op:Nat -> List<&2,V> -> V, ~truth:V -> Bool'
_ARGS = '~V,~undef,~atom,~op,~truth'


class _Outside(Exception):
    pass


def _need(condition):
    if not condition:
        raise _Outside()


class _Layout:
    def __init__(self, graph):
        self.graph = graph
        _need(len(graph.code) <= 128 and graph.arity <= 32)

        def path(pc, depth, bound, header):
            visited = set()
            while pc not in visited:
                ins = graph.code[pc]
                if not header and pc == 0:
                    _need(depth == 0 and set(range(graph.arity)) <= bound)
                    return len(visited), 0
                visited.add(pc)
                if ins.op == 'branch':
                    _need(header and depth == 1)
                    return len(visited) - 1, ins.edges, bound
                if ins.op == 'return':
                    _need(not header and depth == 1)
                    return len(visited), 1
                if ins.op in ('literal', 'capture'):
                    depth += 1
                elif ins.op == 'load':
                    _need(ins.arg in bound)
                    depth += 1
                elif ins.op == 'store':
                    _need(depth >= 1)
                    bound.add(ins.arg)
                    depth -= 1
                elif ins.op == 'apply':
                    name, n, kw = ins.arg
                    _need(name in _PURE and depth >= n)
                    depth += 1 - n
                elif ins.op == 'tail':
                    _need(depth == ins.arg)
                    depth = 0
                    bound = set(range(ins.arg))
                else:
                    _need(ins.op == 'jump')
                pc, = ins.edges
            raise _Outside()

        self.header, branches, bound = path(0, 0, set(range(graph.arity)), True)
        (self.yes, y), (self.no, n) = [path(pc, 0, bound.copy(), False) for pc in branches]
        _need({y,n} == {0,1})
        self.phases = (y,n)


def _code(layout, name, tags):
    out = [f'def code{name}(+p:Nat) -> R.Op:', '  match p:']
    for i, ins in enumerate(layout.graph.code):
        op = ins.op
        edges = ','.join(str(e) + 'n' for e in ins.edges)
        if op in ('literal', 'capture', 'apply'):
            tag = tags.setdefault(ins.label(), len(tags))
            arg = f'{tag}n,' + (f'{ins.arg[1]}n,' if op == 'apply' else '')
        elif op in ('store','load','tail'):
            arg = f'{ins.arg}n,'
        else:
            arg = ''
        names = {'literal':'Literal','capture':'Literal','load':'Load','store':'StoreAt','apply':'Apply',
                 'tail':'TailCall','jump':'Jump','branch':'Branch','return':'Ret'}
        if op not in names:
            raise _Outside()
        out.append(f'    case {i}n: R.{names[op]}{{{arg}{edges}}}')
    out.extend([f'    case {len(layout.graph.code)}n+rest: R.Ret{{}}', ''])
    return out


def _one(layout, side):
    q = _ARGS
    decl = _DECL
    machine = q + ',~code' + side
    g, y, n = layout.header, layout.yes, layout.no
    phase_y, phase_n = layout.phases
    return f"""def guardPc{side}({decl}, env:S.Store<V>) -> R.Raw<V>:
  R.walk({machine},{g}n,R.AtPc{{0n,env,[]}})

def guard{side}({decl}, env:S.Store<V>) -> Bool:
  R.test(~V,~truth,guardPc{side}({q},env))

def end{side}({decl}, +b:Bool, env:S.Store<V>) -> R.Raw<V>:
  cmd = guardPc{side}({q},env)
  next = R.with_choice(~V,~undef,~atom,~op,~code{side},cmd,b)
  R.walk({machine},R.choose(b,{y}n,{n}n),next)

def path{side}({decl}, +b:Bool,+env:S.Store<V>) ->
    {{R.phase(~V,R.cut(~V,end{side}({q},b,env))) == R.choose(b,{phase_y}n,{phase_n}n) : Nat}}:
  match b:
    case True{{}}: {{==}}
    case False{{}}: {{==}}

def connected{side}({decl}, +b:Bool,+env:S.Store<V>) ->
    {{R.expand(~V,R.cut(~V,end{side}({q},b,env))) == end{side}({q},b,env) : R.Raw<V>}}:
  match b:
    case True{{}}: {{==}}
    case False{{}}: {{==}}

def step{side}({decl}, state:R.State<V>) -> R.State<V>:
  match state:
    case R.Head{{+env}}: R.cut(~V,end{side}({q},guard{side}({q},env),env))
    case R.Outcome{{v}}: R.Outcome{{v}}
    case R.Stuck{{}}: R.Stuck{{}}

def extra{side}({decl},state:R.State<V>) -> Nat:
  match state:
    case R.Head{{env}}: Nat.add({g}n,R.choose(guard{side}({q},env),{y}n,{n}n))
    case R.Outcome{{v}}: 0n
    case R.Stuck{{}}: 0n

def cost{side}({decl},state:R.State<V>) -> Nat:
  1n+extra{side}({q},state)

def fidelity{side}({decl},+state:R.State<V>) ->
    {{R.expand(~V,step{side}({q},state)) ==
     R.walk({machine},cost{side}({q},state),R.expand(~V,state)) : R.Raw<V>}}:
  match state:
    case R.Outcome{{v}}: {{==}}
    case R.Stuck{{}}: {{==}}
    case R.Head{{+env}}:
      connected{side}({q},guard{side}({q},env),env)

def raw_fuel{side}({decl},+n:Nat,+env:S.Store<V>) -> Nat:
  R.positive(~R.State<V>,~(s=>extra{side}({q},s)),~(s=>step{side}({q},s)),n,R.Head{{env}})

def rounds{side}({decl},+n:Nat,+env:S.Store<V>) -> R.State<V>:
  P.run(~R.State<V>,~(s=>step{side}({q},s)),n,R.Head{{env}})

def valid_rounds{side}({decl},+n:Nat,+env:S.Store<V>) ->
    {{R.expand(~V,rounds{side}({q},n,env)) ==
     R.walk({machine},raw_fuel{side}({q},n,env),R.AtPc{{0n,env,[]}}) : R.Raw<V>}}:
  R.positive_exact(~R.State<V>,~R.Raw<V>,~(s=>step{side}({q},s)),~(s=>R.raw_step({machine},s)),
          ~(s=>extra{side}({q},s)),~(s=>R.expand(~V,s)),~(+s=>fidelity{side}({q},s)),n,R.Head{{env}})
""".splitlines()


def certificate(a,b):
    try:
        cases = _Layout(a), _Layout(b)
        _need(a.arity == b.arity and cases[0].phases == cases[1].phases)
        tags = {}
        declarations = _code(cases[0], 'A', tags) + _code(cases[1],'B',tags)
    except _Outside:
        return None
    out = ['import Base', 'import ./SymbolicBlock.bend as S', 'import ./RawTail.bend as R',
           'import ./Progress.bend as P', '',
           '# All graphs and synchronization counts below are regenerated from raw control bytecode.']
    out.extend(f'# {tag} {label!r}' for label,tag in tags.items())
    out += declarations
    env = 'S.Initial{}'
    for k in range(a.arity):
        env = f'S.Write{{{k}n,S.named_read(~V,~undef,env,{k}n),{env}}}'
    out.extend(f"""def snapshot(~V:Data,~undef:Nat -> V,+env:S.Store<V>) -> S.Store<V>:
  {env}

def view(~V:Data,~undef:Nat -> V,state:R.State<V>) -> R.State<V>:
  match state:
    case R.Head{{env}}: R.Head{{snapshot(~V,~undef,env)}}
    case R.Outcome{{v}}: R.Outcome{{v}}
    case R.Stuck{{}}: R.Stuck{{}}
""".splitlines())
    for layout,side in zip(cases,'AB',strict=True):
        out.extend(_one(layout,side))
    q, d = _ARGS, _DECL
    out.extend(f"""def shared({d},s:R.State<V>) -> R.State<V>:
  view(~V,~undef,stepA({q},s))
""".splitlines())
    for side in 'AB':
        out.extend(f"""def branch_sim{side}({d},+b:Bool,+env:S.Store<V>) ->
    {{view(~V,~undef,R.cut(~V,end{side}({q},b,env))) ==
     view(~V,~undef,R.cut(~V,endA({q},b,snapshot(~V,~undef,env)))) : R.State<V>}}:
  match b:
    case True{{}}: {{==}}
    case False{{}}: {{==}}

def commute{side}({d},+s:R.State<V>) ->
    {{view(~V,~undef,step{side}({q},s)) == shared({q},view(~V,~undef,s)) : R.State<V>}}:
  match s:
    case R.Head{{env}}: branch_sim{side}({q},guard{side}({q},env),env)
    case R.Outcome{{v}}: {{==}}
    case R.Stuck{{}}: {{==}}
""".splitlines())
    out.extend(f"""def same_states({d},+n:Nat,+env:S.Store<V>) ->
    {{view(~V,~undef,roundsA({q},n,env)) == view(~V,~undef,roundsB({q},n,env)) : R.State<V>}}:
  +s = {{R.Head{{env}} : R.State<V>}}
  a = R.projected_run(~R.State<V>,~(s=>view(~V,~undef,s)),~(s=>stepA({q},s)),~(s=>shared({q},s)),
                      ~(+s=>commuteA({q},s)),n,s)
  b = R.projected_run(~R.State<V>,~(s=>view(~V,~undef,s)),~(s=>stepB({q},s)),~(s=>shared({q},s)),
                      ~(+s=>commuteB({q},s)),n,s)
  mid = P.run(~R.State<V>,~(s=>shared({q},s)),n,view(~V,~undef,s))
  right = view(~V,~undef,roundsB({q},n,env))
  Equal.trans(R.State<V>,view(~V,~undef,roundsA({q},n,env)),mid,right,a,Equal.sym(R.State<V>,right,mid,b))
""".splitlines())
    out.extend(f"""def observation(~V:Data,~undef:Nat -> V,+s:R.State<V>) ->
    {{R.raw_output(~V,R.expand(~V,s)) == R.observed(~V,view(~V,~undef,s)) : Maybe<&2,V>}}:
  match s:
    case R.Head{{env}}: {{==}}
    case R.Outcome{{v}}: {{==}}
    case R.Stuck{{}}: {{==}}
""".splitlines())
    for side in 'AB':
        out.extend(f"""def final{side}({d},+n:Nat,+env:S.Store<V>) -> R.Raw<V>:
  R.walk({q},~code{side},raw_fuel{side}({q},n,env),R.AtPc{{0n,env,[]}})

def output{side}({d},+n:Nat,+env:S.Store<V>) ->
    {{R.raw_output(~V,final{side}({q},n,env)) ==
     R.observed(~V,view(~V,~undef,rounds{side}({q},n,env))) : Maybe<&2,V>}}:
  %valid_rounds{side}({q},n,env) :
    {{R.raw_output(~V,_) == R.observed(~V,view(~V,~undef,rounds{side}({q},n,env))) : Maybe<&2,V>}}
  observation(~V,~undef,rounds{side}({q},n,env))
""".splitlines())
    out.extend(f"""def same_raw_loop_outputs({d},+n:Nat,+env:S.Store<V>) ->
    {{R.raw_output(~V,finalA({q},n,env)) == R.raw_output(~V,finalB({q},n,env)) : Maybe<&2,V>}}:
  +a = view(~V,~undef,roundsA({q},n,env))
  +b = view(~V,~undef,roundsB({q},n,env))
  %Equal.sym(Maybe<&2,V>,R.raw_output(~V,finalA({q},n,env)),R.observed(~V,a),outputA({q},n,env)) :
    {{_ == R.raw_output(~V,finalB({q},n,env)) : Maybe<&2,V>}}
  %Equal.sym(Maybe<&2,V>,R.raw_output(~V,finalB({q},n,env)),R.observed(~V,b),outputB({q},n,env)) :
    {{R.observed(~V,a) == _ : Maybe<&2,V>}}
  Equal.cong(R.State<V>,Maybe<&2,V>,s=>R.observed(~V,s),a,b,same_states({q},n,env))

law terminating_simulation:
  for ~V:Data
  for ~undef:Nat -> V
  for ~atom:Nat -> V
  for ~op:Nat -> List<&2,V> -> V
  for ~truth:V -> Bool
  for +k:Nat
  for +env:S.Store<V>
  for +v:V
  for returned:{{R.walk({q},~codeA,k,R.AtPc{{0n,env,[]}}) == R.ReturnValue{{v}} : R.Raw<V>}}
  Exists(Nat, n => {{R.raw_output(~V,R.walk({q},~codeB,n,R.AtPc{{0n,env,[]}})) == Some{{v}} : Maybe<&2,V>}})

def terminating_simulation(V,undef,atom,op,truth,k,env,v,returned):
  +start = {{R.Head{{env}} : R.State<V>}}
  +raw = {{R.AtPc{{0n,env,[]}} : R.Raw<V>}}
  +more = R.chunks(~R.State<V>,~(s=>extraA({q},s)),~(s=>stepA({q},s)),k,start)
  clock = R.fuel_covers(~R.State<V>,~(s=>extraA({q},s)),~(s=>stepA({q},s)),k,start)
  same = R.persists(~R.Raw<V>,~(s=>R.raw_step({q},~codeA,s)),k,more,raw,R.ReturnValue{{v}},returned,{{==}})
  +p = Equal.cong(Nat,R.Raw<V>,n=>R.walk({q},~codeA,n,raw),raw_fuelA({q},k,env),Nat.add(k,more),clock)
  +end = Equal.trans(R.Raw<V>,finalA({q},k,env),R.walk({q},~codeA,Nat.add(k,more),raw),R.ReturnValue{{v}},p,same)
  +a = R.raw_output(~V,finalA({q},k,env))
  +b = R.raw_output(~V,finalB({q},k,env))
  transfer = Equal.sym(Maybe<&2,V>,a,b,same_raw_loop_outputs({q},k,env))
  returnedA = Equal.cong(R.Raw<V>,Maybe<&2,V>,s=>R.raw_output(~V,s),finalA({q},k,env),R.ReturnValue{{v}},end)
  (raw_fuelB({q},k,env),Equal.trans(Maybe<&2,V>,b,a,Some{{v}},transfer,returnedA))
""".splitlines())
    return '\n'.join(out)+'\n'


def check(a,b,verdict,timeout):
    source = certificate(a,b)
    if source is None:
        return verdict
    libraries = {p.name:p.read_text() for p in (LIBRARY, LIBRARY.with_name('Progress.bend'),
                                                 LIBRARY.with_name('SymbolicBlock.bend'), LIBRARY.with_name('SequenceOrder.bend'))}
    ok, detail = prove.check_generated('RawLoops.bend', source, tuple(libraries.items()), prove.bend_binary(),timeout)
    if not ok:
        return prove.Result(False,'raw while/tail-loop simulation failed',output=detail)
    verdict.auxiliary_files.update(libraries)
    verdict.auxiliary_files['RawLoops.bend'] = source
    verdict.laws.extend(('same_raw_loop_outputs', 'terminating_simulation'))
    return verdict
