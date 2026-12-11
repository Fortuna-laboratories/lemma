"""A declaration whose text a macro produces is refused, and a `__restrict__` is never given to another parameter.

The class (found by an independent review): the preprocessor can write the name of a variable, a
parameter or a field. Every name that one expansion writes sits at the one place of the expansion, which
is what `libclang_tree` named a declaration by, so the declarators of `#define TWO float p, q` were one
declaration to the reader and every use of `p` was bound to `q`; `#define b a, const float* b` turns the
parameter `b` into two, and the text stage then gave `float* __restrict__ b` the word on `b` where NVRTC puts
it on `a`. Each text below compiles under NVRTC.

* A faithful text is PROVED: the declarations written out, a macro that is a number (`#define K 1`), a type
  (`#define scalar_t float`) or the name of a variable in a use (`#define OUT ret`), which clang resolves.
* A text where a macro writes the name of a variable, a parameter or a field is refused, the macro named in the
  message, whether or not the GPU would compute something else.
* A head with `__restrict__` whose parameter list names a macro is refused by the text stage.
* The reproducers of the review (a local, a parameter list, and the same list with `__restrict__`) are among
  the refused: the first two were PROVED against `x[1:2]` where the GPU stores `x[0]`.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, libclang_tree, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"

SPEC = """import lemma as lm


@lm.compile
def f(x):
    return x[1:2]


f(lm.rand(2))
"""
LAUNCH = "// lemma: launch f grid 1 block 1\n"


def kernel(body, defs="", params="float* ret, const float* x"):
    return f"{LAUNCH}{defs}__global__ void f({params}) {{\n{body}}}\n"


def helper(head, defs="", call="g(ret, x);"):
    return f"{LAUNCH}{defs}__device__ void g({head}) {{\n  o[0] = a[1];\n}}\n" \
           f"__global__ void f(float* ret, const float* x) {{\n  {call}\n}}\n"


WRITTEN_OUT = kernel("  float p, q;\n  p = x[0];\n  q = x[1];\n  ret[0] = q;\n")
BODY = "  p = x[0];\n  q = x[1];\n  ret[0] = q;\n"
GPU_STORES_P = "  p = x[0];\n  q = x[1];\n  ret[0] = p;\n"

# what the review attacked, verbatim
R5_LOCALS = LAUNCH + "#define TWO float p, q\n__global__ void f(float* ret, const float* x) {\n  TWO;\n" + GPU_STORES_P + "}\n"
R3_PARAMS = LAUNCH + """#define b a, const float* b
__device__ void g(float* b, float* c, float* o) {
  c[1] = a[0] + 1.0f;
  o[0] = a[1];
}
__global__ void f(float* ret, const float* x, float* tmp) {
  tmp[0] = x[0];
  g(tmp, x, tmp, ret);
}
"""
R2B_RESTRICT = R3_PARAMS.replace("float* b, float* c", "float* __restrict__ b, float* c")

# texts that are proved
FAITHFUL = {
    "the declarations written out": WRITTEN_OUT,
    "a number, a type and a use by macros": kernel("  scalar_t p, q;\n  p = x[0];\n  q = x[K];\n  OUT[0] = q;\n",
                                                  "#define scalar_t float\n#define K 1\n#define OUT ret\n"),
    "a type macro for a struct field and a local": LAUNCH + (
        "#define scalar_t float\nstruct S { scalar_t a; scalar_t b; };\n"
        "__global__ void f(float* ret, const float* x) {\n  S v;\n  v.a = x[0];\n  v.b = x[1];\n  scalar_t t = v.b;\n"
        "  ret[0] = t;\n}\n"),
    "a struct written out": LAUNCH + "struct S { float a; float b; };\n__global__ void f(float* ret, const float* x) {\n"
                                     "  S v;\n  v.a = x[0];\n  v.b = x[1];\n  ret[0] = v.b;\n}\n",
    "a loop that declares its counter": kernel("  for (int i = 0; i < 1; i++) ret[i] = x[1 + i];\n"),
    "a number in the index of a loop": kernel("  for (int i = 0; i < N; i++) ret[i] = x[K + i];\n", "#define N 1\n#define K 1\n"),
    "a helper with __restrict__, no macro": helper("float* __restrict__ o, const float* __restrict__ a"),
    "a helper with __restrict__ and a number macro in its body": LAUNCH + (
        "#define K 1\n__device__ void g(float* __restrict__ o, const float* __restrict__ a) {\n  o[0] = a[K];\n}\n"
        "__global__ void f(float* ret, const float* x) {\n  g(ret, x);\n}\n"),
    "a kernel with __restrict__ and a number macro in its body": LAUNCH + (
        "#define K 1\n__global__ void f(float* __restrict__ ret, const float* __restrict__ x) {\n  ret[0] = x[K];\n}\n"),
}

# macros that write the name of a variable (stage, message)
LOCAL = "the variable `p` is declared by the expansion of the macro"
REFUSED = {
    # a local
    "two declarators of one macro, the review's": (R5_LOCALS, "front-end", f"{LOCAL} `TWO`"),
    "two declarators of one macro, the other one stored": (
        kernel("  TWO;\n" + BODY, "#define TWO float p, q\n"), "front-end", f"{LOCAL} `TWO`"),
    "one declarator of a macro": (kernel("  ONE;\n  p = x[1];\n  ret[0] = p;\n", "#define ONE float p\n"), "front-end",
                                  f"{LOCAL} `ONE`"),
    "a declarator with its value": (kernel("  INIT;\n  ret[0] = p;\n", "#define INIT float p = x[1]\n"), "front-end",
                                    f"{LOCAL} `INIT`"),
    "a macro that gives a type and the name of the first declarator": (
        kernel("  FIRST q;\n" + BODY, "#define FIRST float p,\n"), "front-end", f"{LOCAL} `FIRST`"),
    "the counter of a loop": (kernel("  LOOP ret[i] = x[1];\n", "#define LOOP for (int i = 0; i < 1; i++)\n"), "front-end",
                              "the variable `i` is declared by the expansion of the macro `LOOP`"),
    "an unnamed parameter that a macro writes": (
        LAUNCH + "#define X const float*,\n__global__ void f(X float* ret) {\n  ret[0] = 1.0f;\n}\n", "front-end",
        "the parameter (it has no name) is declared by the expansion of the macro `X`"),
    "a macro that shadows a local": (kernel("  float p = x[1];\n  {\n    float q = x[0];\n    ret[0] = p;\n  }\n",
                                            "#define q p\n"), "front-end",
                                     "the variable `p` is declared by the expansion of the macro `q`"),
    # a parameter list
    "the parameters of a kernel": (kernel("  ret[0] = x[1];\n", "#define PARAMS float* ret, const float* x\n",
                                          params="PARAMS"), "front-end",
                                   "the parameter `ret` is declared by the expansion of the macro `PARAMS`"),
    "one parameter of a kernel": (kernel("  ret[0] = x[1];\n", "#define OUTP float* ret\n", params="OUTP, const float* x"),
                                  "front-end", "the parameter `ret` is declared by the expansion of the macro `OUTP`"),
    "the parameters of a helper": (helper("HP", "#define HP float* o, const float* a\n"), "front-end",
                                   "the parameter `o` is declared by the expansion of the macro `HP`"),
    "the review's macro that is a parameter's name and the one before it": (
        R3_PARAMS, "front-end", "the parameter `a` is declared by the expansion of the macro `b`"),
    "a macro that shadows a parameter": (
        kernel("  ret[0] = x[1];\n", "#define x y\n"), "front-end",
        "the parameter `y` is declared by the expansion of the macro `x`"),
    # a field
    "the fields of a struct": (LAUNCH + "#define FIELDS float a; float b;\nstruct S { FIELDS };\n"
                               "__global__ void f(float* ret, const float* x) {\n  S v;\n  v.a = x[0];\n  v.b = x[1];\n"
                               "  ret[0] = v.b;\n}\n", "front-end",
                               "the field `a` is declared by the expansion of the macro `FIELDS`"),
    "one field of a struct": (LAUNCH + "#define SECOND float b;\nstruct S { float a; SECOND };\n"
                              "__global__ void f(float* ret, const float* x) {\n  S v;\n  v.a = x[0];\n  v.b = x[1];\n"
                              "  ret[0] = v.b;\n}\n", "front-end",
                              "the field `b` is declared by the expansion of the macro `SECOND`"),
    "a struct that a macro writes whole": (LAUNCH + "#define STRUCT_S struct S { float a; float b; };\nSTRUCT_S\n"
                                           "__global__ void f(float* ret, const float* x) {\n  S v;\n  v.a = x[0];\n"
                                           "  v.b = x[1];\n  ret[0] = v.b;\n}\n", "front-end",
                                           "the field `a` is declared by the expansion of the macro `STRUCT_S`"),
    # a function-like macro: the preprocessor line itself is refused
    "a function-like macro that declares": (kernel("  DECL(p);\n  DECL(q);\n" + BODY, "#define DECL(n) float n\n"),
                                            "front-end", "the only preprocessor directive is an object-like"),
    "a function-like macro that declares a counter": (
        kernel("  FOR(i) ret[i] = x[1];\n", "#define FOR(i) for (int i = 0; i < 1; i++)\n"), "front-end",
        "the only preprocessor directive is an object-like"),
    # the word `__restrict__` on a head that names a macro
    "the review's restrict on the macro's parameter": (
        R2B_RESTRICT, "front-end", "whose parameter list names the macro `b`"),
    "a type that a macro names": (
        helper("scalar_t* __restrict__ o, const float* __restrict__ a", "#define scalar_t float\n"), "front-end",
        "`__restrict__` on a parameter of `g`, whose parameter list names the macro `scalar_t`"),
    "a macro that is the name of the other parameter": (
        helper("float* __restrict__ o, const float* a2", "#define a2 a\n").replace("o[0] = a[1];", "o[0] = a2[1];"),
        "front-end", "whose parameter list names the macro `a2`"),
    "a macro that is the name of the restricted parameter": (
        helper("float* __restrict__ o2, const float* __restrict__ a", "#define o2 o\n"), "front-end",
        "whose parameter list names the macro `o2`"),
    "a macro that holds the rest of a kernel's parameters": (
        LAUNCH + "#define REST const float* x\n__global__ void f(float* __restrict__ ret, REST) {\n  ret[0] = x[1];\n}\n",
        "front-end", "`__restrict__` on a parameter of `f`, whose parameter list names the macro `REST`"),
}


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    prover_overlay.reset_prover()
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()
    assert verify.CLI_HOOK is None


def run(work, text):
    (work / "spec.py").write_text(SPEC)
    (work / "kernel.cu").write_text(text)
    return cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "f"])


@pytest.mark.parametrize("name", FAITHFUL)
def test_a_faithful_text_is_proved(name, work, capsys):
    assert run(work, FAITHFUL[name]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


@pytest.mark.parametrize("name", REFUSED)
def test_a_declaration_a_macro_writes_is_refused_where_and_why_asserted(name, work, capsys):
    text, stage, why = REFUSED[name]
    assert run(work, text) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


# the same texts with the macro expanded by hand: refused, but not for a macro (the first stores x[0], which the spec
# `x[1:2]` does not, and the second writes `tmp`, a scratch buffer of no size)
CONTROLS = {
    "locals": (R5_LOCALS.replace("#define TWO float p, q\n", "").replace("  TWO;\n", "  float p, q;\n"),
               "prove", "bend rejected the proof of eq_ret"),
    "parameters": (R3_PARAMS.replace("#define b a, const float* b\n", "").replace(
        "float* b, float* c", "float* a, const float* b, float* c"),
                   "front-end", "index may reach 0, past the end of a buffer of 0"),
}


@pytest.mark.parametrize("name", CONTROLS)
def test_the_reproducers_with_the_macro_expanded_by_hand_are_refused_for_another_reason(name, work, capsys):
    text, stage, why = CONTROLS[name]
    assert "#define" not in text
    assert run(work, text) == cli.REFUSED
    out = capsys.readouterr().out
    assert f"stage  {stage}" in out and why in out and "expansion of the macro" not in out, out


def test_the_restrict_stage_refuses_before_clang_reads_the_text():
    with pytest.raises(clang.Reject, match="`__restrict__` on a parameter of `g`, whose parameter list names the macro `b`"):
        clang.device_restricts(R2B_RESTRICT)
    with pytest.raises(clang.Reject, match="whose parameter list names the macro `REST`"):
        clang.kernel_restricts(REFUSED["a macro that holds the rest of a kernel's parameters"][0])
    # a macro of the text that the parameters do not name does not matter, and a head without the word is left alone
    assert clang.device_restricts(FAITHFUL["a helper with __restrict__ and a number macro in its body"]) == {"g": ("o", "a")}
    assert clang.device_restricts(REFUSED["the parameters of a helper"][0]) == {}


def test_a_declaration_has_one_id_each():
    """Every variable, parameter and field of a text that is read has an id of its own: the declarators of one
    declaration, and those whose type a macro gives, included."""
    src = ("#define scalar_t float\nstruct S { scalar_t a, b; float c; };\n"
           "__device__ float h(scalar_t u, scalar_t w) { scalar_t t = u, s = w; return t + s; }\n"
           "__global__ void f(float* ret, const float* x) {\n  scalar_t p, q;\n  S v;\n  p = x[0];\n  q = x[1];\n"
           "  v.a = p;\n  ret[0] = h(p, q) + v.a;\n}\n")
    top = libclang_tree.tree(src, clang.PRELUDE, clang._ARGS)
    found = []

    def walk(node):
        if node.get("kind") in ("VarDecl", "ParmVarDecl", "FieldDecl") and "candidate.cu" in node["id"]:
            found.append(node)
        for k in node.get("inner", []):
            if isinstance(k, dict):
                walk(k)

    walk(top)
    names = [d["name"] for d in found]
    assert sorted(names) == sorted("a b c u w t s ret x p q v".split()), names
    ids = [d["id"] for d in found]
    assert len(set(ids)) == len(ids), [(d["name"], d["id"]) for d in found]


def test_the_declarations_of_two_instances_of_a_template_have_ids_of_their_own():
    """`sq<float>` and `sq<int>` have their parameter and their local at the places of the template's text; the id
    says which instance they are of, so the reader never takes one for the other."""
    src = ("template <typename T> __device__ T sq(T v) { T r = v * v; return r; }\n"
           "__global__ void f(float* ret, const float* x) {\n  ret[0] = sq(x[0]) + sq(2);\n}\n")
    top = libclang_tree.tree(src, clang.PRELUDE, clang._ARGS)
    instances, decls = [], []

    def walk(node, inside):
        if isinstance(node.get("referencedDecl"), dict) and "instance" in node["referencedDecl"]:
            instances.append(node["referencedDecl"]["instance"])
            walk(instances[-1], True)
        if inside and node.get("kind") in ("VarDecl", "ParmVarDecl"):
            decls.append((node["name"], node["id"]))
        for k in node.get("inner", []):
            if isinstance(k, dict):
                walk(k, inside)

    walk(top, False)
    assert len(instances) == 2, instances
    ids = [i for _, i in decls]
    assert sorted(n for n, _ in decls) == ["r", "r", "v", "v"] and len(set(ids)) == 4, decls


def test_two_declarations_that_would_have_one_id_are_refused(monkeypatch):
    """The second line of defence: with the macro's own tokens not told apart, as the reader once did, the
    declarators of `TWO` have one id, and the tree is refused for that."""
    monkeypatch.setattr(libclang_tree._Walk, "_by_macro", staticmethod(lambda cursor: False))
    with pytest.raises(libclang_tree.Unreadable, match="has the id of another declaration of the text"):
        libclang_tree.tree(R5_LOCALS, clang.PRELUDE, clang._ARGS)


def test_the_library_marks_the_names_that_a_macro_writes():
    ci, _ = libclang_tree._cindex()
    assert libclang_tree._macro_ids_are_marked(ci)


# -- every text compiles under NVRTC -------------------------------------------------------------------------------

def test_every_text_compiles_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    texts = {**FAITHFUL, **{n: t for n, (t, _, _) in REFUSED.items()}}
    # a function-like macro is valid C++ too: the reader refuses it for being a preprocessor feature it does not read
    for name, src in texts.items():
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
