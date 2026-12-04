"""Tests for the BAC surface language (grammar/bac.y, src/bac/compiler)."""
import pathlib
import re
import shutil
import subprocess

import pytest

from bac.compiler import BacCompileError, compile_source, run_scenarios
from bac.compiler.syntax import KEYWORDS

ROOT = pathlib.Path(__file__).resolve().parents[1]

BINDINGS = {
    "fix_foo": {
        "patch": lambda src, delta=None: ["good2" if delta else "good1", "p"],
        "validate": lambda p: {"ok": True, "value": p},
        "verify": lambda s: {"ok": s[0][0].startswith("good"), "delta": "tests fail"},
    },
    "two_coders": {
        "coderA": lambda delta=None: ["goodA" if delta else "badA", "p"],
        "coderB": lambda delta=None: ["goodB", "p"],
        "valA": lambda p: {"ok": True, "value": p},
        "valB": lambda p: {"ok": True, "value": p},
        "build": lambda a, b: {"a.py": a[0][0].startswith("good"), "b.py": b[0][0].startswith("good")},
        "buildok": lambda res: {"ok": all(res.values()), "delta": "build fails",
                                "files": sorted(f for f, ok in res.items() if not ok)},
    },
}

SCENARIOS = []
for path in sorted((ROOT / "examples").glob("*.bac")):
    for name, cw in compile_source(path.read_text()).items():
        for sc in cw.workflow.scenarios:
            SCENARIOS.append(pytest.param(cw, sc, id=f"{path.stem}: {sc.title}"))


@pytest.mark.parametrize("cw,sc", SCENARIOS)
def test_example_scenarios(cw, sc):
    from bac.compiler import run_scenario
    result = run_scenario(cw, sc, BINDINGS[cw.name])
    assert result.passed, "\n".join(result.failures)


def errors(src):
    with pytest.raises(BacCompileError) as e:
        compile_source(src)
    return e.value.diagnostics


BASE = """
workflow t {
  read  r0 = file "foo.py";
  llm   patch(r0);
  guard validate(patch);
  write w(validate) to file "foo.py" using overwrite;
  read  r1 = file "foo.py" after w;
  %s
}
"""


def test_syntax_error_points_at_token():
    d = errors("workflow t { llm patch(r0) }")[0]
    assert d.code == "BAC-E001" and "expected ';'" in d.message and str(d.span) == "1:28"


def test_unknown_reference():
    d = errors(BASE % "guard verify(r9) terminal;")[0]
    assert d.code == "BAC-E102" and "r9" in d.message


def test_duplicate_node():
    assert errors(BASE % "guard verify(r1) terminal; llm patch(r0);")[0].code == "BAC-E101"


def test_cycle_has_witness():
    d = errors("workflow t { pure a(b); pure b(a); guard g(a) terminal; }")[0]
    assert d.code == "BAC-E201" and d.witness[0] == d.witness[-1] and set(d.witness) == {"a", "b"}


def test_writer_needs_gating_guard():
    src = 'workflow t { llm p(); write w(p) to file "x" using overwrite; read r = file "x" after w; guard g(r) terminal; }'
    assert errors(src)[0].code == "BAC-E202"


def test_w4_pre_write_read_through_parser():
    d = errors(BASE % "pure parser(r0); guard verify(r1, parser) terminal;")[0]
    assert d.code == "BAC-E204" and "outside every writer's input cone" in d.message


def test_w4_unobserved_writer():
    src = BASE.replace('  read  r1 = file "foo.py" after w;\n', "") % "guard verify(patch) terminal;"
    assert errors(src)[0].code == "BAC-E204"


def test_w5_two_writers():
    src = BASE % 'guard v2(patch); write w2(v2) to file "foo.py" using overwrite; guard verify(r1) terminal;'
    assert errors(src)[0].code == "BAC-E205"


def test_w6_unordered_read():
    src = BASE % 'read r2 = file "foo.py"; guard verify(r1) terminal; guard v3(r2) terminal;'
    assert errors(src)[0].code == "BAC-E206"


def test_a1_git_commit_rejected():
    src = BASE.replace("using overwrite", "using git_commit") % "guard verify(r1) terminal;"
    assert errors(src)[0].code == "BAC-E210"


def test_terminal_declarations_checked():
    assert errors(BASE % "guard verify(r1);")[0].code == "BAC-E302"
    codes = {d.code for d in errors(BASE % "guard verify(r1) terminal; guard g2(verify) terminal;")}
    assert "BAC-E301" in codes


def test_multi_scope_read_reported():
    d = errors(BASE % 'read rb = file "foo.py", "bar.py" after w; guard verify(r1, rb) terminal;')[0]
    assert d.code == "BAC-E401"


def test_parser_keywords_match_grammar_tokens():
    grammar = (ROOT / "grammar" / "bac.y").read_text()
    tokens = set()
    for line in re.findall(r"^%token (.+)$", grammar, re.M):
        tokens |= set(line.split())
    tokens -= {"IDENT", "STRING", "INT", "DURATION"}
    assert {t.lower() for t in tokens} == KEYWORDS


@pytest.mark.skipif(shutil.which("bison") is None, reason="GNU Bison not installed")
def test_grammar_is_lalr1(tmp_path):
    out = subprocess.run([str(ROOT / "tools" / "check-grammar.sh"), str(ROOT / "grammar" / "bac.y"),
                          str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "LALR(1)" in out.stdout


def test_w4_cross_file_coder_allowed():
    """Refined W4: the coder of load.py reads the pre-write parse.py, but its output reaches the
    terminal guard only through its own writer and a post-write read."""
    src = """
workflow t {
  read  src = file "parse.py";
  read  src2 = file "load.py";
  llm   code_p(src);
  llm   code_l(src, src2);
  guard vp(code_p);
  guard vl(code_l);
  write wp(vp) to file "parse.py" using overwrite;
  write wl(vl) to file "load.py" using overwrite;
  read  r1 = file "parse.py" after wp;
  read  r2 = file "load.py" after wl;
  guard ok(r1, r2) terminal;
}
"""
    assert "t" in compile_source(src)
    assert "t" in compile_source(src, engine="runtime")
