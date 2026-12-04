"""Lexer and recursive-descent parser for the BAC surface language.

The language is specified by grammar/bac.y (checked LALR(1) by
tools/check-grammar.sh); this module implements the same productions with no
third-party dependencies. Every AST node carries a Span so that diagnostics
can point at source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Span:
    line: int
    col: int

    def __str__(self) -> str:
        return f"{self.line}:{self.col}"


class BacSyntaxError(Exception):
    def __init__(self, message: str, span: Span):
        super().__init__(f"{span}: {message}")
        self.code, self.span, self.detail = "BAC-E001", span, message


KEYWORDS = {
    "workflow", "budget", "tokens", "calls", "latency", "retry", "repairs",
    "read", "file", "after", "llm", "pure", "guard", "terminal", "diagnostics",
    "write", "to", "using", "reconstruct", "from_state", "by_call", "compensate",
    "scenario", "given", "fault", "on", "expect", "status", "success", "retries",
    "runs", "true", "false",
}

TOKEN_RE = re.compile(r"""
    (?P<ws>[ \t\r]+) | (?P<nl>\n) |
    (?P<line_comment>//[^\n]*) | (?P<block_comment>/\*.*?\*/) |
    (?P<duration>[0-9]+(?:ms|s|m|h)\b) | (?P<int>[0-9]+) |
    (?P<string>"(?:[^"\\\n]|\\.)*") |
    (?P<ident>[A-Za-z_][A-Za-z0-9_]*) |
    (?P<punct>[{}();,=])
""", re.S | re.X)


@dataclass(frozen=True)
class Token:
    kind: str          # keyword text, 'IDENT', 'STRING', 'INT', 'DURATION', punctuation, 'EOF'
    text: str
    span: Span


def tokenize(source: str) -> list[Token]:
    tokens, pos, line, col = [], 0, 1, 1
    while pos < len(source):
        m = TOKEN_RE.match(source, pos)
        if not m:
            raise BacSyntaxError(f"unexpected character {source[pos]!r}", Span(line, col))
        kind, text = m.lastgroup, m.group()
        span = Span(line, col)
        if kind == "ident" and text in KEYWORDS:
            tokens.append(Token(text, text, span))
        elif kind == "ident":
            tokens.append(Token("IDENT", text, span))
        elif kind == "string":
            tokens.append(Token("STRING", bytes(text[1:-1], "utf-8").decode("unicode_escape"), span))
        elif kind == "int":
            tokens.append(Token("INT", text, span))
        elif kind == "duration":
            tokens.append(Token("DURATION", text, span))
        elif kind == "punct":
            tokens.append(Token(text, text, span))
        newlines = text.count("\n")
        if newlines:
            line += newlines
            col = len(text) - text.rfind("\n")
        else:
            col += len(text)
        pos = m.end()
    tokens.append(Token("EOF", "", Span(line, col)))
    return tokens


# ---------------------------------------------------------------- AST
@dataclass
class NodeDecl:
    kind: str                       # read | llm | pure | guard | write
    name: str
    span: Span
    inputs: list[str] = field(default_factory=list)
    scopes: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    terminal: bool = False
    diagnostics: str | None = None
    tool: str | None = None
    reconstruct: str | None = None  # from_state | by_call
    compensator: str | None = None
    refs: dict[str, Span] = field(default_factory=dict)   # referenced name -> span of the reference


@dataclass
class Expectation:
    what: str                       # status | success | calls | repairs | retries | runs
    value: object
    span: Span
    node: str | None = None


@dataclass
class Scenario:
    title: str
    span: Span
    files: dict[str, str] = field(default_factory=dict)
    faults: list[tuple[str, str, Span]] = field(default_factory=list)   # (fault kind, node, span)
    expectations: list[Expectation] = field(default_factory=list)


@dataclass
class Workflow:
    name: str
    span: Span
    budget: dict[str, object] = field(default_factory=dict)
    retry: int | None = None
    repairs: int | None = None
    nodes: list[NodeDecl] = field(default_factory=list)
    scenarios: list[Scenario] = field(default_factory=list)


# ---------------------------------------------------------------- parser
class Parser:
    def __init__(self, source: str):
        self.tokens = tokenize(source)
        self.i = 0

    @property
    def tok(self) -> Token:
        return self.tokens[self.i]

    def at(self, *kinds: str) -> bool:
        return self.tok.kind in kinds

    def eat(self, *kinds: str) -> Token:
        if self.tok.kind not in kinds:
            want = " or ".join(repr(k) for k in kinds)
            got = repr(self.tok.text) if self.tok.kind != "EOF" else "end of input"
            raise BacSyntaxError(f"expected {want}, found {got}", self.tok.span)
        t = self.tok
        self.i += 1
        return t

    # program: workflow+
    def program(self) -> list[Workflow]:
        flows = [self.workflow()]
        while not self.at("EOF"):
            flows.append(self.workflow())
        return flows

    def workflow(self) -> Workflow:
        start = self.eat("workflow")
        wf = Workflow(self.eat("IDENT").text, start.span)
        self.eat("{")
        while not self.at("}"):
            self.item(wf)
        self.eat("}")
        return wf

    def item(self, wf: Workflow) -> None:
        if self.at("budget"):
            self.eat("budget")
            while True:
                key = self.eat("tokens", "calls", "latency")
                val = self.eat("DURATION" if key.kind == "latency" else "INT")
                wf.budget[key.kind] = val.text if key.kind == "latency" else int(val.text)
                if not self.at(","):
                    break
                self.eat(",")
            self.eat(";")
        elif self.at("retry", "repairs"):
            key = self.eat("retry", "repairs").kind
            setattr(wf, key, int(self.eat("INT").text))
            self.eat(";")
        elif self.at("scenario"):
            wf.scenarios.append(self.scenario())
        else:
            wf.nodes.append(self.node())

    def arguments(self, decl: NodeDecl) -> None:
        self.eat("(")
        if not self.at(")"):
            while True:
                t = self.eat("IDENT")
                decl.inputs.append(t.text); decl.refs.setdefault(t.text, t.span)
                if not self.at(","):
                    break
                self.eat(",")
        self.eat(")")

    def node(self) -> NodeDecl:
        kw = self.eat("read", "llm", "pure", "guard", "write")
        name = self.eat("IDENT")
        decl = NodeDecl(kw.kind, name.text, name.span)
        if kw.kind == "read":
            self.eat("="); self.eat("file")
            decl.scopes.append(self.eat("STRING").text)
            while self.at(","):
                self.eat(","); decl.scopes.append(self.eat("STRING").text)
            while self.at("after"):
                self.eat("after")
                t = self.eat("IDENT")
                decl.after.append(t.text); decl.refs.setdefault(t.text, t.span)
        elif kw.kind in ("llm", "pure"):
            self.arguments(decl)
        elif kw.kind == "guard":
            self.arguments(decl)
            while self.at("terminal", "diagnostics"):
                if self.eat("terminal", "diagnostics").kind == "terminal":
                    decl.terminal = True
                else:
                    decl.diagnostics = self.eat("IDENT").text
        else:  # write
            self.arguments(decl)
            self.eat("to"); self.eat("file")
            decl.scopes.append(self.eat("STRING").text)
            while self.at(","):
                self.eat(","); decl.scopes.append(self.eat("STRING").text)
            self.eat("using")
            decl.tool = self.eat("IDENT").text
            while self.at("reconstruct", "compensate"):
                if self.eat("reconstruct", "compensate").kind == "reconstruct":
                    decl.reconstruct = self.eat("from_state", "by_call").kind
                else:
                    self.eat("using")
                    decl.compensator = self.eat("IDENT").text
        self.eat(";")
        return decl

    def scenario(self) -> Scenario:
        start = self.eat("scenario")
        sc = Scenario(self.eat("STRING").text, start.span)
        self.eat("{")
        while not self.at("}"):
            if self.at("given"):
                self.eat("given"); self.eat("file")
                path = self.eat("STRING").text
                self.eat("=")
                sc.files[path] = self.eat("STRING").text
            elif self.at("fault"):
                t = self.eat("fault")
                kind = self.eat("IDENT").text
                self.eat("on")
                sc.faults.append((kind, self.eat("IDENT").text, t.span))
            else:
                t = self.eat("expect")
                what = self.eat("status", "success", "calls", "repairs", "retries", "runs").kind
                if what == "status":
                    sc.expectations.append(Expectation(what, self.eat("IDENT").text, t.span))
                elif what == "success":
                    sc.expectations.append(Expectation(what, self.eat("true", "false").kind == "true", t.span))
                elif what == "runs":
                    node = self.eat("IDENT").text
                    sc.expectations.append(Expectation(what, int(self.eat("INT").text), t.span, node))
                else:
                    sc.expectations.append(Expectation(what, int(self.eat("INT").text), t.span))
            self.eat(";")
        self.eat("}")
        return sc


def parse(source: str) -> list[Workflow]:
    return Parser(source).program()
