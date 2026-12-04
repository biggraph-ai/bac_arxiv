"""BAC-Build-mini: small local repository-repair tasks with seeded bugs.

Each task has buggy source files, visible tests (the agent may run them), hidden
tests (only the oracle runs them), the files to edit, and gold contents. Tasks
use the standard library only and run with pytest in a subprocess, so no
Docker is needed. This set validates the pipeline; it is not the BAC-Build
benchmark of the paper.
"""

TASKS = []


def task(id, issue, files, edit, gold, hidden):
    TASKS.append(dict(id=id, issue=issue.strip(), files=files, edit=edit, gold=gold, hidden=hidden))


task("slugify", """
slugify() should lowercase the text, drop punctuation, and join words with single
hyphens. It currently keeps punctuation and produces double hyphens.""",
    files={"slug.py": "def slugify(text):\n    return text.lower().replace(' ', '-')\n",
           "tests/test_slug.py": "from slug import slugify\n\ndef test_basic():\n    assert slugify('Hello World') == 'hello-world'\n\ndef test_punct():\n    assert slugify('Hi, there!') == 'hi-there'\n"},
    edit=["slug.py"],
    gold={"slug.py": "import re\n\n\ndef slugify(text):\n    words = re.findall(r'[a-z0-9]+', text.lower())\n    return '-'.join(words)\n"},
    hidden={"test_hidden_slug.py": "from slug import slugify\n\ndef test_spaces():\n    assert slugify('  a   b ') == 'a-b'\n\ndef test_digits():\n    assert slugify('Top 10 Tips') == 'top-10-tips'\n"})

task("median", """
median() returns the wrong value for lists of even length: it should average the
two middle elements. It must not modify its argument.""",
    files={"stats.py": "def median(xs):\n    xs.sort()\n    return xs[len(xs) // 2]\n",
           "tests/test_stats.py": "from stats import median\n\ndef test_odd():\n    assert median([3, 1, 2]) == 2\n\ndef test_even():\n    assert median([4, 1, 3, 2]) == 2.5\n"},
    edit=["stats.py"],
    gold={"stats.py": "def median(xs):\n    ys = sorted(xs)\n    n = len(ys)\n    mid = n // 2\n    if n % 2:\n        return ys[mid]\n    return (ys[mid - 1] + ys[mid]) / 2\n"},
    hidden={"test_hidden_stats.py": "from stats import median\n\ndef test_no_mutation():\n    xs = [3, 1, 2]\n    median(xs)\n    assert xs == [3, 1, 2]\n\ndef test_pair():\n    assert median([1, 2]) == 1.5\n"})

task("roman", """
to_roman() ignores subtractive notation: 4 must be IV, 9 IX, 40 XL, 90 XC,
400 CD and 900 CM.""",
    files={"roman.py": "VALUES = [(1000, 'M'), (500, 'D'), (100, 'C'), (50, 'L'), (10, 'X'), (5, 'V'), (1, 'I')]\n\n\ndef to_roman(n):\n    out = ''\n    for v, s in VALUES:\n        while n >= v:\n            out += s\n            n -= v\n    return out\n",
           "tests/test_roman.py": "from roman import to_roman\n\ndef test_simple():\n    assert to_roman(3) == 'III'\n\ndef test_four():\n    assert to_roman(4) == 'IV'\n"},
    edit=["roman.py"],
    gold={"roman.py": "VALUES = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'),\n          (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]\n\n\ndef to_roman(n):\n    out = ''\n    for v, s in VALUES:\n        while n >= v:\n            out += s\n            n -= v\n    return out\n"},
    hidden={"test_hidden_roman.py": "from roman import to_roman\n\ndef test_1994():\n    assert to_roman(1994) == 'MCMXCIV'\n\ndef test_49():\n    assert to_roman(49) == 'XLIX'\n"})

task("intervals", """
merge() should merge overlapping and touching intervals (end == next start) and
return them sorted. It currently misses touching intervals and assumes sorted input.""",
    files={"intervals.py": "def merge(iv):\n    out = []\n    for a, b in iv:\n        if out and a < out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out\n",
           "tests/test_intervals.py": "from intervals import merge\n\ndef test_overlap():\n    assert merge([[1, 3], [2, 4]]) == [[1, 4]]\n\ndef test_touch():\n    assert merge([[1, 2], [2, 3]]) == [[1, 3]]\n"},
    edit=["intervals.py"],
    gold={"intervals.py": "def merge(iv):\n    out = []\n    for a, b in sorted(iv):\n        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out\n"},
    hidden={"test_hidden_intervals.py": "from intervals import merge\n\ndef test_unsorted():\n    assert merge([[5, 6], [1, 2], [2, 3]]) == [[1, 3], [5, 6]]\n"})

task("lru", """
LRU.get() must mark a key as most recently used, and put() on a full cache must
evict the least recently used key, not the oldest inserted.""",
    files={"lru.py": "class LRU:\n    def __init__(self, cap):\n        self.cap, self.d = cap, {}\n\n    def get(self, k):\n        return self.d.get(k)\n\n    def put(self, k, v):\n        if k not in self.d and len(self.d) >= self.cap:\n            del self.d[next(iter(self.d))]\n        self.d[k] = v\n",
           "tests/test_lru.py": "from lru import LRU\n\ndef test_evict():\n    c = LRU(2)\n    c.put('a', 1); c.put('b', 2); c.get('a'); c.put('c', 3)\n    assert c.get('b') is None and c.get('a') == 1\n"},
    edit=["lru.py"],
    gold={"lru.py": "from collections import OrderedDict\n\n\nclass LRU:\n    def __init__(self, cap):\n        self.cap, self.d = cap, OrderedDict()\n\n    def get(self, k):\n        if k not in self.d:\n            return None\n        self.d.move_to_end(k)\n        return self.d[k]\n\n    def put(self, k, v):\n        if k in self.d:\n            self.d.move_to_end(k)\n        elif len(self.d) >= self.cap:\n            self.d.popitem(last=False)\n        self.d[k] = v\n"},
    hidden={"test_hidden_lru.py": "from lru import LRU\n\ndef test_update_refreshes():\n    c = LRU(2)\n    c.put('a', 1); c.put('b', 2); c.put('a', 9); c.put('c', 3)\n    assert c.get('a') == 9 and c.get('b') is None\n"})

task("config", """
Two bugs. parse_line() in parse.py must ignore comments (# to end of line) and
blank lines, returning None for them. load() in load.py must apply defaults for
missing keys instead of raising KeyError.""",
    files={"parse.py": "def parse_line(line):\n    k, v = line.split('=', 1)\n    return k.strip(), v.strip()\n",
           "load.py": "from parse import parse_line\n\nDEFAULTS = {'port': '8080', 'host': 'localhost'}\n\n\ndef load(text):\n    cfg = dict(parse_line(l) for l in text.splitlines())\n    return {k: cfg[k] for k in DEFAULTS}\n",
           "tests/test_config.py": "from load import load\nfrom parse import parse_line\n\ndef test_parse_skips_comment_lines():\n    assert parse_line('# only a comment') is None and parse_line('') is None\n\ndef test_comment():\n    assert load('port=1 # web\\n# note\\n\\nhost=h') == {'port': '1', 'host': 'h'}\n\ndef test_default():\n    assert load('host=x') == {'port': '8080', 'host': 'x'}\n"},
    edit=["parse.py", "load.py"],
    gold={"parse.py": "def parse_line(line):\n    line = line.split('#', 1)[0].strip()\n    if not line:\n        return None\n    k, v = line.split('=', 1)\n    return k.strip(), v.strip()\n",
          "load.py": "from parse import parse_line\n\nDEFAULTS = {'port': '8080', 'host': 'localhost'}\n\n\ndef load(text):\n    cfg = dict(DEFAULTS)\n    for line in text.splitlines():\n        kv = parse_line(line)\n        if kv:\n            cfg[kv[0]] = kv[1]\n    return {k: cfg[k] for k in DEFAULTS}\n"},
    hidden={"test_hidden_config.py": "from load import load\nfrom parse import parse_line\n\ndef test_empty():\n    assert load('') == {'port': '8080', 'host': 'localhost'}\n\ndef test_blank_line():\n    assert parse_line('   ') is None\n"})

task("calc", """
Two bugs. tokenize() in lexer.py must read multi-digit numbers as one token.
evaluate() in calc.py must give * and / precedence over + and -.""",
    files={"lexer.py": "def tokenize(s):\n    return [c for c in s if not c.isspace()]\n",
           "calc.py": "from lexer import tokenize\n\n\ndef evaluate(s):\n    toks = tokenize(s)\n    acc = int(toks[0])\n    for op, n in zip(toks[1::2], toks[2::2]):\n        n = int(n)\n        acc = {'+': acc + n, '-': acc - n, '*': acc * n, '/': acc // n}[op]\n    return acc\n",
           "tests/test_calc.py": "from calc import evaluate\n\ndef test_digits():\n    assert evaluate('12 + 30') == 42\n\ndef test_precedence():\n    assert evaluate('2 + 3 * 4') == 14\n"},
    edit=["lexer.py", "calc.py"],
    gold={"lexer.py": "def tokenize(s):\n    toks, num = [], ''\n    for c in s:\n        if c.isdigit():\n            num += c\n            continue\n        if num:\n            toks.append(num)\n            num = ''\n        if not c.isspace():\n            toks.append(c)\n    if num:\n        toks.append(num)\n    return toks\n",
          "calc.py": "from lexer import tokenize\n\n\ndef evaluate(s):\n    toks = tokenize(s)\n    terms, ops = [int(toks[0])], []\n    for op, n in zip(toks[1::2], toks[2::2]):\n        n = int(n)\n        if op == '*':\n            terms[-1] *= n\n        elif op == '/':\n            terms[-1] //= n\n        else:\n            ops.append(op)\n            terms.append(n)\n    acc = terms[0]\n    for op, n in zip(ops, terms[1:]):\n        acc = acc + n if op == '+' else acc - n\n    return acc\n"},
    hidden={"test_hidden_calc.py": "from calc import evaluate\n\ndef test_mixed():\n    assert evaluate('10 - 6 / 3 + 2 * 5') == 18\n"})

task("dates", """
Two bugs. parse_date() in dates.py returns months off by one (January is 1, not 0).
format_report() in report.py must print dates as YYYY-MM-DD, zero-padded to four year digits
and two month and day digits.""",
    files={"dates.py": "def parse_date(s):\n    y, m, d = (int(x) for x in s.split('/'))\n    return (y, m - 1, d)\n",
           "report.py": "from dates import parse_date\n\n\ndef format_report(s):\n    y, m, d = parse_date(s)\n    return f'{y}-{m}-{d}'\n",
           "tests/test_report.py": "from dates import parse_date\nfrom report import format_report\n\ndef test_parse_months_from_one():\n    assert parse_date('2026/1/5') == (2026, 1, 5)\n\ndef test_pad():\n    assert format_report('2026/1/5') == '2026-01-05'\n\ndef test_pad_year():\n    assert format_report('87/3/4') == '0087-03-04'\n"},
    edit=["dates.py", "report.py"],
    gold={"dates.py": "def parse_date(s):\n    y, m, d = (int(x) for x in s.split('/'))\n    return (y, m, d)\n",
          "report.py": "from dates import parse_date\n\n\ndef format_report(s):\n    y, m, d = parse_date(s)\n    return f'{y:04d}-{m:02d}-{d:02d}'\n"},
    hidden={"test_hidden_dates.py": "from dates import parse_date\nfrom report import format_report\n\ndef test_parse():\n    assert parse_date('2026/12/31') == (2026, 12, 31)\n\ndef test_report():\n    assert format_report('999/10/10') == '0999-10-10'\n"})

GOLD = {t["id"]: t["gold"] for t in TASKS}
