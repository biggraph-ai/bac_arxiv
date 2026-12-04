"""BAC-Build-local: multi-module repair tasks that need planning and localization.

Each task is a small package of four modules with a visible test file per module.
Two modules carry independent seeded bugs; the other two are correct and must be
left alone. Some bugs surface in another module's tests (a caller fails because a
helper is wrong), so the failing test does not always name the file to fix. The
workflow therefore plans first: one LLM call reads every module and names the
files to change, then one coder per module edits it.

Tasks use the standard library only and run with pytest in a subprocess, so no
Docker is needed. `split` is "dev" (used to tune the harness) or "heldout" (run
once, for results); the two splits share no bug. Every function a hidden test
calls is also called by a visible test (tests/test_tasks.py checks this).
"""
from textwrap import dedent

TASKS = []


def D(s):
    return dedent(s).lstrip("\n")


def task(id, split, issue, modules, tests, gold, hidden):
    files = {**{k: D(v) for k, v in modules.items()}, **{f"tests/{k}": D(v) for k, v in tests.items()}}
    TASKS.append(dict(id=id, split=split, issue=D(issue).strip(), files=files, edit=sorted(modules),
                      gold={k: D(v) for k, v in gold.items()}, hidden={k: D(v) for k, v in hidden.items()},
                      plan=True))


# --------------------------------------------------------------------------- dev

task("inventory", "dev", """
    Stock.remove() lets the count go negative; it must raise ValueError instead and leave
    the count unchanged. order_total() ignores quantities: each line is (name, qty).""",
    modules={
        "stock.py": """
            class Stock:
                def __init__(self):
                    self.counts = {}

                def add(self, name, n):
                    self.counts[name] = self.counts.get(name, 0) + n

                def remove(self, name, n):
                    self.counts[name] = self.counts.get(name, 0) - n

                def count(self, name):
                    return self.counts.get(name, 0)
            """,
        "pricing.py": """
            def order_total(lines, prices):
                return sum(prices[name] for name, qty in lines)
            """,
        "report.py": """
            def format_line(name, qty):
                return f"{name}: {qty}"
            """,
        "money.py": """
            def round2(x):
                return round(x + 0.0, 2)
            """},
    tests={
        "test_stock.py": """
            import pytest
            from stock import Stock

            def test_add_remove():
                s = Stock(); s.add('nut', 5); s.remove('nut', 2)
                assert s.count('nut') == 3

            def test_no_negative():
                s = Stock(); s.add('bolt', 1)
                with pytest.raises(ValueError):
                    s.remove('bolt', 2)
                assert s.count('bolt') == 1
            """,
        "test_pricing.py": """
            from pricing import order_total

            def test_qty():
                assert order_total([('a', 2), ('b', 1)], {'a': 3, 'b': 5}) == 11
            """,
        "test_report.py": """
            from report import format_line

            def test_line():
                assert format_line('nut', 3) == 'nut: 3'
            """,
        "test_money.py": """
            from money import round2

            def test_round():
                assert round2(2.345) in (2.35, 2.34)
            """},
    gold={
        "stock.py": """
            class Stock:
                def __init__(self):
                    self.counts = {}

                def add(self, name, n):
                    self.counts[name] = self.counts.get(name, 0) + n

                def remove(self, name, n):
                    have = self.counts.get(name, 0)
                    if n > have:
                        raise ValueError(f"only {have} {name} in stock")
                    self.counts[name] = have - n

                def count(self, name):
                    return self.counts.get(name, 0)
            """,
        "pricing.py": """
            def order_total(lines, prices):
                return sum(prices[name] * qty for name, qty in lines)
            """},
    hidden={
        "test_hidden_inventory.py": """
            import pytest
            from stock import Stock
            from pricing import order_total

            def test_missing_item():
                s = Stock()
                with pytest.raises(ValueError):
                    s.remove('gear', 1)
                assert s.count('gear') == 0

            def test_exact():
                s = Stock(); s.add('x', 2); s.remove('x', 2)
                assert s.count('x') == 0

            def test_total():
                assert order_total([('x', 4)], {'x': 2.5}) == 10
                assert order_total([], {}) == 0
            """})

task("textkit", "dev", """
    word_counts() miscounts text with tabs, newlines or repeated spaces: tokenize() must
    split on any whitespace and drop empty tokens. top_words() must order by count
    (highest first) and break ties alphabetically.""",
    modules={
        "tokens.py": """
            def tokenize(text):
                return text.lower().split(' ')
            """,
        "counts.py": """
            from tokens import tokenize

            def word_counts(text):
                out = {}
                for w in tokenize(text):
                    out[w] = out.get(w, 0) + 1
                return out
            """,
        "top.py": """
            def top_words(counts, k):
                return [w for w, c in sorted(counts.items(), key=lambda kv: kv[1])][:k]
            """,
        "normalize.py": """
            def normalize(text):
                return " ".join(text.strip().lower().split())
            """},
    tests={
        "test_tokens.py": """
            from tokens import tokenize

            def test_simple():
                assert tokenize('A b') == ['a', 'b']
            """,
        "test_counts.py": """
            from counts import word_counts

            def test_whitespace():
                assert word_counts('a  b\\ta\\n') == {'a': 2, 'b': 1}
            """,
        "test_top.py": """
            from top import top_words

            def test_order():
                assert top_words({'b': 2, 'a': 2, 'c': 5, 'd': 1}, 3) == ['c', 'a', 'b']
            """,
        "test_normalize.py": """
            from normalize import normalize

            def test_norm():
                assert normalize('  Hello   World ') == 'hello world'
            """},
    gold={
        "tokens.py": """
            def tokenize(text):
                return text.lower().split()
            """,
        "top.py": """
            def top_words(counts, k):
                return [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][:k]
            """},
    hidden={
        "test_hidden_textkit.py": """
            from tokens import tokenize
            from counts import word_counts
            from top import top_words

            def test_empty():
                assert tokenize('   ') == []
                assert word_counts('') == {}

            def test_newlines():
                assert word_counts('x\\n\\nx  y') == {'x': 2, 'y': 1}

            def test_ties():
                assert top_words({'z': 1, 'y': 1, 'x': 3}, 2) == ['x', 'y']
            """})

task("geometry", "dev", """
    dot() returns the wrong value: it must be the sum of pairwise products.
    perimeter() of a polygon forgets the closing edge from the last point back to the
    first.""",
    modules={
        "vec.py": """
            def add(a, b):
                return tuple(x + y for x, y in zip(a, b))

            def dot(a, b):
                return sum(x + y for x, y in zip(a, b))
            """,
        "poly.py": """
            import math

            def perimeter(points):
                total = 0.0
                for (x1, y1), (x2, y2) in zip(points, points[1:]):
                    total += math.hypot(x2 - x1, y2 - y1)
                return total
            """,
        "shapes.py": """
            def rect_area(w, h):
                return w * h
            """,
        "units.py": """
            def cm_to_m(cm):
                return cm / 100
            """},
    tests={
        "test_vec.py": """
            from vec import add, dot

            def test_add():
                assert add((1, 2), (3, 4)) == (4, 6)

            def test_dot():
                assert dot((1, 2), (3, 4)) == 11
            """,
        "test_poly.py": """
            from poly import perimeter

            def test_square():
                assert perimeter([(0, 0), (1, 0), (1, 1), (0, 1)]) == 4
            """,
        "test_shapes.py": """
            from shapes import rect_area

            def test_area():
                assert rect_area(2, 3) == 6
            """,
        "test_units.py": """
            from units import cm_to_m

            def test_cm():
                assert cm_to_m(250) == 2.5
            """},
    gold={
        "vec.py": """
            def add(a, b):
                return tuple(x + y for x, y in zip(a, b))

            def dot(a, b):
                return sum(x * y for x, y in zip(a, b))
            """,
        "poly.py": """
            import math

            def perimeter(points):
                total = 0.0
                n = len(points)
                for i in range(n):
                    (x1, y1), (x2, y2) = points[i], points[(i + 1) % n]
                    total += math.hypot(x2 - x1, y2 - y1)
                return total
            """},
    hidden={
        "test_hidden_geometry.py": """
            from vec import dot
            from poly import perimeter

            def test_dot3():
                assert dot((1, 0, 2), (4, 5, 6)) == 16

            def test_triangle():
                assert abs(perimeter([(0, 0), (3, 0), (3, 4)]) - 12) < 1e-9
            """})

task("agenda", "dev", """
    Times like "09:30" are parsed wrongly: to_minutes() must return minutes after
    midnight (09:30 -> 570), and the agenda's durations are wrong as a result.
    overlaps() must treat intervals that only touch (one ends when the other starts)
    as not overlapping.""",
    modules={
        "timeparse.py": """
            def to_minutes(hhmm):
                h, m = hhmm.split(':')
                return int(h) * 100 + int(m)
            """,
        "agenda.py": """
            from timeparse import to_minutes

            def duration(start, end):
                return to_minutes(end) - to_minutes(start)
            """,
        "overlap.py": """
            def overlaps(a, b):
                return a[0] <= b[1] and b[0] <= a[1]
            """,
        "fmt.py": """
            def hhmm(minutes):
                return f"{minutes // 60:02d}:{minutes % 60:02d}"
            """},
    tests={
        "test_timeparse.py": """
            from timeparse import to_minutes

            def test_midnight():
                assert to_minutes('00:05') == 5
            """,
        "test_agenda.py": """
            from agenda import duration

            def test_duration():
                assert duration('09:30', '10:15') == 45
            """,
        "test_overlap.py": """
            from overlap import overlaps

            def test_overlap():
                assert overlaps((1, 5), (4, 8))

            def test_touching():
                assert not overlaps((1, 5), (5, 8))
            """,
        "test_fmt.py": """
            from fmt import hhmm

            def test_fmt():
                assert hhmm(570) == '09:30'
            """},
    gold={
        "timeparse.py": """
            def to_minutes(hhmm):
                h, m = hhmm.split(':')
                return int(h) * 60 + int(m)
            """,
        "overlap.py": """
            def overlaps(a, b):
                return a[0] < b[1] and b[0] < a[1]
            """},
    hidden={
        "test_hidden_agenda.py": """
            from timeparse import to_minutes
            from agenda import duration
            from overlap import overlaps

            def test_evening():
                assert to_minutes('23:59') == 1439
                assert duration('08:50', '12:10') == 200

            def test_disjoint_and_nested():
                assert not overlaps((0, 2), (3, 4))
                assert overlaps((0, 10), (2, 3))
                assert not overlaps((7, 9), (1, 7))
            """})

task("bank", "dev", """
    Account.withdraw() lets the balance go below zero; it must raise ValueError and
    leave the balance unchanged. ledger_balance() must subtract entries of kind "fee"
    (it currently adds them).""",
    modules={
        "account.py": """
            class Account:
                def __init__(self, balance=0):
                    self.balance = balance

                def deposit(self, amount):
                    self.balance += amount

                def withdraw(self, amount):
                    self.balance -= amount
            """,
        "ledger.py": """
            def ledger_balance(entries):
                return sum(amount for kind, amount in entries)
            """,
        "interest.py": """
            def simple_interest(principal, rate, years):
                return principal * rate * years
            """,
        "ids.py": """
            def account_id(n):
                return f"AC{n:05d}"
            """},
    tests={
        "test_account.py": """
            import pytest
            from account import Account

            def test_withdraw():
                a = Account(10); a.withdraw(4)
                assert a.balance == 6

            def test_overdraw():
                a = Account(3)
                with pytest.raises(ValueError):
                    a.withdraw(5)
                assert a.balance == 3
            """,
        "test_ledger.py": """
            from ledger import ledger_balance

            def test_fee():
                assert ledger_balance([('deposit', 100), ('fee', 5)]) == 95
            """,
        "test_interest.py": """
            from interest import simple_interest

            def test_si():
                assert simple_interest(1000, 0.05, 2) == 100
            """,
        "test_ids.py": """
            from ids import account_id

            def test_id():
                assert account_id(42) == 'AC00042'
            """},
    gold={
        "account.py": """
            class Account:
                def __init__(self, balance=0):
                    self.balance = balance

                def deposit(self, amount):
                    self.balance += amount

                def withdraw(self, amount):
                    if amount > self.balance:
                        raise ValueError("insufficient funds")
                    self.balance -= amount
            """,
        "ledger.py": """
            def ledger_balance(entries):
                return sum(-amount if kind == 'fee' else amount for kind, amount in entries)
            """},
    hidden={
        "test_hidden_bank.py": """
            import pytest
            from account import Account
            from ledger import ledger_balance

            def test_exact_withdraw():
                a = Account(5); a.withdraw(5)
                assert a.balance == 0
                with pytest.raises(ValueError):
                    a.withdraw(1)

            def test_many():
                assert ledger_balance([('fee', 1), ('fee', 2), ('deposit', 10)]) == 7
                assert ledger_balance([]) == 0
            """})

task("csvlite", "dev", """
    read_table() breaks on quoted fields: split_row() must keep commas inside double
    quotes and strip the quotes. coerce() must return an int for whole numbers, a float
    for decimals, and the original string otherwise.""",
    modules={
        "split.py": """
            def split_row(line):
                return line.rstrip('\\n').split(',')
            """,
        "coerce.py": """
            def coerce(s):
                try:
                    return int(s)
                except ValueError:
                    return s
            """,
        "table.py": """
            from split import split_row
            from coerce import coerce

            def read_table(text):
                lines = [l for l in text.splitlines() if l.strip()]
                head = split_row(lines[0])
                return [dict(zip(head, map(coerce, split_row(l)))) for l in lines[1:]]
            """,
        "headers.py": """
            def clean_header(h):
                return h.strip().lower().replace(' ', '_')
            """},
    tests={
        "test_split.py": """
            from split import split_row

            def test_plain():
                assert split_row('a,b') == ['a', 'b']
            """,
        "test_coerce.py": """
            from coerce import coerce

            def test_values():
                assert coerce('3') == 3 and coerce('2.5') == 2.5 and coerce('x') == 'x'
            """,
        "test_table.py": """
            from table import read_table

            def test_quoted():
                rows = read_table('name,city\\n"Doe, J",Paris\\n')
                assert rows == [{'name': 'Doe, J', 'city': 'Paris'}]
            """,
        "test_headers.py": """
            from headers import clean_header

            def test_header():
                assert clean_header(' Unit Price ') == 'unit_price'
            """},
    gold={
        "split.py": """
            def split_row(line):
                out, cur, quoted = [], '', False
                for ch in line.rstrip('\\n'):
                    if ch == '"':
                        quoted = not quoted
                    elif ch == ',' and not quoted:
                        out.append(cur)
                        cur = ''
                    else:
                        cur += ch
                out.append(cur)
                return out
            """,
        "coerce.py": """
            def coerce(s):
                try:
                    return int(s)
                except ValueError:
                    pass
                try:
                    return float(s)
                except ValueError:
                    return s
            """},
    hidden={
        "test_hidden_csvlite.py": """
            from split import split_row
            from coerce import coerce
            from table import read_table

            def test_more_quotes():
                assert split_row('"a,b",c,"d"') == ['a,b', 'c', 'd']

            def test_coerce_more():
                assert coerce('-4') == -4 and coerce('0.125') == 0.125 and coerce('1e') == '1e'

            def test_numbers():
                assert read_table('n,v\\nx,"1.5"\\n') == [{'n': 'x', 'v': 1.5}]
            """})

# ----------------------------------------------------------------------- held-out

task("grades", "heldout", """
    letter() puts boundary scores in the wrong band: 90 and above is "A", 80 to 89 "B",
    70 to 79 "C", below 70 "F". mean_score() truncates; it must return the exact mean.""",
    modules={
        "letter.py": """
            def letter(score):
                if score > 90:
                    return 'A'
                if score > 80:
                    return 'B'
                if score > 70:
                    return 'C'
                return 'F'
            """,
        "average.py": """
            def mean_score(scores):
                return sum(scores) // len(scores)
            """,
        "rank.py": """
            def rank(names_scores):
                return [n for n, s in sorted(names_scores, key=lambda x: (-x[1], x[0]))]
            """,
        "roster.py": """
            def initials(name):
                return ''.join(p[0].upper() for p in name.split())
            """},
    tests={
        "test_letter.py": """
            from letter import letter

            def test_bands():
                assert letter(95) == 'A' and letter(90) == 'A' and letter(80) == 'B' and letter(69) == 'F'
            """,
        "test_average.py": """
            from average import mean_score

            def test_mean():
                assert mean_score([90, 85]) == 87.5
            """,
        "test_rank.py": """
            from rank import rank

            def test_rank():
                assert rank([('b', 80), ('a', 80), ('c', 95)]) == ['c', 'a', 'b']
            """,
        "test_roster.py": """
            from roster import initials

            def test_initials():
                assert initials('ada lovelace') == 'AL'
            """},
    gold={
        "letter.py": """
            def letter(score):
                if score >= 90:
                    return 'A'
                if score >= 80:
                    return 'B'
                if score >= 70:
                    return 'C'
                return 'F'
            """,
        "average.py": """
            def mean_score(scores):
                return sum(scores) / len(scores)
            """},
    hidden={
        "test_hidden_grades.py": """
            from letter import letter
            from average import mean_score

            def test_edges():
                assert [letter(s) for s in (70, 79, 89, 100, 0)] == ['C', 'C', 'B', 'A', 'F']

            def test_mean_more():
                assert mean_score([1, 2]) == 1.5 and mean_score([7]) == 7
            """})

task("cart", "heldout", """
    A 10% discount is subtracted as 10 currency units: apply_discount(total, pct) must
    subtract pct percent. checkout() must apply tax to the discounted subtotal, not the
    original one.""",
    modules={
        "discount.py": """
            def apply_discount(total, pct):
                return total - pct
            """,
        "checkout.py": """
            from discount import apply_discount
            from tax import add_tax

            def checkout(subtotal, pct, rate):
                taxed = add_tax(subtotal, rate)
                return round(taxed - (subtotal - apply_discount(subtotal, pct)), 2)
            """,
        "tax.py": """
            def add_tax(amount, rate):
                return amount * (1 + rate)
            """,
        "money.py": """
            def fmt(amount):
                return f"${amount:,.2f}"
            """},
    tests={
        "test_discount.py": """
            from discount import apply_discount

            def test_pct():
                assert apply_discount(200, 10) == 180
            """,
        "test_checkout.py": """
            from checkout import checkout

            def test_checkout():
                assert checkout(100, 20, 0.10) == 88.0
            """,
        "test_tax.py": """
            from tax import add_tax

            def test_tax():
                assert abs(add_tax(50, 0.2) - 60) < 1e-9
            """,
        "test_money.py": """
            from money import fmt

            def test_fmt():
                assert fmt(1234.5) == '$1,234.50'
            """},
    gold={
        "discount.py": """
            def apply_discount(total, pct):
                return total * (1 - pct / 100)
            """,
        "checkout.py": """
            from discount import apply_discount
            from tax import add_tax

            def checkout(subtotal, pct, rate):
                return round(add_tax(apply_discount(subtotal, pct), rate), 2)
            """},
    hidden={
        "test_hidden_cart.py": """
            from discount import apply_discount
            from checkout import checkout

            def test_zero_and_full():
                assert apply_discount(80, 0) == 80 and apply_discount(80, 100) == 0

            def test_checkout_more():
                assert checkout(50, 10, 0.2) == 54.0
                assert checkout(10, 0, 0) == 10.0
            """})

task("climate", "heldout", """
    c_to_f() is wrong (0 C must be 32 F, 100 C must be 212 F), so heat alerts fire at the
    wrong temperatures. hottest() must return the highest reading, not the lowest.""",
    modules={
        "convert.py": """
            def c_to_f(c):
                return 9 / 5 * (c + 32)
            """,
        "alerts.py": """
            from convert import c_to_f

            def heat_alert(celsius, limit_f=95):
                return c_to_f(celsius) >= limit_f
            """,
        "stats.py": """
            def hottest(readings):
                return min(readings)
            """,
        "parse.py": """
            def parse_reading(s):
                return float(s.strip().rstrip('C'))
            """},
    tests={
        "test_convert.py": """
            from convert import c_to_f

            def test_freezing():
                assert c_to_f(0) == 32
            """,
        "test_alerts.py": """
            from alerts import heat_alert

            def test_alert():
                assert heat_alert(36) and not heat_alert(30)
            """,
        "test_stats.py": """
            from stats import hottest

            def test_hottest():
                assert hottest([20.5, 31.0, 25.0]) == 31.0
            """,
        "test_parse.py": """
            from parse import parse_reading

            def test_parse():
                assert parse_reading(' 21.5C ') == 21.5
            """},
    gold={
        "convert.py": """
            def c_to_f(c):
                return c * 9 / 5 + 32
            """,
        "stats.py": """
            def hottest(readings):
                return max(readings)
            """},
    hidden={
        "test_hidden_climate.py": """
            from convert import c_to_f
            from alerts import heat_alert
            from stats import hottest

            def test_boiling():
                assert c_to_f(100) == 212 and c_to_f(-40) == -40

            def test_alert_edge():
                assert heat_alert(35) and not heat_alert(34.9)

            def test_single():
                assert hottest([-3.0]) == -3.0 and hottest([-5.0, -1.0]) == -1.0
            """})

task("library", "heldout", """
    search() must match titles case-insensitively. due_date() gives loans one week; the
    loan period is 14 days.""",
    modules={
        "catalog.py": """
            def search(titles, query):
                return [t for t in titles if query in t]
            """,
        "loans.py": """
            import datetime

            def due_date(start):
                return start + datetime.timedelta(days=7)
            """,
        "fines.py": """
            def fine(days_late, rate=0.25):
                return max(0, days_late) * rate
            """,
        "members.py": """
            def member_code(name, n):
                return f"{name[:3].upper()}-{n}"
            """},
    tests={
        "test_catalog.py": """
            from catalog import search

            def test_case():
                assert search(['Dune', 'Emma'], 'dune') == ['Dune']
            """,
        "test_loans.py": """
            import datetime
            from loans import due_date

            def test_due():
                assert due_date(datetime.date(2026, 1, 1)) == datetime.date(2026, 1, 15)
            """,
        "test_fines.py": """
            from fines import fine

            def test_fine():
                assert fine(4) == 1.0 and fine(-2) == 0
            """,
        "test_members.py": """
            from members import member_code

            def test_code():
                assert member_code('alice', 7) == 'ALI-7'
            """},
    gold={
        "catalog.py": """
            def search(titles, query):
                q = query.lower()
                return [t for t in titles if q in t.lower()]
            """,
        "loans.py": """
            import datetime

            def due_date(start):
                return start + datetime.timedelta(days=14)
            """},
    hidden={
        "test_hidden_library.py": """
            import datetime
            from catalog import search
            from loans import due_date

            def test_partial():
                assert search(['The Hobbit', 'Hamlet'], 'HOB') == ['The Hobbit']
                assert search(['a'], 'b') == []

            def test_month_end():
                assert due_date(datetime.date(2026, 2, 20)) == datetime.date(2026, 3, 6)
            """})

task("matrix", "heldout", """
    transpose() is wrong for non-square matrices. matmul() produces wrong entries: entry
    (i, j) is the sum over k of a[i][k] * b[k][j].""",
    modules={
        "mat.py": """
            def transpose(m):
                return [[m[j][i] for j in range(len(m))] for i in range(len(m))]
            """,
        "mul.py": """
            def matmul(a, b):
                n, k, p = len(a), len(b), len(b[0])
                return [[sum(a[i][t] * b[j][t] for t in range(k)) for j in range(p)] for i in range(n)]
            """,
        "ident.py": """
            def identity(n):
                return [[1 if i == j else 0 for j in range(n)] for i in range(n)]
            """,
        "shape.py": """
            def shape(m):
                return (len(m), len(m[0]) if m else 0)
            """},
    tests={
        "test_mat.py": """
            from mat import transpose

            def test_rect():
                assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
            """,
        "test_mul.py": """
            from mul import matmul

            def test_mul():
                assert matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
            """,
        "test_ident.py": """
            from ident import identity

            def test_id():
                assert identity(2) == [[1, 0], [0, 1]]
            """,
        "test_shape.py": """
            from shape import shape

            def test_shape():
                assert shape([[1, 2, 3]]) == (1, 3)
            """},
    gold={
        "mat.py": """
            def transpose(m):
                if not m:
                    return []
                return [[m[j][i] for j in range(len(m))] for i in range(len(m[0]))]
            """,
        "mul.py": """
            def matmul(a, b):
                n, k, p = len(a), len(b), len(b[0])
                return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(p)] for i in range(n)]
            """},
    hidden={
        "test_hidden_matrix.py": """
            from mat import transpose
            from mul import matmul

            def test_column():
                assert transpose([[1], [2]]) == [[1, 2]]

            def test_rect_mul():
                assert matmul([[1, 2, 3]], [[1], [2], [3]]) == [[14]]
                assert matmul([[2]], [[3, 4]]) == [[6, 8]]
            """})

task("router", "heldout", """
    normalize() must collapse repeated slashes ("/a//b" -> "/a/b"). match_route() must
    ignore a single trailing slash, so "/users/" matches the route "/users".""",
    modules={
        "paths.py": """
            def normalize(path):
                return path if path.startswith('/') else '/' + path
            """,
        "match.py": """
            from paths import normalize

            def match_route(routes, path):
                p = normalize(path)
                return p if p in routes else None
            """,
        "params.py": """
            def query_params(qs):
                return dict(kv.split('=', 1) for kv in qs.split('&') if '=' in kv)
            """,
        "table.py": """
            def route_table(pairs):
                return {path: handler for path, handler in pairs}
            """},
    tests={
        "test_paths.py": """
            from paths import normalize

            def test_slashes():
                assert normalize('/a//b') == '/a/b' and normalize('x') == '/x'
            """,
        "test_match.py": """
            from match import match_route

            def test_trailing():
                assert match_route({'/users'}, '/users/') == '/users'
            """,
        "test_params.py": """
            from params import query_params

            def test_qs():
                assert query_params('a=1&b=2') == {'a': '1', 'b': '2'}
            """,
        "test_table.py": """
            from table import route_table

            def test_table():
                assert route_table([('/a', 1)]) == {'/a': 1}
            """},
    gold={
        "paths.py": """
            import re

            def normalize(path):
                p = path if path.startswith('/') else '/' + path
                return re.sub('/+', '/', p)
            """,
        "match.py": """
            from paths import normalize

            def match_route(routes, path):
                p = normalize(path)
                if len(p) > 1 and p.endswith('/'):
                    p = p[:-1]
                return p if p in routes else None
            """},
    hidden={
        "test_hidden_router.py": """
            from paths import normalize
            from match import match_route

            def test_more_slashes():
                assert normalize('///x///y') == '/x/y'

            def test_root_and_missing():
                assert match_route({'/'}, '/') == '/'
                assert match_route({'/a'}, '/b/') is None
                assert match_route({'/a/b'}, 'a//b/') == '/a/b'
            """})

task("jobs", "heldout", """
    The job queue runs the largest priority number first; pop() must return the job with
    the smallest priority number. backoff(n) must double each time: 1, 2, 4, 8 seconds
    for attempts 0, 1, 2, 3.""",
    modules={
        "pq.py": """
            class Queue:
                def __init__(self):
                    self.items = []

                def push(self, prio, job):
                    self.items.append((prio, job))

                def pop(self):
                    best = max(self.items)
                    self.items.remove(best)
                    return best[1]
            """,
        "retry.py": """
            def backoff(attempt):
                return attempt + 1
            """,
        "worker.py": """
            def run_all(queue, n):
                return [queue.pop() for _ in range(n)]
            """,
        "clock.py": """
            def seconds(ms):
                return ms / 1000
            """},
    tests={
        "test_pq.py": """
            from pq import Queue

            def test_min_first():
                q = Queue(); q.push(5, 'late'); q.push(1, 'soon')
                assert q.pop() == 'soon'
            """,
        "test_retry.py": """
            from retry import backoff

            def test_backoff():
                assert [backoff(i) for i in range(3)] == [1, 2, 4]
            """,
        "test_worker.py": """
            from pq import Queue
            from worker import run_all

            def test_order():
                q = Queue(); q.push(2, 'b'); q.push(1, 'a')
                assert run_all(q, 2) == ['a', 'b']
            """,
        "test_clock.py": """
            from clock import seconds

            def test_s():
                assert seconds(1500) == 1.5
            """},
    gold={
        "pq.py": """
            class Queue:
                def __init__(self):
                    self.items = []

                def push(self, prio, job):
                    self.items.append((prio, job))

                def pop(self):
                    best = min(self.items, key=lambda it: it[0])
                    self.items.remove(best)
                    return best[1]
            """,
        "retry.py": """
            def backoff(attempt):
                return 2 ** attempt
            """},
    hidden={
        "test_hidden_jobs.py": """
            from pq import Queue
            from retry import backoff

            def test_three():
                q = Queue()
                for p, j in ((3, 'c'), (0, 'a'), (2, 'b')):
                    q.push(p, j)
                assert [q.pop(), q.pop(), q.pop()] == ['a', 'b', 'c']

            def test_backoff_more():
                assert backoff(3) == 8 and backoff(5) == 32
            """})

task("passwords", "heldout", """
    meets_policy() rejects passwords of exactly the minimum length (8 characters is
    allowed). strength() must count one point each for a lowercase letter, an uppercase
    letter, a digit and a symbol; it currently treats digits as uppercase letters.""",
    modules={
        "policy.py": """
            def meets_policy(pw, min_len=8):
                return len(pw) > min_len
            """,
        "strength.py": """
            def strength(pw):
                score = 0
                if any(c.islower() for c in pw):
                    score += 1
                if any(c.isupper() or c.isdigit() for c in pw):
                    score += 1
                if any(not c.isalnum() for c in pw):
                    score += 1
                return score
            """,
        "hashing.py": """
            import hashlib

            def digest(pw):
                return hashlib.sha256(pw.encode()).hexdigest()
            """,
        "common.py": """
            COMMON = {'password', '123456', 'qwerty'}

            def is_common(pw):
                return pw.lower() in COMMON
            """},
    tests={
        "test_policy.py": """
            from policy import meets_policy

            def test_min():
                assert meets_policy('abcdefgh') and not meets_policy('abcdefg')
            """,
        "test_strength.py": """
            from strength import strength

            def test_points():
                assert strength('aA1!') == 4 and strength('a1') == 2
            """,
        "test_hashing.py": """
            from hashing import digest

            def test_len():
                assert len(digest('x')) == 64
            """,
        "test_common.py": """
            from common import is_common

            def test_common():
                assert is_common('Password') and not is_common('xk9!q')
            """},
    gold={
        "policy.py": """
            def meets_policy(pw, min_len=8):
                return len(pw) >= min_len
            """,
        "strength.py": """
            def strength(pw):
                checks = (str.islower, str.isupper, str.isdigit, lambda c: not c.isalnum())
                return sum(1 for check in checks if any(check(c) for c in pw))
            """},
    hidden={
        "test_hidden_passwords.py": """
            from policy import meets_policy
            from strength import strength

            def test_custom_min():
                assert meets_policy('abc', min_len=3) and not meets_policy('', min_len=1)

            def test_more_points():
                assert strength('ABC') == 1 and strength('123') == 1 and strength('') == 0
                assert strength('Ab3') == 3
            """})

task("survey", "heldout", """
    tally() counts "Yes", "yes " and "YES" as different answers; answers must be compared
    after stripping whitespace and lowercasing. percentages() must round to one decimal
    place instead of truncating to whole numbers.""",
    modules={
        "tally.py": """
            def tally(answers):
                out = {}
                for a in answers:
                    out[a] = out.get(a, 0) + 1
                return out
            """,
        "percent.py": """
            def percentages(counts):
                total = sum(counts.values())
                return {k: int(100 * v / total) for k, v in counts.items()}
            """,
        "chart.py": """
            def bar(n):
                return '#' * n
            """,
        "load.py": """
            def load_answers(text):
                return [l for l in text.splitlines() if l.strip()]
            """},
    tests={
        "test_tally.py": """
            from tally import tally

            def test_case():
                assert tally(['Yes', 'yes ', 'no']) == {'yes': 2, 'no': 1}
            """,
        "test_percent.py": """
            from percent import percentages

            def test_round():
                assert percentages({'a': 1, 'b': 2}) == {'a': 33.3, 'b': 66.7}
            """,
        "test_chart.py": """
            from chart import bar

            def test_bar():
                assert bar(3) == '###'
            """,
        "test_load.py": """
            from load import load_answers

            def test_load():
                assert load_answers('a\\n\\nb\\n') == ['a', 'b']
            """},
    gold={
        "tally.py": """
            def tally(answers):
                out = {}
                for a in answers:
                    k = a.strip().lower()
                    out[k] = out.get(k, 0) + 1
                return out
            """,
        "percent.py": """
            def percentages(counts):
                total = sum(counts.values())
                return {k: round(100 * v / total, 1) for k, v in counts.items()}
            """},
    hidden={
        "test_hidden_survey.py": """
            from tally import tally
            from percent import percentages

            def test_tally_more():
                assert tally(['  MAYBE', 'maybe']) == {'maybe': 2}
                assert tally([]) == {}

            def test_percent_more():
                assert percentages({'x': 1, 'y': 1, 'z': 1}) == {'x': 33.3, 'y': 33.3, 'z': 33.3}
                assert percentages({'only': 4}) == {'only': 100.0}
            """})

task("shipping", "heldout", """
    lb_to_kg() uses the conversion factor upside down (1 lb is 0.45359237 kg), so
    shipping costs are wrong. zone() must put a distance exactly on a boundary into the
    lower zone: up to 100 km is zone 1, up to 500 km zone 2, beyond that zone 3.""",
    modules={
        "weight.py": """
            def lb_to_kg(lb):
                return lb / 0.45359237
            """,
        "zones.py": """
            def zone(km):
                if km < 100:
                    return 1
                if km < 500:
                    return 2
                return 3
            """,
        "rates.py": """
            from weight import lb_to_kg

            def cost(lb, zone_no, per_kg=(0, 2.0, 3.0, 5.0)):
                return round(lb_to_kg(lb) * per_kg[zone_no], 2)
            """,
        "label.py": """
            def label(name, zone_no):
                return f"{name.upper()} / Z{zone_no}"
            """},
    tests={
        "test_weight.py": """
            from weight import lb_to_kg

            def test_lb():
                assert abs(lb_to_kg(1) - 0.45359237) < 1e-9
            """,
        "test_zones.py": """
            from zones import zone

            def test_bounds():
                assert zone(100) == 1 and zone(101) == 2 and zone(500) == 2 and zone(501) == 3
            """,
        "test_rates.py": """
            from rates import cost

            def test_cost():
                assert cost(10, 1) == 9.07
            """,
        "test_label.py": """
            from label import label

            def test_label():
                assert label('acme', 2) == 'ACME / Z2'
            """},
    gold={
        "weight.py": """
            def lb_to_kg(lb):
                return lb * 0.45359237
            """,
        "zones.py": """
            def zone(km):
                if km <= 100:
                    return 1
                if km <= 500:
                    return 2
                return 3
            """},
    hidden={
        "test_hidden_shipping.py": """
            from weight import lb_to_kg
            from zones import zone
            from rates import cost

            def test_more():
                assert lb_to_kg(0) == 0 and abs(lb_to_kg(2.2) - 0.997903214) < 1e-6
                assert zone(0) == 1 and zone(499.5) == 2 and zone(10_000) == 3

            def test_cost_zone3():
                assert cost(5, 3) == 11.34
            """})

GOLD = {t["id"]: t["gold"] for t in TASKS}
