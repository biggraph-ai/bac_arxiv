"""python -m bac.compiler check FILE.bac [FILE.bac ...]"""
import sys

from .compile import BacCompileError, compile_source


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "check":
        print(__doc__.strip(), file=sys.stderr)
        return 2
    status = 0
    for path in argv[1:]:
        try:
            flows = compile_source(open(path, encoding="utf-8").read())
        except BacCompileError as e:
            for d in e.diagnostics:
                print(f"{path}:{d}", file=sys.stderr)
            status = 1
            continue
        for name, cw in flows.items():
            kinds = {}
            for d in cw.decls.values():
                kinds[d.kind] = kinds.get(d.kind, 0) + 1
            summary = ", ".join(f"{v} {k}" for k, v in sorted(kinds.items()))
            print(f"{path}: workflow {name}: ok ({summary}; order {' '.join(cw.order)})")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
