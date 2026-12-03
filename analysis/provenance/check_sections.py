"""Check every number of a thesis section against the logs of the scripts assigned to that section.
Numbers: decimals (sign ignored) and percentages written as N\\,\\%. Integers without % are not checked.
A number matches if some number in an assigned log rounds to it at the thesis precision (fractions also as %)."""
import re, glob, os, collections, sys
T = os.environ.get('THESIS_DIR', '../../Master-Thesis/thesis').rstrip('/') + '/'; A = '../analysis/'  # THESIS_DIR: LaTeX sources of the thesis
def lognums(log):
    s = set()
    for line in open(A + log, errors='ignore'):
        if 'INFO' in line or 'config_path' in line: continue
        for m in re.findall(r'\d*\.\d+(?:e[-+]\d+)?|\d+', line):
            x = float(m)
            for d in range(4):
                s.add(f'{round(x, d):.{d}f}')
                if x <= 1.5: s.add(f'{round(100 * x, d):.{d}f}%')
                s.add(f'{round(x, d):.{d}f}%') if '%' in line else None
    return s
NUM = re.compile(r'(?<![\w.{])(\d+\.\d+|\d+)(\\,\\%)?')
def nums(text):
    text = re.sub(r'\\(ref|label|cite[pt]?|citep|citet|input|includegraphics|begin|end|setlength|cmidrule|resizebox|multicolumn)\*?(\[[^]]*\])?\{[^}]*\}', ' ', text)
    text = re.sub(r'p\{0\.\d+\\textwidth\}|\{\d+(\.\d+)?pt\}|width=[\d.]+\\textwidth|\[\d+pt\]', ' ', text)
    out = []
    for m in NUM.finditer(text):
        v, pct = m.group(1), m.group(2)
        if pct: out.append(f'{v}%' if '.' in v else f'{int(v)}%')
        elif '.' in v: out.append(v)
    return out
def section_text(f, start, end):
    s = open(T + f).read(); i = s.index(start) if start else 0; j = s.index(end, i + 1) if end else len(s)
    return s[i:j]
PLAN = [l.split('|') for l in open(sys.argv[1]).read().strip().split('\n') if l and not l.startswith('#')]
total = bad = 0
for f, start, end, logs in PLAN:
    f, start, end = f.strip(), start.strip(), end.strip(); logs = [x.strip() for x in logs.split(',')]
    have = set().union(*[lognums(l) for l in logs])
    text = section_text(f, start, end); ns = nums(text); miss = [n for n in ns if n not in have]
    total += len(ns); bad += len(miss)
    print(f'{f.split("/")[-1]:<24} {start[:38]:<38} {len(ns)-len(miss):>3}/{len(ns):<3} [{",".join(logs)}]' + (f'\n      missing: {" ".join(miss)}' if miss else ''))
print(f'\nmatched {total-bad} of {total}')
