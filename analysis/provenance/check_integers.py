"""Companion to check_sections.py: checks the integers of each section (counts such as "44 of 67", sizes, times) and the
German abstract (decimal commas, 0{,}423), which check_sections.py skips. Same plan file and same matching rule: an
integer matches if it occurs as a number in one of the logs assigned to the section. Integers that are structural
(years, citation-free constants such as 95 % CI labels, list counts written as words) are reported, not hidden, so the
missing list must be triaged by hand.
Usage: python provenance/check_integers.py provenance/plan.txt"""
import re, sys
sys.path.insert(0, '../analysis/provenance')
from check_sections import lognums, section_text, PLAN   # noqa: E402  (PLAN parsed from sys.argv[1])

STRIP = re.compile(r'\\(ref|eqref|label|cite[pt]?|input|include|includegraphics|begin|end|setlength|cmidrule|resizebox|multicolumn|'
                   r'section|subsection|chapter|caption\*?|hspace|vspace)\*?(\[[^]]*\])?\{[^}]*\}')
def integers(text, german=False):
    text = STRIP.sub(' ', text)
    text = re.sub(r'p\{0\.\d+\\textwidth\}|\{\d+(\.\d+)?pt\}|width=[\d.]+\\textwidth|\[\d+pt\]|\\tabcolsep\}\{\d+pt\}', ' ', text)
    if not german: text = re.sub(r'(\d)\{,\}(\d{3})', r'\1\2', text)   # 1{,}070 -> 1070 (in German {,} is the decimal comma)
    text = re.sub(r'\d+\{,\}\d+', ' ', text)                      # German decimals handled separately
    text = re.sub(r'\d*\.\d+', ' ', text)                          # decimals are checked by check_sections.py
    out = []
    for m in re.finditer(r'(?<![\w.{\\-])(\d+)(?![\w.]|\\,\\%)', text):
        v = int(m.group(1))
        if 1900 <= v <= 2100: continue                              # years
        out.append(str(v))
    return out
def german_decimals(text):
    return [m.replace('{,}', '.') for m in re.findall(r'\d+\{,\}\d+', text)]

total = bad = 0
for f, start, end, logs in PLAN:
    f, start, end = f.strip(), start.strip(), end.strip(); logs = [x.strip() for x in logs.split(',')]
    have = set().union(*[lognums(l) for l in logs])
    text = section_text(f, start, end)
    ns = integers(text, f.endswith('_de.tex')) + (german_decimals(text) if f.endswith('_de.tex') else [])
    miss = [n for n in ns if n not in have]
    total += len(ns); bad += len(miss)
    print(f'{f.split("/")[-1]:<24} {start[:38]:<38} {len(ns)-len(miss):>3}/{len(ns):<3}' + (f'\n      missing: {" ".join(miss)}' if miss else ''))
print(f'\nintegers (and German decimals) matched {total-bad} of {total}')
