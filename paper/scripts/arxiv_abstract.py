"""The abstract of main.tex as the plain ASCII text the arXiv form takes (at most 1,920 characters).

    python paper/scripts/arxiv_abstract.py [--out tmp/arxiv/arxiv-abstract.txt]

Comments are dropped, the few LaTeX forms the abstract uses are written out (\\% -> %, 9{,}000 ->
9,000, ~ -> space, -- -> -, $\\pm$ -> +/-, math signs and \\emph dropped), and anything else that is
LaTeX or not ASCII stops the script, so nothing reaches the form unconverted.
"""
import argparse
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
LIMIT = 1920


def plain(tex):
    body = tex.split('\\begin{abstract}', 1)[1].split('\\end{abstract}', 1)[0]
    body = '\n'.join(line for line in body.splitlines() if not line.lstrip().startswith('%'))
    body = re.sub(r'(?<!\\)%.*', '', body)
    for old, new in (('\\%', '%'), ('{,}', ','), ('~', ' '), ('---', '-'), ('--', '-'), ('\\pm', '+/-'),
                     ('\\times', 'x'), ('\\,', ' ')):
        body = body.replace(old, new)
    body = re.sub(r'\\(?:emph|textit|textbf)\{([^{}]*)\}', r'\1', body)
    body = body.replace('$', '')
    body = re.sub(r'\s+', ' ', body).strip()
    body = re.sub(r'\s+([,.;)])', r'\1', body)
    if '\\' in body or '{' in body or '}' in body:
        raise ValueError(f'LaTeX left in the abstract: {body[max(0, body.find(chr(92)) - 30):][:80]}')
    if not body.isascii():
        bad = sorted({c for c in body if not c.isascii()})
        raise ValueError(f'non-ASCII characters in the abstract: {bad}')
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=PAPER.parent / 'tmp' / 'arxiv' / 'arxiv-abstract.txt')
    args = parser.parse_args()
    text = plain((PAPER / 'main.tex').read_text(encoding='utf-8'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + '\n', encoding='ascii')
    print(f'{len(text)} characters (limit {LIMIT}) -> {args.out}')
    if len(text) > LIMIT:
        raise SystemExit('too long for the arXiv form')


if __name__ == '__main__':
    main()
