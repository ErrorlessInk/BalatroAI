"""Build the arXiv upload package of the paper.

arXiv serves the LaTeX source of a paper to anyone, comments included. The package therefore holds
the TeX that main.tex reads with every comment removed, the processed bibliography (main.bbl) and the
PDF figures, and nothing else: no data files, notes, scripts or bibliography database.

    python paper/scripts/make_arxiv.py --bbl BUILD/main.bbl [--out tmp/arxiv]

writes OUT/src/ and OUT/arxiv-source.tar.gz. The .bbl comes from a full build of the paper.
"""
import argparse
import re
import shutil
import tarfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
INPUT = re.compile(r'\\input\{([^}]+)\}')
GRAPHICS = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}')


def comment_start(line):
    """Index of the % that starts a comment (one behind an even number of backslashes), or None."""
    for i, char in enumerate(line):
        if char == '%':
            slashes = i - len(line[:i].rstrip('\\'))
            if slashes % 2 == 0:
                return i
    return None


def strip_comments(text):
    """Remove every comment. A line that holds only a comment goes; a comment after text keeps its %,
    so that TeX still does not read the end of that line as a space."""
    lines = []
    for line in text.splitlines():
        start = comment_start(line)
        if start is None:
            lines.append(line)
        elif line[:start].strip():
            lines.append(line[:start + 1])
    return '\n'.join(lines) + '\n'


def files_read_by(paper):
    """The TeX files that main.tex reads through \\input (those that exist) and the PDF figures."""
    tex, figures, queue = [], [], ['main.tex']
    while queue:
        name = queue.pop(0)
        if name in tex:
            continue
        tex.append(name)
        text = strip_comments((paper / name).read_text(encoding='utf-8'))
        for target in INPUT.findall(text):
            target = target if target.endswith('.tex') else target + '.tex'
            if (paper / target).exists():  # data/lineage_table is read only if it exists
                queue.append(target)
        for target in GRAPHICS.findall(text):
            figure = target if target.endswith('.pdf') else target + '.pdf'
            if not (paper / figure).exists():
                raise FileNotFoundError(paper / figure)
            figures.append(figure)
    return tex, figures


def build(paper, bbl, out):
    """Write OUT/src and OUT/arxiv-source.tar.gz; return the path of the tarball."""
    src = Path(out) / 'src'
    if src.exists():
        shutil.rmtree(src)
    tex, figures = files_read_by(Path(paper))
    for name in tex:
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(strip_comments((Path(paper) / name).read_text(encoding='utf-8')),
                          encoding='utf-8', newline='\n')
    for name in figures:
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(paper) / name, target)
    shutil.copyfile(bbl, src / 'main.bbl')
    tarball = Path(out) / 'arxiv-source.tar.gz'
    with tarfile.open(tarball, 'w:gz') as tar:
        for path in sorted(p for p in src.rglob('*') if p.is_file()):
            tar.add(path, arcname=path.relative_to(src).as_posix())
    return tarball


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--bbl', required=True, type=Path, help='main.bbl of a full build of the paper')
    parser.add_argument('--out', type=Path, default=PAPER.parent / 'tmp' / 'arxiv')
    args = parser.parse_args()
    print(build(PAPER, args.bbl, args.out))


if __name__ == '__main__':
    main()
