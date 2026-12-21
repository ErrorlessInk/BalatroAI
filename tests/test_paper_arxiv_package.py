"""The arXiv upload package holds the TeX that main.tex reads with every comment removed, the
processed bibliography and the PDF figures, and nothing else (arXiv serves the source publicly)."""
import importlib.util
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'


def load():
    sys.path.insert(0, str(PAPER / 'scripts'))
    spec = importlib.util.spec_from_file_location('make_arxiv', PAPER / 'scripts/make_arxiv.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(tmp_path):
    bbl = tmp_path / 'main.bbl'
    bbl.write_text('\\begin{thebibliography}{1}\n\\bibitem{x} X. 50\\% of it.\n\\end{thebibliography}\n',
                   encoding='utf-8')
    tarball = load().build(PAPER, bbl, tmp_path / 'arxiv')
    return bbl, tmp_path / 'arxiv' / 'src', tarball


def comment_tails(line):
    """Text after each unescaped % of a line (a % behind an even number of backslashes)."""
    tails = []
    for match in re.finditer('%', line):
        slashes = len(line[:match.start()]) - len(line[:match.start()].rstrip('\\'))
        if slashes % 2 == 0:
            tails.append(line[match.end():])
            break
    return tails


def test_strip_comments_drops_comment_lines_and_comment_tails():
    source = ('First line % a note\n'
              '% a whole line of notes\n'
              '   % an indented note\n'
              '\\end{figure}%\n'
              'Last line\n')
    assert load().strip_comments(source) == 'First line %\n\\end{figure}%\nLast line\n'


def test_strip_comments_keeps_escaped_percent_signs():
    source = ('A rise of 5\\% and 7\\%. % note\n'
              'Two backslashes end a row\\\\% note\n')
    assert load().strip_comments(source) == 'A rise of 5\\% and 7\\%. %\nTwo backslashes end a row\\\\%\n'


def test_package_holds_exactly_the_files_main_tex_reads(tmp_path):
    _, src, _ = build(tmp_path)
    shipped = {p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file()}
    expected = ({'main.tex', 'main.bbl'}
                | {f'sections/{p.name}' for p in (PAPER / 'sections').glob('*.tex')}
                | {f'data/{n}.tex' for n in ('deck_results', 'fork_longtable', 'hyperparameters', 'lineage_table', 'negative_table', 'surgery')}
                | {f'figures/{n}.pdf' for n in ('calibration', 'control_curve', 'general_curve',
                                                 'yellow_curves')})
    assert shipped == expected


def test_no_tex_comment_is_left_in_the_package(tmp_path):
    _, src, _ = build(tmp_path)
    for tex in src.rglob('*.tex'):
        for number, line in enumerate(tex.read_text(encoding='utf-8').splitlines(), 1):
            assert all(not tail.strip() for tail in comment_tails(line)), f'{tex.name}:{number}: {line}'
            assert line.strip() != '%', f'{tex.name}:{number} is an emptied comment line'


def test_the_bibliography_is_copied_unchanged(tmp_path):
    bbl, src, _ = build(tmp_path)
    assert (src / 'main.bbl').read_bytes() == bbl.read_bytes()


def test_the_tarball_holds_the_same_files_as_the_folder(tmp_path):
    _, src, tarball = build(tmp_path)
    with tarfile.open(tarball) as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    assert members == {p.relative_to(src).as_posix(): p.read_bytes() for p in src.rglob('*') if p.is_file()}
