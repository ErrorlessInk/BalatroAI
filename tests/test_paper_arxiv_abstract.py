"""The arXiv form takes the abstract as plain ASCII text of at most 1,920 characters."""
import importlib.util
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / 'paper'


def load():
    spec = importlib.util.spec_from_file_location('arxiv_abstract', PAPER / 'scripts/arxiv_abstract.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_latex_is_turned_into_plain_ascii():
    tex = ('\\begin{abstract}\n% a note\nWins rose 22.59\\% to 24.46\\% on 9{,}000~games\n'
           '($-4.86 \\pm 0.61$ points, $+0.14$ to $+2.11$); antes 1--4 and \\emph{Gold}.\n\\end{abstract}')
    assert load().plain(tex) == ('Wins rose 22.59% to 24.46% on 9,000 games (-4.86 +/- 0.61 points, '
                                 '+0.14 to +2.11); antes 1-4 and Gold.')


def test_unknown_commands_and_non_ascii_are_refused():
    import pytest
    with pytest.raises(ValueError):
        load().plain('\\begin{abstract}A \\cite{x} here.\\end{abstract}')
    with pytest.raises(ValueError):
        load().plain('\\begin{abstract}A − sign.\\end{abstract}')


def test_the_paper_abstract_fits_the_form():
    text = load().plain((PAPER / 'main.tex').read_text(encoding='utf-8'))
    assert text.isascii() and '\\' not in text and '$' not in text
    assert len(text) <= 1920, len(text)
