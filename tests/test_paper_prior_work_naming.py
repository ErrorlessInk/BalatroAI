"""The paper names AlphaDefect only where it credits the system design (author, 2026-12-14).

The generated tables and their data describe our own changes in neutral terms, so a regenerated
table cannot bring the name back into the appendix.
"""
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'paper/data'


def test_tables_and_their_data_do_not_name_alphadefect():
    named = [p.name for p in sorted(DATA.iterdir())
             if p.suffix in {'.json', '.tex'} and 'alphadefect' in p.read_text(encoding='utf-8').lower()]
    assert named == []
