"""paper/scripts/lineage_check.py: sources must exist and cited record lines must carry their heading."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('lineage_check', Path(__file__).resolve().parents[1] / 'paper/scripts/lineage_check.py')
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)


def test_check_source():
    assert lc.check_source('paper/data/lineage.json') is None
    assert lc.check_source('no/such/file.json').startswith('missing')
    assert lc.check_source('docs/TAKEOVER-2026-11-25.zh-CN.md:6968 ### 12-07 18:09') is None
    assert 'does not contain' in lc.check_source('docs/TAKEOVER-2026-11-25.zh-CN.md:6968 ### 12-01 00:00')
    assert 'has no line' in lc.check_source('paper/data/lineage.json:999999')


def test_the_table_passes():
    assert lc.main() == 0
