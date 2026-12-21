"""The paper's figures embed outline fonts, not Type 3 bitmap fonts (venue instructions ask to avoid Type 3)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIGURES = {  # script -> (data it draws, figure it writes)
    'calibration_figure': ('calibration', 'calibration'),
    'control_curve': ('control_curve', 'control_curve'),
    'general_curve': ('general_curve', 'general_curve'),
    'yellow_curves': ('yellow_curves', 'yellow_curves'),
}


def load(name):
    sys.path.insert(0, str(ROOT / 'paper/scripts'))
    spec = importlib.util.spec_from_file_location(name, ROOT / f'paper/scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('script', sorted(FIGURES))
def test_each_figure_script_writes_a_pdf_without_type3_fonts(script, tmp_path):
    data, _ = FIGURES[script]
    table = json.loads((ROOT / f'paper/data/{data}.json').read_text(encoding='utf-8'))
    load(script).figure(table, tmp_path / 'figure')
    assert b'/Type3' not in (tmp_path / 'figure.pdf').read_bytes()


@pytest.mark.parametrize('script', sorted(FIGURES))
def test_the_committed_figure_has_no_type3_fonts(script):
    _, figure = FIGURES[script]
    assert b'/Type3' not in (ROOT / f'paper/figures/{figure}.pdf').read_bytes()
