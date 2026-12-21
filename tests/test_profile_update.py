"""The one-update profiler (train.profiled, config profile_update) only times: same result."""
import torch


def test_profiled_returns_the_result_and_a_summary():
    from balatro_ai.train import profiled
    a = torch.randn(64, 64, generator=torch.Generator().manual_seed(1))
    plain = a @ a
    result, summary = profiled(lambda: a @ a)
    assert torch.equal(result, plain)
    assert summary['wall_seconds'] > 0 and summary['cpu_ms'] >= 0
    assert any('mm' in name for name, _, _ in summary['top_cpu'])
    assert all(len(row) == 3 for row in summary['top_device'])
