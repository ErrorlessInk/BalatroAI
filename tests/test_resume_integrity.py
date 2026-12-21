import torch


def test_checkpoint_resume_reports_and_uses_requested_optimizer(tmp_path):
    from balatro_ai.checkpoint import save_checkpoint, load_checkpoint
    model=torch.nn.Linear(2,1)
    old=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001,eps=1e-5)
    model(torch.ones(1,2)).sum().backward();old.step()
    schema=dict(schema_version=3)
    path=save_checkpoint(tmp_path,model,old,schema,{},dict(update=1))
    resumed=torch.nn.Linear(2,1)
    target=torch.optim.AdamW(resumed.parameters(),lr=.0007,weight_decay=.002,eps=1e-5)
    load_checkpoint(path,resumed,target,schema)
    assert target.param_groups[0]['lr']==.0007
    assert target.param_groups[0]['weight_decay']==.002
    assert len(target.state)==len(old.state)
    for a,b in zip(model.parameters(),resumed.parameters()):
        assert torch.equal(a,b)
    resumed(torch.ones(1,2)).sum().backward();target.step()
    assert all(torch.isfinite(p).all() for p in resumed.parameters())


def test_production_validation_is_bound_to_pending_public_policy_checkpoint():
    from balatro_ai.train import validation_matches_pending
    from balatro_ai.evaluation_utils import SEED_SCHEMA
    progress=dict(pending_eval=50,pending_eval_sha256='abc',pending_eval_stake=1)
    result=dict(checkpoint_update=50,checkpoint_sha256='abc',split='validation',
                seed_schema=SEED_SCHEMA,search_budget=0,search_simulations=0,stake=1,eval_id='fresh')
    assert validation_matches_pending(result,progress)
    for mutation in [dict(checkpoint_sha256='other'),dict(search_budget=256),dict(search_simulations=1),
                     dict(seed_schema='old'),dict(checkpoint_update=49),dict(stake=2),dict(split='test')]:
        assert not validation_matches_pending({**result,**mutation},progress)
    assert not validation_matches_pending(result,dict(pending_eval=50))
