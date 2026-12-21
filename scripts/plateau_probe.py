"""What one PPO update of the main line is made of (12-05, the author on the 20% plateau: "我们哪里走歪了").

    PYTHONPATH=runtime/native-v8p6:. .venv/bin/python scripts/plateau_probe.py terms <start.pt> <run dir> [envs] [minibatches] [lr]
    PYTHONPATH=runtime/native-v8p6:. .venv/bin/python scripts/plateau_probe.py heldout <start.pt> <run dir> [envs] [arms]

One rollout from the save in a throwaway run folder (its own config, ``envs`` games, 8 threads, no teacher, plain
learner); nothing is learned from it by the trainer. Instead, from the save's own weights and optimizer state:

A. the gradient of each term of the loss on ``minibatches`` minibatches (policy on hand decisions, policy on shop
   decisions, entropy bonus, value, outcome), each as it is weighted in the loss: its size, how much of it is the
   same from one half of the minibatches to the other (signal) and how much changes (noise), by part of the network;
   how the terms' shares look after AdamW's own scaling; and how many weights AdamW's eps holds back.
B. the same PPO update four times from the same start (all terms; value and outcome only; policy and entropy only;
   entropy only): the KL the trainer reads, and how far the policy really moved on a fixed set of decisions.

``lr``: the learning rate of part B (the main line's own is set by the weaning controller, which is off here, so
without it part B runs at the config's lr).

heldout: does an update make the policy better on games it did not learn from? The rollout's games are split in
two halves by lane. Each arm (``name:key=value,key=value`` separated by ``;``; ``lr`` sets the learning rate, other
keys change the config, e.g. ``c16:lr=1.1e-5;c2:lr=1.1e-5,value_coef=2``) runs the PPO update on the first half from
the same start, then on the second half is measured: the gain of the PPO objective (the mean of (new probability /
old probability - 1) x advantage over the decisions, plain and clipped, with a standard error over lanes), how far
the policy moved (KL), and the value error before and after. Noise the update fitted does not carry over to the
other half, so the gain there is the part of the update that is real improvement.

decks (record 12-05 14:35 and 14:50, the author's two conditions for going on with the fifteen-deck model):

    PYTHONPATH=runtime/native-v8p4;. .venv/Scripts/python.exe scripts/plateau_probe.py decks <start.pt> <run dir> [envs] [rounds]

``rounds`` rollouts of ``envs`` games (default 2,048 x 128 steps x 32, about 8.4M decisions) from the save, with no
update. Every eighth lane makes one of 8 independent folds (about one real update each). For each fold and deck: the
policy gradient (normalized advantage x grad log-probability, the advantages normalized over each whole rollout as in
training, summed and divided by the fold's decisions, so the decks add up to the fold's gradient) and, reported but
not judged, the value term's. From the products of these 120 gradients, plain and with AdamW's scaling (the save's
second moments): each deck's signal (products across folds only), volume (its share of the squared norms in a fold),
clarity (signal / same-fold square), signal per decision, signal share, cosine with the other fourteen decks,
cooperation |sum|^2 / sum |g_d|^2, the pairwise cosines; leave-one-fold-out errors; and the verdicts of the record's
tables (`judge`). The save must carry its optimizer state (the run's checkpoints/latest.pt, not a scoring point).

DECKS=b_yellow (environment, every mode): the rollout is played on those decks only, whatever the save trained on
(12-05, the author: "只练习黄牌"; is there more to learn from one deck's games than from fifteen decks'?).

Prints lines starting with PROBE and writes <run dir>/probe.json. Run it beside the trainer only for a few minutes:
it shares the GPU.
"""
import copy
import json
import os
import sys
import time

import torch
import torch.nn.functional as F


def only_decks():
    """The config keys that put the rollout on the decks named in DECKS, or nothing."""
    decks = [d for d in os.environ.get('DECKS', '').split(',') if d]
    return dict(universal_decks=False, decks=decks) if decks else {}


# ---- decks mode: the maths (12-05, Fable's record sections 14:35 and 14:50) -----------------------------------------
# g[f, d]: deck d's policy gradient in fold f (a fold is the games of every eighth lane, independent of the others).
# Two gradients' product from different folds has no shared noise, so its mean over fold pairs estimates the product
# of the true (expected) gradients; a fold's gradient with itself carries its noise as well.

def fold_of(rows, lanes, folds=8):
    """The fold of each decision: the rollout is [step, lane] flattened, so its lane is the flat index modulo the
    lanes, and every ``folds``-th lane goes to the same fold (a game never leaves its lane)."""
    return (rows % lanes) % folds


def gram(vectors, weight=None, block=1 << 19):
    """K[f, d, f', d'] = sum_p weight_p g[f, d, p] g[f', d', p] in float64, for ``vectors`` [folds, decks, P]."""
    folds, decks, width = vectors.shape
    flat = vectors.reshape(folds * decks, width)
    out = torch.zeros(folds * decks, folds * decks, dtype=torch.float64)
    for at in range(0, width, block):
        part = flat[:, at:at + block].double()
        scaled = part if weight is None else part * weight[at:at + block].to(part.device).double()
        out += (scaled @ part.T).cpu()
    return out.reshape(folds, decks, folds, decks).numpy()


def deck_summary(K, decisions):
    """The probe's quantities from the products K [folds, decks, folds, decks] and the decisions [folds, decks]."""
    import numpy as np
    folds = K.shape[0]
    every = K.sum((0, 2))
    same = np.einsum('fdfe->de', K)
    cross = (every - same) / (folds * (folds - 1))               # [deck, deck]: the true gradients' products
    signal = np.diag(cross).copy()
    total = cross.sum()
    with np.errstate(invalid='ignore', divide='ignore'):
        root = np.sqrt(np.where(signal > 0, signal, np.nan))
        with_others = cross.sum(1) - signal
        others_sq = total - 2 * cross.sum(1) + signal
        cosine_others = with_others / (root * np.sqrt(np.where(others_sq > 0, others_sq, np.nan)))
        square = np.einsum('fdfd->fd', K)                        # [fold, deck]
        whole = np.einsum('fdfe->f', K)                          # each fold's whole gradient, squared
        same_fold = square.mean(0)
        return dict(
            self_signal=signal, same_fold=same_fold, clarity=signal / same_fold,
            snr_per_decision=signal / (same_fold - signal) / decisions.mean(0),
            volume=(square / square.sum(1, keepdims=True)).mean(0),
            signal_share=cross.sum(1) / total, cosine_others=cosine_others,
            pairwise=cross / np.outer(root, root), cooperation=total / signal.sum(),
            total_signal=total, total_clarity=total / whole.mean())


def jackknife(fn, K, decisions):
    """Each quantity of ``fn`` on all folds, with its leave-one-fold-out standard error."""
    import numpy as np
    folds = K.shape[0]
    full = fn(K, decisions)
    outs = []
    for k in range(folds):
        keep = [f for f in range(folds) if f != k]
        outs.append(fn(K[np.ix_(keep, range(K.shape[1]), keep, range(K.shape[3]))], decisions[keep]))
    result = {}
    for name, value in full.items():
        parts = np.stack([np.asarray(o[name], dtype=float) for o in outs])
        spread = ((parts - parts.mean(0)) ** 2).sum(0) * (folds - 1) / folds
        result[name] = dict(estimate=np.asarray(value, dtype=float), se=np.sqrt(spread))
    return result


def judge(adam, plain, names, z=1.96):
    """The verdicts written before the results (record 12-05 14:35 part 3 and 14:50 part 2), on the Adam-scaled
    quantities; a deck whose cosine with the others has the other sign without the scaling is unclear."""
    import numpy as np
    total, total_se = float(adam['total_signal']['estimate']), float(adam['total_signal']['se'])
    cos, cos_se = adam['cosine_others']['estimate'], adam['cosine_others']['se']
    plain_cos = plain['cosine_others']['estimate']
    unclear = [n for n, a, b in zip(names, cos, plain_cos) if not (np.sign(a) == np.sign(b) and np.isfinite(a))]
    pulled = [n for n, c, s in zip(names, cos, cos_se) if c + z * s < 0 and n not in unclear]
    coop, coop_se = float(adam['cooperation']['estimate']), float(adam['cooperation']['se'])
    below = coop + z * coop_se < 1
    if not total > 3 * total_se:
        verdict = 'unmeasurable'
    elif len(pulled) >= 3 or below:
        verdict = 'general'
    elif pulled:
        verdict = 'some'
    else:
        verdict = 'none'
    finite = [(c, n) for n, c in zip(names, cos) if np.isfinite(c)]
    condition1 = dict(verdict=verdict, pulled_back=pulled, unclear_sign=unclear, cooperation_below_one=bool(below),
                      lowest_cosine=min(finite)[1] if finite else None,
                      total_signal_over_se=total / total_se if total_se > 0 else None)
    volume, clarity = adam['volume']['estimate'], adam['clarity']['estimate']
    signal, signal_se = adam['self_signal']['estimate'], adam['self_signal']['se']
    mv, mc = np.median(volume), np.median(clarity)
    per_deck = {}
    for i, name in enumerate(names):
        loudness = 'loud' if volume[i] > 3 * mv else 'quiet' if volume[i] < mv / 3 else 'normal'
        clear = 'unclear' if (clarity[i] < mc / 3 or not signal[i] > 2 * signal_se[i]) else 'clear'
        fix = ('more_games' if clear == 'unclear' else 'per_deck_advantage_norm' if loudness == 'quiet'
               else 'none' if loudness == 'normal' else 'not_in_table')
        per_deck[name] = dict(volume=loudness, clarity=clear, fix=fix)
    share, share_se = adam['signal_share']['estimate'], adam['signal_share']['se']
    outside = [n for n, s, e in zip(names, share, share_se) if s + z * e < .022 or s - z * e > .20]
    condition2 = dict(per_deck=per_deck, holds_on=[n for n in names if per_deck[n]['fix'] != 'none'],
                      share_outside=outside, median_volume=float(mv), median_clarity=float(mc))
    return dict(condition1=condition1, condition2=condition2)


def main(start, run, envs='512', minibatches='64', lr=''):
    from balatro_ai import ppo, train
    from balatro_ai.performance import execution_settings, forward_by_length, stage_rollout
    real = ppo._optimize
    os.makedirs(run, exist_ok=True)
    state = torch.load(start, map_location='cpu', weights_only=False)
    cfg0 = dict(state['config'])
    del state
    cfg0.update(num_envs=int(envs), num_threads=8, distill_coef=0.0, compile_learner=False)
    cfg0.update(only_decks())
    cfg_file = os.path.join(run, 'probe-config.json')
    with open(cfg_file, 'w', encoding='utf-8') as f:
        json.dump(cfg0, f)
    count_batches = int(minibatches)
    out = {}

    def say(name, value):
        out[name] = value
        print('PROBE', name, json.dumps(value), flush=True)

    def spy(model, optimizer, obs, actions, old_logp, advantages, returns, outcomes, cfg, completed=None, rows=None,
            teacher=None, display=None):
        device = next(model.parameters()).device
        count = actions.numel()
        rows_t = None if rows is None else torch.as_tensor(rows, dtype=torch.long, device='cpu')

        def pick(t):
            return t if rows_t is None else t[rows_t.to(t.device)]
        settings = execution_settings(device, cfg)
        precision = settings['precision']
        actor = pick(obs['mask']).sum(-1) > 1
        hand = pick(obs['meta'])[:, 0] == getattr(model, 'tactical_phase', 1)
        adv = ppo.normalize_actor_advantages(advantages, actor, hand, bool(cfg.get('phase_advantage_norm', False)))
        present = pick((obs['entities'][:, :, 0] != 0).cpu())
        limits = (present * torch.arange(1, present.shape[1] + 1)).amax(1).clamp_min(1)
        stored, targets = stage_rollout(obs, (actions.long(), old_logp.float(), adv.float(), returns.float(),
                                              outcomes.float(), actor, hand), device, settings['rollout_device'],
                                        rows=rows_t)
        size = int(cfg['minibatch'])
        clip = cfg.get('clip_ratio', .2)
        coef = dict(ent=float(cfg.get('entropy_coef', .01)), val=float(cfg.get('value_coef', .5)),
                    out=float(cfg.get('outcome_coef', .1)))
        say('setup', dict(decisions=count, minibatch=size, lr=optimizer.param_groups[0]['lr'],
                          eps=optimizer.param_groups[0]['eps'], betas=list(optimizer.param_groups[0]['betas']),
                          weight_decay=optimizer.param_groups[0]['weight_decay'], coef=coef, clip=clip,
                          max_grad_norm=cfg.get('max_grad_norm', .5), precision=precision,
                          hand_share=float((actor & hand).float().mean()), shop_share=float((actor & ~hand).float().mean()),
                          forced_share=float((~actor).float().mean())))

        def batch_of(idx):
            bound = int(limits[idx].max())
            at = idx if rows_t is None else rows_t[idx]
            batch = {k: (v[at, :bound] if k == 'entities' else v[at]).to(device) for k, v in stored.items()}
            return batch, [x[idx.to(x.device)].to(device) for x in targets]

        named = [(n, p) for n, p in model.named_parameters() if not n.startswith(ppo.DISPLAY_PREFIX)]
        params = [p for _, p in named]
        sizes = [p.numel() for p in params]
        total = sum(sizes)
        group_of = [n.split('.')[0] for n, _ in named]
        groups = sorted(set(group_of))
        spans, at = {g: [] for g in groups}, 0
        for g, n in zip(group_of, sizes):
            spans[g].append((at, at + n))
            at += n

        def by_group(fn):
            return {g: fn(torch.cat([torch.arange(a, b, device=device) for a, b in spans[g]])) for g in groups}
        index = by_group(lambda i: i)
        say('groups', {g: int(len(index[g])) for g in groups})

        def flat(grads):
            return torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten()
                              for g, p in zip(grads, params)])

        # ---- A. the terms' gradients ------------------------------------------------------------------------
        torch.manual_seed(4321)
        order = torch.randperm(count)
        chunks = [c for c in order.split(size) if len(c) == size][:count_batches]
        names = ('pi_hand', 'pi_shop', 'ent', 'val', 'out')
        half = {n: [torch.zeros(total, device=device), torch.zeros(total, device=device)] for n in names + ('all',)}
        square = {n: 0. for n in names + ('all',)}
        square_group = {n: {g: 0. for g in groups} for n in names + ('all',)}
        top1 = dict(hand=[], shop=[])
        entropy_rows = dict(hand=[], shop=[])
        for j, idx in enumerate(chunks):
            batch, (a, old, ad, target, y, active, is_hand) = batch_of(idx)
            logits, value, win_logit = forward_by_length(model, batch, precision, None)[:3]
            logp = logits.log_softmax(-1)
            ratio = (logp.gather(1, a[:, None]).squeeze(1) - old).exp()
            row_pi = -torch.minimum(ratio * ad, ratio.clamp(1. - clip, 1. + clip) * ad)
            n_active = active.sum().clamp_min(1)
            row_entropy = -(logp.exp() * logp.masked_fill(~batch['mask'], 0.)).sum(-1)
            losses = dict(pi_hand=row_pi.masked_fill(~(active & is_hand), 0.).sum() / n_active,
                          pi_shop=row_pi.masked_fill(~(active & ~is_hand), 0.).sum() / n_active,
                          ent=-coef['ent'] * row_entropy.masked_fill(~active, 0.).sum() / n_active,
                          val=coef['val'] * (.5 * (value - target).square()).mean())
            if completed:
                examples = completed[j * len(completed) // len(chunks):(j + 1) * len(completed) // len(chunks)]
                if examples:
                    losses['out'] = coef['out'] * ppo.completed_loss(model, examples, device, precision)
            whole = torch.zeros(total, device=device)
            for k, name in enumerate(losses):
                g = flat(torch.autograd.grad(losses[name], params, retain_graph=k < len(losses) - 1,
                                             allow_unused=True))
                half[name][j % 2] += g
                square[name] += float(g.square().sum())
                for group in groups:
                    square_group[name][group] += float(g[index[group]].square().sum())
                whole += g
            half['all'][j % 2] += whole
            square['all'] += float(whole.square().sum())
            for group in groups:
                square_group['all'][group] += float(whole[index[group]].square().sum())
            with torch.no_grad():
                best = logp.exp().amax(-1)
                for name, rows_ in (('hand', active & is_hand), ('shop', active & ~is_hand)):
                    top1[name].append(best[rows_].float().cpu())
                    entropy_rows[name].append(row_entropy[rows_].float().cpu())
            del logits, value, win_logit, logp, losses, whole, g
        K = len(chunks)
        say('minibatches', K)
        for name in ('hand', 'shop'):
            t, e = torch.cat(top1[name]), torch.cat(entropy_rows[name])
            say(f'choice_{name}', dict(decisions=len(t), top_probability_mean=float(t.mean()),
                                       top_probability_median=float(t.median()),
                                       share_top_under_half=float((t < .5).float().mean()),
                                       share_top_over_09=float((t > .9).float().mean()), entropy=float(e.mean())))

        def stats(name, rows_=None):
            a, b = half[name][0] / (K / 2), half[name][1] / (K / 2)
            sq = square[name] / K
            if rows_ is not None:
                a, b = a[rows_], b[rows_]
            signal = float((a * b).sum())                       # E<a,b> = |signal|^2
            mean = float(((a + b) / 2).norm())
            return dict(per_minibatch=sq ** .5 if rows_ is None else None, mean_of_all=mean,
                        halves_cosine=float(F.cosine_similarity(a, b, dim=0)), signal_sq=signal)
        table = {}
        for name in names + ('all',):
            s = stats(name)
            noise = square[name] / K - max(s['signal_sq'], 0.)
            s['minibatches_for_signal_equal_noise'] = noise / s['signal_sq'] if s['signal_sq'] > 0 else None
            s['by_group'] = {}
            for group in groups:
                gs = stats(name, index[group])
                gs['per_minibatch'] = (square_group[name][group] / K) ** .5
                s['by_group'][group] = gs
            table[name] = s
        say('terms', table)
        mean = {n: (half[n][0] + half[n][1]) / K for n in names + ('all',)}
        policy = mean['pi_hand'] + mean['pi_shop']
        say('cosines_of_means', dict(
            policy_value=float(F.cosine_similarity(policy, mean['val'], dim=0)),
            policy_entropy=float(F.cosine_similarity(policy, mean['ent'], dim=0)),
            hand_shop=float(F.cosine_similarity(mean['pi_hand'], mean['pi_shop'], dim=0)),
            policy_value_by_group={g: float(F.cosine_similarity(policy[index[g]], mean['val'][index[g]], dim=0))
                                   for g in groups}))
        # AdamW's own scaling: the update is lr * m / (sqrt(v) + eps).
        group0 = optimizer.param_groups[0]
        beta1, beta2 = group0['betas']
        eps = group0['eps']
        root, first = torch.zeros(total, device=device), torch.zeros(total, device=device)
        at = 0
        steps = 0
        for p, n in zip(params, sizes):
            st = optimizer.state.get(p, {})
            if 'exp_avg_sq' in st:
                steps = int(st['step']) if not torch.is_tensor(st['step']) else int(st['step'].item())
                root[at:at + n] = (st['exp_avg_sq'].float().flatten() / (1 - beta2 ** steps)).sqrt()
                first[at:at + n] = st['exp_avg'].float().flatten() / (1 - beta1 ** steps)
            at += n
        scale = 1. / (root + eps)

        def adam(rows_):
            r, m = root[rows_], first[rows_]
            q = torch.quantile(r[torch.randint(len(r), (min(len(r), 2_000_000),), device=device)],
                               torch.tensor([.1, .5, .9], device=device))
            return dict(root_v_quantiles=[float(x) for x in q], share_root_v_below_eps=float((r < eps).float().mean()),
                        share_root_v_below_3eps=float((r < 3 * eps).float().mean()),
                        mean_step_in_lr_units=float((m.abs() / (r + eps)).mean()),
                        mean_abs_m_over_root_v=float((m.abs() / r.clamp_min(1e-12)).mean()))
        say('adam', dict(steps=steps, eps=eps, overall=adam(torch.arange(total, device=device)),
                         by_group={g: adam(index[g]) for g in groups}))
        scaled = {n: mean[n] * scale for n in names}
        say('adam_scaled_mean_update', dict(
            overall={n: float(scaled[n].norm()) for n in names},
            by_group={g: {n: float(scaled[n][index[g]].norm()) for n in names} for g in groups}))
        del half, mean, scaled, root, first, scale, policy
        torch.cuda.empty_cache()

        # ---- B. the update, with and without its terms -------------------------------------------------------
        probe_rows = order[:8192]

        @torch.no_grad()
        def outputs():
            was = model.training
            model.eval()
            parts = []
            for idx in probe_rows.split(size):
                batch, t = batch_of(idx)
                logits, value = forward_by_length(model, batch, precision, None)[:2]
                parts.append((logits.float().log_softmax(-1), value.float(), batch['mask'], t[5], t[6]))
            model.train(was)
            return [torch.cat(x) for x in zip(*parts)]
        base_logp, base_value, legal, active_p, hand_p = outputs()
        if lr:
            for group in optimizer.param_groups:
                group['lr'] = float(lr)
        say('part_b_lr', optimizer.param_groups[0]['lr'])
        weights, moments = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
        flat0 = torch.cat([p.detach().float().flatten() for p in params])
        zeros = torch.zeros_like(advantages)
        arms = dict(all_terms=(advantages, {}),
                    value_and_outcome_only=(zeros, dict(entropy_coef=0., entropy_coef_macro=0.)),
                    policy_and_entropy_only=(advantages, dict(value_coef=0., outcome_coef=0.)),
                    entropy_only=(zeros, dict(value_coef=0., outcome_coef=0.)),
                    policy_only=(advantages, dict(value_coef=0., outcome_coef=0., entropy_coef=0.,
                                                  entropy_coef_macro=0.)))
        result = {}
        for name, (adv_arm, change) in arms.items():
            model.load_state_dict(weights)
            optimizer.load_state_dict(moments)
            torch.manual_seed(1234)
            m = real(model, optimizer, obs, actions, old_logp, adv_arm, returns, outcomes, dict(cfg, **change),
                     completed=completed, rows=rows, teacher=None, display=display)
            logp, value, _, _, _ = outputs()
            row_kl = (base_logp.exp() * (base_logp - logp).masked_fill(~legal, 0.)).sum(-1)
            moved = base_logp.argmax(-1) != logp.argmax(-1)
            row_entropy = -(logp.exp() * logp.masked_fill(~legal, 0.)).sum(-1)
            base_entropy = -(base_logp.exp() * base_logp.masked_fill(~legal, 0.)).sum(-1)
            flat1 = torch.cat([p.detach().float().flatten() for p in params])
            result[name] = dict(
                trainer_kl=m.get('kl'), clip_fraction=m.get('clip_fraction'), grad_norm=m.get('grad_norm'),
                steps=m.get('updates'), weights_moved=float((flat1 - flat0).norm()),
                weights_moved_by_group={g: float((flat1 - flat0)[index[g]].norm()) for g in groups},
                policy_kl_hand=float(row_kl[active_p & hand_p].mean()),
                policy_kl_shop=float(row_kl[active_p & ~hand_p].mean()),
                top_move_changed_hand=float(moved[active_p & hand_p].float().mean()),
                top_move_changed_shop=float(moved[active_p & ~hand_p].float().mean()),
                entropy_change_hand=float((row_entropy - base_entropy)[active_p & hand_p].mean()),
                entropy_change_shop=float((row_entropy - base_entropy)[active_p & ~hand_p].mean()),
                value_rms_change=float((value - base_value).square().mean().sqrt()))
            print('PROBE arm', name, json.dumps(result[name]), flush=True)
            if name == 'all_terms':
                end_all = flat1 - flat0
            else:
                result[name]['cosine_with_all_terms'] = float(F.cosine_similarity(flat1 - flat0, end_all, dim=0))
        out['arms'] = result
        with open(os.path.join(run, 'probe.json'), 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
        print('PROBE done', flush=True)
        os._exit(0)                                              # the collector threads are still running

    ppo._optimize = spy
    train.main(['--config', cfg_file, '--run', run, '--resume', start, '--updates', '1'])


def heldout(start, run, envs='1024', arms='c16:lr=1.1e-5;c2:lr=1.1e-5,value_coef=2'):
    from balatro_ai import ppo, train
    from balatro_ai.performance import execution_settings, forward_by_length, stage_rollout
    real = ppo._optimize
    os.makedirs(run, exist_ok=True)
    state = torch.load(start, map_location='cpu', weights_only=False)
    cfg0 = dict(state['config'])
    del state
    cfg0.update(num_envs=int(envs), num_threads=8, distill_coef=0.0, compile_learner=False)
    cfg0.update(only_decks())
    cfg_file = os.path.join(run, 'probe-config.json')
    with open(cfg_file, 'w', encoding='utf-8') as f:
        json.dump(cfg0, f)
    plan = []
    for arm in arms.split(';'):
        name, _, rest = arm.partition(':')
        change = {}
        for item in filter(None, rest.split(',')):
            key, value = item.split('=')
            change[key] = float(value)
        plan.append((name, change))
    out = {}

    def spy(model, optimizer, obs, actions, old_logp, advantages, returns, outcomes, cfg, completed=None, rows=None,
            teacher=None, display=None):
        device = next(model.parameters()).device
        count = actions.numel()
        lanes = int(cfg['num_envs'])
        # The rollout is [step, lane] flattened, so a target's lane is its flat index modulo the lanes.
        base_rows = torch.arange(count) if rows is None else torch.as_tensor(rows, dtype=torch.long, device='cpu')
        lane = base_rows % lanes
        first = lane % 2 == 0
        idx_a, idx_b = first.nonzero().squeeze(1), (~first).nonzero().squeeze(1)
        settings = execution_settings(device, cfg)
        precision = settings['precision']
        per_phase = bool(cfg.get('phase_advantage_norm', False))
        actor = obs['mask'][base_rows].sum(-1) > 1
        hand = obs['meta'][base_rows][:, 0] == getattr(model, 'tactical_phase', 1)
        present = (obs['entities'][:, :, 0] != 0).cpu()[base_rows]
        limits = (present * torch.arange(1, present.shape[1] + 1)).amax(1).clamp_min(1)
        stored, _ = stage_rollout(obs, (), device, settings['rollout_device'], rows=base_rows)
        clip = cfg.get('clip_ratio', .2)
        act_b, hand_b = actor[idx_b].cpu(), hand[idx_b].cpu()
        adv_b = ppo.normalize_actor_advantages(advantages[idx_b].cpu(), act_b, hand_b, per_phase)
        old_b, ret_b, taken_b, lane_b = (old_logp[idx_b].float().cpu(), returns[idx_b].float().cpu(),
                                         actions[idx_b].long().cpu(), lane[idx_b])
        groups = dict(hand=act_b & hand_b, shop=act_b & ~hand_b, all=act_b)
        print('PROBE heldout_setup', json.dumps(dict(
            decisions=count, lanes=lanes, learn_on=len(idx_a), measure_on=len(idx_b),
            measured={k: int(v.sum()) for k, v in groups.items()})), flush=True)

        @torch.no_grad()
        def outputs():
            was = model.training
            model.eval()
            logp, values, spread_of = [], [], []
            for idx in idx_b.split(4096):
                at = base_rows[idx]
                bound = int(limits[idx].max())
                batch = {k: (v[at, :bound] if k == 'entities' else v[at]).to(device) for k, v in stored.items()}
                logits, value = forward_by_length(model, batch, precision, None)[:2]
                picked = taken_b[idx_b_place[idx]].to(device)
                every = logits.float().log_softmax(-1)
                logp.append(every.gather(1, picked[:, None]).squeeze(1).cpu())
                spread_of.append(-(every.exp() * every.masked_fill(~batch['mask'], 0.)).sum(-1).cpu())
                values.append(value.float().cpu())
            model.train(was)
            return torch.cat(logp), torch.cat(values), torch.cat(spread_of)
        idx_b_place = torch.empty(count, dtype=torch.long)
        idx_b_place[idx_b] = torch.arange(len(idx_b))
        logp0, value0, entropy0 = outputs()
        ratio0 = (logp0 - old_b).exp()
        weights, moments = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())

        def spread(rows_, mask):
            """(mean over the masked decisions, its standard error from lane to lane)"""
            total = torch.zeros(lanes).index_add_(0, lane_b[mask], rows_[mask].double().float())
            used = torch.zeros(lanes).index_add_(0, lane_b[mask], torch.ones(int(mask.sum())))
            total, used = total[1::2], used[1::2]               # the measured half holds the odd lanes
            n = float(mask.sum())
            return float(rows_[mask].double().mean()), float(total.std() * len(total) ** .5 / n)
        for name, change in plan:
            model.load_state_dict(weights)
            optimizer.load_state_dict(moments)
            change = dict(change)
            rate = change.pop('lr', None)
            if rate:
                for group in optimizer.param_groups:
                    group['lr'] = float(rate)
            torch.manual_seed(1234)
            m = real(model, optimizer, obs, actions[idx_a], old_logp[idx_a], advantages[idx_a], returns[idx_a],
                     outcomes[idx_a], dict(cfg, **change), completed=completed, rows=base_rows[idx_a], teacher=None,
                     display=None)
            logp1, value1, entropy1 = outputs()
            ratio1 = (logp1 - old_b).exp()
            plain = (ratio1 - ratio0) * adv_b
            clipped = (torch.minimum(ratio1 * adv_b, ratio1.clamp(1 - clip, 1 + clip) * adv_b)
                       - torch.minimum(ratio0 * adv_b, ratio0.clamp(1 - clip, 1 + clip) * adv_b))
            step = (logp1 - logp0)
            kl = step.exp() - 1 - step                           # of the taken moves, as the trainer reads it
            row = dict(lr=optimizer.param_groups[0]['lr'], change=change, steps=m.get('updates'),
                       trainer_kl=m.get('kl'), trainer_clip=m.get('clip_fraction'), grad_norm=m.get('grad_norm'),
                       value_error_before=float((value0 - ret_b).square().mean()),
                       value_error_after=float((value1 - ret_b).square().mean()))
            for key, mask in groups.items():
                gain, gain_se = spread(plain, mask)
                cgain, cgain_se = spread(clipped, mask)
                row[key] = dict(gain=gain, gain_se=gain_se, clipped_gain=cgain, clipped_gain_se=cgain_se,
                                kl=float(kl[mask].double().mean()),
                                entropy_before=float(entropy0[mask].double().mean()),
                                entropy_after=float(entropy1[mask].double().mean()))
            out[name] = row
            print('PROBE heldout', name, json.dumps(row), flush=True)
        with open(os.path.join(run, 'probe.json'), 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
        print('PROBE done', flush=True)
        os._exit(0)

    ppo._optimize = spy
    train.main(['--config', cfg_file, '--run', run, '--resume', start, '--updates', '1'])


def decks(start, run, envs='2048', rounds='32'):
    """Per-deck policy gradients of the save, in 8 independent folds, with no update (see the module notes)."""
    import numpy as np
    from balatro_ai import ppo, train
    from balatro_ai.performance import execution_settings, forward_by_length, stage_rollout
    os.makedirs(run, exist_ok=True)
    state = torch.load(start, map_location='cpu', weights_only=False)
    cfg0 = dict(state['config'])
    del state
    # async_learn off: collecting the next rollout beside the gradients filled the 12 GB laptop card (12-05).
    cfg0.update(num_envs=int(envs), num_threads=8, distill_coef=0.0, compile_learner=False, eval_every=0,
                save_every=0, archive_every=0, inspect_every=0, release_gpu_cache=True, async_learn=False,
                policy_chunk=2048)
    cfg0.update(only_decks())
    cfg_file = os.path.join(run, 'probe-config.json')
    with open(cfg_file, 'w', encoding='utf-8') as f:
        json.dump(cfg0, f)
    names, folds, total_rounds = list(train.ALL_DECKS), 8, int(rounds)
    D = len(names)
    acc, tally = {}, dict(actor=np.zeros((folds, D)), rows=np.zeros((folds, D)), adv_sq=np.zeros((folds, D)),
                         ret=np.zeros((D, 3)), err=np.zeros((D, 2)))
    done = [0]

    def spy(model, optimizer, obs, actions, old_logp, advantages, returns, outcomes, cfg, completed=None, rows=None,
            teacher=None, display=None):
        device = next(model.parameters()).device
        named = [(n, p) for n, p in model.named_parameters() if not n.startswith(ppo.DISPLAY_PREFIX)]
        params = [p for _, p in named]
        if not acc:
            # 8 x 15 x 4.1M floats = 2 GB each: the policy's on the GPU, the value's in memory (both on a 12 GB
            # laptop card left the collector too little room; 12-05 the first try ran at 700 decisions/s).
            width = sum(p.numel() for p in params)
            acc.update(policy=torch.zeros(folds, D, width, device=device), value=torch.zeros(folds, D, width))
        began = time.perf_counter()
        entry = {}
        if torch.cuda.is_available():                            # the collection's peak, then the gradients' own
            entry = dict(collect_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        count = actions.numel()
        base_rows = torch.arange(count) if rows is None else torch.as_tensor(rows, dtype=torch.long, device='cpu')
        fold = fold_of(base_rows, int(cfg['num_envs']), folds)
        meta = obs['meta'][base_rows].cpu()
        deck = meta[:, 2].long()
        actor = (obs['mask'][base_rows].sum(-1) > 1).cpu()
        hand = meta[:, 0] == getattr(model, 'tactical_phase', 1)
        # As in training: the advantages are normalized over the whole rollout, not per deck.
        adv = ppo.normalize_actor_advantages(advantages.cpu(), actor, hand,
                                             bool(cfg.get('phase_advantage_norm', False)))
        ret_all, taken = returns.float().cpu(), actions.long().cpu()
        settings = execution_settings(device, cfg)
        precision = settings['precision']
        present = (obs['entities'][:, :, 0] != 0).cpu()[base_rows]
        limits = (present * torch.arange(1, present.shape[1] + 1)).amax(1).clamp_min(1)
        stored, _ = stage_rollout(obs, (), device, settings['rollout_device'], rows=base_rows)
        coef_value = float(cfg.get('value_coef', .5))
        # 512 positions at a time: a 2,048-position chunk's activations (attention over the entities and the
        # candidates, kept for two backward passes) took 6.4 GB of the 12 GB laptop card. The sums are the same.
        size = min(int(cfg['minibatch']), 512)

        def flat(grads):
            return torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten()
                              for g, p in zip(grads, params)])
        for f in range(folds):
            for d in range(D):
                idx = ((fold == f) & (deck == d)).nonzero().squeeze(1)
                for chunk in (idx.split(size) if len(idx) else ()):
                    at = base_rows[chunk]
                    bound = int(limits[chunk].max())
                    batch = {k: (v[at, :bound] if k == 'entities' else v[at]).to(device) for k, v in stored.items()}
                    logits, value = forward_by_length(model, batch, precision, None)[:2]
                    logp = logits.float().log_softmax(-1).gather(1, taken[chunk].to(device)[:, None]).squeeze(1)
                    act, a, r = actor[chunk].to(device), adv[chunk].to(device), ret_all[chunk].to(device)
                    # Summed here; divided by the fold's decisions at the end, as the loss's mean would be.
                    policy_loss = -(a * logp).masked_fill(~act, 0.).sum()
                    value_loss = coef_value * .5 * (value.float() - r).square().sum()
                    acc['policy'][f, d] += flat(torch.autograd.grad(policy_loss, params, retain_graph=True,
                                                                    allow_unused=True))
                    acc['value'][f, d] += flat(torch.autograd.grad(value_loss, params, allow_unused=True)).cpu()
                    with torch.no_grad():
                        e = (r - value.float()).double().cpu()
                        rr = r.double().cpu()
                        tally['actor'][f, d] += float(act.sum())
                        tally['rows'][f, d] += len(chunk)
                        tally['adv_sq'][f, d] += float(a[act].double().square().sum())
                        tally['ret'][d] += [len(chunk), float(rr.sum()), float(rr.square().sum())]
                        tally['err'][d] += [float(e.sum()), float(e.square().sum())]
                    del logits, value, logp, policy_loss, value_loss
        memory = {}
        if torch.cuda.is_available():
            memory = dict(entry, peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                          reserved_gb=round(torch.cuda.memory_reserved() / 2 ** 30, 2))
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()                             # room for the collector's next rollout
        done[0] += 1
        print('PROBE round', done[0], 'of', total_rounds, 'decisions', count,
              'seconds', round(time.perf_counter() - began, 1), json.dumps(memory), flush=True)
        if done[0] < total_rounds:
            return {}
        finish(optimizer, params, device)

    def finish(optimizer, params, device):
        group0 = optimizer.param_groups[0]
        beta2, eps = group0['betas'][1], group0['eps']
        root, at, steps = [], 0, 0
        for p in params:
            st = optimizer.state.get(p, {})
            if 'exp_avg_sq' not in st:
                raise SystemExit('the save carries no optimizer state for every weight; the Adam scaling needs it')
            steps = int(st['step'].item()) if torch.is_tensor(st['step']) else int(st['step'])
            root.append((st['exp_avg_sq'].float().flatten() / (1 - beta2 ** steps)).sqrt())
        weight = (1. / (torch.cat(root).to(device) + eps)).square()
        decisions = tally['actor']
        # In place: a divided copy of 2 x 2 GB ran the laptop out of memory.
        vectors = dict(policy=acc['policy'].div_(torch.as_tensor(decisions.sum(1), dtype=torch.float32,
                                                                 device=device)[:, None, None]),
                       value=acc['value'].div_(torch.as_tensor(tally['rows'].sum(1),
                                                               dtype=torch.float32)[:, None, None]))
        out = dict(setup=dict(start=start, rounds=total_rounds, lanes=int(envs), folds=folds, adam_steps=steps,
                              eps=eps, decks=names))
        with np.errstate(invalid='ignore', divide='ignore'):
            for space, w in (('plain', None), ('adam', weight)):
                for term in ('policy', 'value'):
                    out[f'{term}_{space}'] = jackknife(deck_summary, gram(vectors[term], w), decisions)
            n, s1, s2 = tally['ret'].T
            spread = s2 / n - (s1 / n) ** 2
            e1, e2 = tally['err'].T
            out['decks'] = dict(
                decisions_actor=decisions.sum(0), decisions_all=tally['rows'].sum(0),
                decision_share=decisions.sum(0) / decisions.sum(),
                advantage_rms=np.sqrt(tally['adv_sq'].sum(0) / decisions.sum(0)),
                value_explained=1 - (e2 / n - (e1 / n) ** 2) / spread)
        out['verdicts'] = judge(out['policy_adam'], out['policy_plain'], names)
        text = json.dumps(out, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        with open(os.path.join(run, 'probe.json'), 'w', encoding='utf-8') as f:
            f.write(text)
        print('PROBE verdicts', json.dumps(out['verdicts']), flush=True)
        print('PROBE done', flush=True)
        os._exit(0)                                              # the collector threads are still running

    ppo._optimize = spy
    train.main(['--config', cfg_file, '--run', run, '--resume', start, '--updates', str(total_rounds)])


if __name__ == '__main__':
    {'terms': main, 'heldout': heldout, 'decks': decks}[sys.argv[1]](*sys.argv[2:])
