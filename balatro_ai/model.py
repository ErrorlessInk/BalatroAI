"""Public information Transformer with phase-specific policy and run-return critics."""
import numpy as np
import torch
from torch import nn
import torch.utils.checkpoint
from torch.nn import functional as F

OBS_KEYS = ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta', 'hidden', 'hidden_blind')
# Optional observation parts: 'hidden' holds the training-only rows of the real run that only
# a separate critic reads (native `hidden_rows`), 'hidden_blind' the summary of what the next
# blind does with the real run's future (native `hidden_blind`); the policy never sees them.
OPTIONAL_KEYS = ('meta', 'inventory', 'hidden', 'hidden_blind')
# Columns of a hidden row (native simulation::HIDDEN_COLS) and of the summary (HIDDEN_BLIND_COLS).
HIDDEN_COLS = 8
HIDDEN_BLIND_COLS = 6
# A blind selection (engine action type 2) that names a joker as its target is the choice to feed
# that joker to the Ceremonial Dagger; without a target it is the plain selection.
SELECT_BLIND = 2
DISCARD = 1
# Log-odds of each such choice against the plain selection when the head is first added.
CHOICE_BIAS = -2.0
# What a separate critic does not need: everything that scores candidates or predicts the win.
CRITIC_UNUSED = ('action_type', 'action_attrs', 'discard_attrs', 'candidate', 'candidate_mlp', 'candidate_attention',
                 'inventory_counts', 'public_arithmetic', 'policy_hand', 'policy_macro', 'win', 'choice')


def critic_from_shared(weights, model):
    """Weights for `model` (built with a separate critic) whose critic is a copy of the shared network."""
    out = dict(weights)
    for key in model.critic.state_dict():
        out[f'critic.{key}'] = weights[key].clone()
    return out


def to_tensors(packet, device='cpu', compact=True):
    """Copy immutable frames and trim padded suffixes without changing row indices."""
    out = {}
    for key in OBS_KEYS:
        if key not in packet:
            if key not in OPTIONAL_KEYS:
                raise KeyError(key)
            continue
        data = packet[key]
        if key in ('entities', 'inventory') and compact:
            column = 0 if key == 'entities' else 6
            if isinstance(data, torch.Tensor):
                used = (data[:, :, column] != 0).any(0).nonzero()
                bound = int(used[-1, 0]) + 1 if len(used) else 1
                data = data[:, :max(1, bound)]
            elif isinstance(data, np.ndarray):
                used = np.flatnonzero((data[:, :, column] != 0).any(axis=0))
                bound = int(used[-1]) + 1 if len(used) else 1
                data = data[:, :max(1, bound)]
        if isinstance(data, np.ndarray) and not data.flags.writeable:
            data = data.copy()
        dtype = torch.bool if key == 'mask' else torch.float32
        out[key] = torch.as_tensor(data, dtype=dtype, device=device)
    return out


class GRUGate(nn.Module):
    """GTrXL's GRU-type gate (Parisotto et al., ICML 2020, Sec. 3.2), merging a sub-layer's output
    ``y`` into the stream ``x`` in place of ``x + y``:
        r = σ(W_r y + U_r x),  z = σ(W_z y + U_z x − b_g),  ĥ = tanh(W_g y + U_g (r ⊙ x)),
        (1 − z) ⊙ x + z ⊙ ĥ.
    The z bias starts at −``bias`` (the paper's b_g = 2), so at first the stream passes almost
    unchanged ("gated identity initialization"). The y-projections carry biases (r and ĥ start at 0)."""

    def __init__(self, width, bias=2.):
        super().__init__()
        self.width = width
        self.wy = nn.Linear(width, 3*width)
        self.ux = nn.Linear(width, 2*width, bias=False)
        self.ug = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            self.wy.bias.zero_()
            self.wy.bias[width:2*width] = -float(bias)

    def forward(self, x, y):
        yr, yz, yg = self.wy(y).split(self.width, -1)
        xr, xz = self.ux(x).split(self.width, -1)
        r = torch.sigmoid(yr + xr)
        z = torch.sigmoid(yz + xz)
        h = torch.tanh(yg + self.ug(r * x))
        return x + z * (h - x)


class AttentionBlock(nn.Module):
    """Pre-norm block. ``gate='gru'`` (author 12-04): each sub-layer's ReLU'd output goes through a
    GRUGate instead of being added (GTrXL Eqs. 6 and 8); the default keeps the plain residual sums."""

    def __init__(self, width, heads, gate='residual', gate_bias=2.):
        super().__init__()
        if gate not in ('residual', 'gru'):
            raise ValueError(f'unsupported block gate {gate!r}')
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(approximate='tanh'),
                                nn.Linear(2*width, width))
        self.gate1 = GRUGate(width, gate_bias) if gate == 'gru' else None
        self.gate2 = GRUGate(width, gate_bias) if gate == 'gru' else None

    def forward(self, x, allowed):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None, None, :])
        y = self.out(z.transpose(1, 2).reshape(batch, length, width))
        if self.gate1 is None:
            x = x + y
            return x + self.ff(self.norm2(x))
        x = self.gate1(x, F.relu(y))
        return self.gate2(x, F.relu(self.ff(self.norm2(x))))


class ActorCritic(nn.Module):
    def __init__(self, spec, width=128, layers=3, heads=4, score_prior=0., center_count=None,
                 architecture='entity_transformer_v1', public_arithmetic='none', whatif_prior=0.,
                 candidate_scorer='additive', order_choices=False, effect_table=False, separate_critic=False,
                 hidden_draws=0, hidden_blind=False, privileged_value=False, value_bins=0,
                 value_range=(-1.5, 1.75), value_from='scalar', discard_whatif_split=False, block_gate='residual',
                 gate_bias=2., display_heads=False, _critic=False):
        super().__init__()
        if discard_whatif_split and spec['candidate_dim'] < 48:
            raise ValueError('discard_whatif_split needs the discard what-if columns 40-47')
        if value_from not in ('scalar', 'categorical') or (value_from == 'categorical' and not value_bins):
            raise ValueError("value_from is 'scalar', or 'categorical' with value_bins")
        if (hidden_draws or hidden_blind) and not (separate_critic or privileged_value or _critic):
            raise ValueError('hidden information needs a separate critic or a privileged value head: '
                             'the policy must never read it')
        if privileged_value and separate_critic:
            raise ValueError('privileged_value is the alternative to a separate critic, not an addition')
        if candidate_scorer not in ('additive', 'mlp'):
            raise ValueError(f'unsupported candidate_scorer {candidate_scorer!r}')
        # Fixed prior on the schema-7 public what-if: candidate column 41 is the measured change
        # in ln(best next-hand score) if this run-level action is taken, column 40 its valid flag.
        self.whatif_prior = float(whatif_prior)
        if self.whatif_prior and spec['candidate_dim'] < 45:
            raise ValueError('whatif_prior needs the schema-7 what-if candidate columns')
        if width % heads or layers < 1 or spec['candidate_dim'] < 11 or spec['entity_dim'] < 4:
            raise ValueError('unsupported Transformer dimensions or observation schema')
        has_inventory = ('inventory_count' in spec or 'inventory_dim' in spec or
                         spec.get('schema_version', 0) >= 4)
        if has_inventory and (spec.get('inventory_count'), spec.get('inventory_dim')) != (128, 8):
            raise ValueError('unsupported inventory schema: expected inventory_count=128, inventory_dim=8')
        if architecture not in ('entity_transformer_v1', 'candidate_attention_v2'):
            raise ValueError(f'unsupported architecture {architecture!r}')
        if architecture == 'candidate_attention_v2' and not has_inventory:
            raise ValueError('candidate_attention_v2 requires the public inventory schema')
        if public_arithmetic not in ('none', 'v1'):
            raise ValueError(f'unsupported public_arithmetic mode {public_arithmetic!r}')
        self.inventory_count = 128 if has_inventory else None
        self.score_prior = float(score_prior)
        self.tactical_phase = spec.get('tactical_phase', 1)
        self.center = nn.Embedding(center_count or spec.get('center_count', 300), width, padding_idx=0)
        self.entity_type = nn.Embedding(16, width, padding_idx=0)
        self.position = nn.Embedding(spec['entity_count'] + 1, width)
        self.card_codes = nn.ModuleDict({name:nn.Embedding(count, width, padding_idx=0)
                                         for name, count in [('rank', 15), ('suit', 5), ('edition', 5), ('seal', 5)]})
        self.entity_attrs = nn.Linear(spec['entity_dim'] - 3, width)
        self.active_blind = nn.Embedding(33, width, padding_idx=0)
        self.upcoming_boss = nn.Embedding(33, width, padding_idx=0)
        self.global_token = nn.Linear(spec['global_dim'], width)
        self.phase = nn.Embedding(8, width)
        self.stake = nn.Embedding(9, width)
        self.deck = nn.Embedding(16, width)
        self.blocks = nn.ModuleList(AttentionBlock(width, heads, block_gate, gate_bias) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.action_type = nn.Embedding(32, width)
        self.action_attrs = nn.Linear(spec['candidate_dim'] - 7, width)
        # The discard what-ifs' own reader (12-01). With `discard_samples` on, a discard row's
        # columns 40-47 hold its one-step what-if; columns 40-44 are the ones the build what-ifs
        # fill, read by `action_attrs` with weights learnt on those. With the split, discard rows
        # hide 40-47 from `action_attrs` (as when the option was off) and this layer reads them;
        # it starts at zero, so adding it changes no output.
        self.discard_attrs = None
        if discard_whatif_split:
            self.discard_attrs = nn.Linear(8, width)
            nn.init.zeros_(self.discard_attrs.weight)
            nn.init.zeros_(self.discard_attrs.bias)
        self.slots = nn.Parameter(torch.empty(5, width))
        nn.init.normal_(self.slots, mean=1., std=.12)
        self.candidate = nn.Linear(3*width+3, width)
        # 'additive' adds the state context to one linear map of the candidate, so candidate
        # and state meet only inside a single tanh. 'mlp' scores the concatenation of the
        # candidate, its referenced entities and the state context with a two-layer MLP.
        self.candidate_mlp = None
        if candidate_scorer == 'mlp':
            self.candidate_mlp = nn.Sequential(nn.Linear(4*width+3, 2*width), nn.GELU(approximate='tanh'),
                                               nn.Linear(2*width, width))
        self.policy_hand = nn.Linear(width, 1)
        self.policy_macro = nn.Linear(width, 1)
        self.value_hand = nn.Linear(width, 1)
        self.value_macro = nn.Linear(width, 1)
        self.win = nn.Linear(width, 1)
        # The categorical value heads (value_dist.py, 12-01): a distribution of the return over
        # `value_bins` bins of `value_range`, one head per phase like the scalar ones. They start
        # at zero, so adding them changes no output; they train on the same returns (PPO's
        # `value_dist_coef`), and with value_from='categorical' their mean is the value.
        self.value_bins = int(value_bins) if not _critic else 0
        self.value_range = tuple(float(x) for x in value_range)
        self.value_from = value_from if self.value_bins else 'scalar'
        self.value_dist_hand = self.value_dist_macro = None
        if self.value_bins:
            from .value_dist import support
            self.value_dist_hand = nn.Linear(width, self.value_bins)
            self.value_dist_macro = nn.Linear(width, self.value_bins)
            for head in (self.value_dist_hand, self.value_dist_macro):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            self.register_buffer('value_support', support(*self.value_range, self.value_bins), persistent=False)
        if has_inventory:
            self.inventory_bonus = nn.Linear(1, width)
            # Mix all attributes before pooling: a linear group map would collapse
            # Glass-Spade/normal-Heart and normal-Spade/Glass-Heart to marginals.
            self.inventory_group = nn.Sequential(nn.Linear(width, width), nn.GELU(approximate='tanh'),
                                                 nn.Linear(width, width))
            # Separate total/remaining sums and absolute counts; never average away
            # multiplicity. No bias means an empty inventory contributes exactly zero.
            self.inventory_pool = nn.Linear(2*width+2, width, bias=False)

        self.candidate_attention = None
        if architecture == 'candidate_attention_v2':
            self.inventory_counts = nn.Linear(2, width, bias=False)
            self.candidate_attention = nn.MultiheadAttention(width, heads, batch_first=True)

        self.public_arithmetic = None
        if public_arithmetic == 'v1':
            from .public_calculators import PUBLIC_ARITHMETIC_DIM
            self.public_arithmetic = nn.Linear(PUBLIC_ARITHMETIC_DIM, width, bias=False)
            nn.init.zeros_(self.public_arithmetic.weight)

        # What each card's text says, as fixed features by center id (effects_table.py), read
        # through a layer that starts at zero. The table is stored with the checkpoint, so a
        # corrected row does not change what an older checkpoint reads.
        self.effect = None
        if effect_table:
            from .effects_table import matrix
            self.register_buffer('effects', matrix(self.center.num_embeddings))
            self.effect = nn.Linear(self.effects.shape[1], width, bias=False)
            nn.init.zeros_(self.effect.weight)

        self.choice = None
        if order_choices:
            self.choice = nn.Linear(width, 1)
            nn.init.zeros_(self.choice.weight)
            nn.init.constant_(self.choice.bias, CHOICE_BIAS)

        # A second network of the same shape that only estimates values (11-27). The actor above
        # keeps its own value head and loss; advantages and returns come from this one, which
        # trains and is clipped on its own. Split off a trained shared network it starts as an
        # exact copy (critic_from_shared), so nothing changes at the split.
        self.critic = None
        if separate_critic:
            critic = ActorCritic(spec, width=width, layers=layers, heads=heads, score_prior=score_prior,
                                 center_count=center_count, architecture=architecture,
                                 public_arithmetic=public_arithmetic, whatif_prior=whatif_prior,
                                 candidate_scorer=candidate_scorer, order_choices=order_choices,
                                 effect_table=effect_table, hidden_draws=hidden_draws, hidden_blind=hidden_blind,
                                 block_gate=block_gate, gate_bias=gate_bias, _critic=True)
            for name in CRITIC_UNUSED:
                setattr(critic, name, None)
            self.critic = critic

        # The critic's reader of the hidden rows (11-27): the next `hidden_draws` cards the real
        # run draws, as tokens made of the critic's own card embeddings plus their place in the
        # draw order, read together with the state summary by two attention blocks. What it
        # finds is added to the summary through a layer that starts at zero, so adding the
        # reader to a trained critic changes no value.
        self.hidden_draws = int(hidden_draws) if _critic else 0
        self.hidden_order = self.hidden_blocks = self.hidden_norm = self.hidden_out = None
        if self.hidden_draws:
            self.hidden_order = nn.Embedding(self.hidden_draws, width)
            self.hidden_debuff = nn.Parameter(torch.zeros(width))
            self.hidden_blocks = nn.ModuleList(AttentionBlock(width, heads) for _ in range(2))
            self.hidden_norm = nn.LayerNorm(width)
            self.hidden_out = nn.Linear(width, width)
            nn.init.zeros_(self.hidden_out.weight)
            nn.init.zeros_(self.hidden_out.bias)
        # The next-blind summary goes into the same state summary through its own layer of zeros.
        self.hidden_blind_in = None
        if hidden_blind and _critic:
            self.hidden_blind_in = nn.Linear(HIDDEN_BLIND_COLS, width)
            nn.init.zeros_(self.hidden_blind_in.weight)
            nn.init.zeros_(self.hidden_blind_in.bias)

        # AlphaDefect's way (11-27 night, the author: start on it early): no second network. The
        # value heads get a small MLP over [state summary, hidden summary], whose last layer starts
        # at zero, so adding it changes no value; its gradient reaches the shared network. The
        # hidden summary is the next draws pooled with weights exp(-4 x place / k), as AlphaDefect's
        # draw-pile channel, plus the next-blind summary. Nothing hidden enters the encoder, the
        # candidate scorer or the win head, so the policy never reads it.
        self.privileged_hand = self.privileged_macro = None
        self.privileged_draws = int(hidden_draws) if privileged_value and not _critic else 0
        self.privileged_draw_proj = self.privileged_blind_in = None
        if privileged_value and not _critic:
            if self.privileged_draws:
                k = self.privileged_draws
                self.register_buffer('privileged_weights', torch.exp(-4. * torch.arange(k) / k), persistent=False)
                self.privileged_debuff = nn.Parameter(torch.zeros(width))
                self.privileged_draw_proj = nn.Linear(width, width)
            if hidden_blind:
                self.privileged_blind_in = nn.Linear(HIDDEN_BLIND_COLS, width)
            self.privileged_norm = nn.LayerNorm(width)

            def head():
                mlp = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.GELU(approximate='tanh'), nn.Linear(2 * width, 1))
                nn.init.zeros_(mlp[-1].weight)
                nn.init.zeros_(mlp[-1].bias)
                return mlp
            self.privileged_hand, self.privileged_macro = head(), head()

        # Display win heads (author 12-04): win probability now (global token) and after each move
        # before the luck lands (each candidate's embedding, what the policy heads read). Both read
        # detached features, so no gradient of theirs reaches the shared network; PPO clips them on
        # their own (ppo.DISPLAY_PREFIX). Play is the same with or without them.
        self.display_state = self.display_action = None
        if display_heads and not _critic:
            def display_head():
                return nn.Sequential(nn.Linear(width, width), nn.GELU(approximate='tanh'), nn.Linear(width, 1))
            self.display_state, self.display_action = display_head(), display_head()

    def _encode_inventory(self, inventory, batch):
        if inventory is None:
            raise ValueError('inventory observation is required by this model schema')
        if (inventory.ndim != 3 or inventory.shape[0] != batch or inventory.shape[2] != 8 or
                inventory.shape[1] > self.inventory_count):
            raise ValueError('inventory observation must have shape [batch, at most 128 groups, 8 fields]')
        # Padding is defined only by total_count. Mask before embeddings/arithmetic,
        # so irrelevant attribute contents cannot affect outputs or introduce NaNs.
        inventory = torch.where(inventory[:, :, 6:7] > 0, inventory, 0.)
        center = inventory[:, :, 0].long().clamp(0, self.center.num_embeddings - 1)
        group = self.center(center) + self.inventory_bonus(inventory[:, :, 5:6])
        for name, col, scale in [('rank', 1, 14), ('suit', 2, 4), ('edition', 3, 4), ('seal', 4, 4)]:
            code = (inventory[:, :, col]*scale).round().long().clamp(0, scale)
            group = group + self.card_codes[name](code)
        group = self.inventory_group(group)
        counts = inventory[:, :, 6:8]
        pooled = torch.bmm(counts.transpose(1, 2), group).flatten(1)
        summary = self.inventory_pool(torch.cat((pooled, counts.sum(1)), dim=-1))
        return summary, group, counts

    def _encode_state(self, obs):
        ent = obs['entities']
        if self.candidate_attention is not None:
            ent = torch.where(ent[:, :, :1] > 0, ent, 0.)
        kind = ent[:, :, 0].long().clamp(0, 15)
        center = ent[:, :, 1].long().clamp(0, self.center.num_embeddings - 1)
        pos = ent[:, :, 2].long().clamp(0, self.position.num_embeddings - 1)
        entity = self.center(center) + self.entity_type(kind) + self.position(pos) + self.entity_attrs(ent[:, :, 3:])
        if self.effect is not None:
            entity = entity + self.effect(self.effects[center].to(entity.dtype))
        for name, col, scale in [('rank', 3, 14), ('suit', 4, 4), ('edition', 10, 4), ('seal', 11, 4)]:
            if ent.shape[2] > col:
                code = (ent[:, :, col]*scale).round().long().clamp(0, scale)
                entity = entity + self.card_codes[name](code)
        global_token = self.global_token(obs['global'])
        group = counts = None
        if self.inventory_count is not None:
            summary, group, counts = self._encode_inventory(obs.get('inventory'), len(ent))
            global_token = global_token + summary
        if obs['global'].shape[-1] > 252:
            blind_ids = (32*obs['global'][:, 251:253]).round().long().clamp(0, 32)
            global_token = global_token + self.active_blind(blind_ids[:, 0]) + self.upcoming_boss(blind_ids[:, 1])
        meta = obs.get('meta')
        if meta is None:
            phase = kind.new_full((len(ent),), self.tactical_phase)
        else:
            phase = meta[:, 0].long().clamp(0, 7)
            global_token = global_token + self.phase(phase) + self.stake(meta[:, 1].long().clamp(0, 8)) + self.deck(meta[:, 2].long().clamp(0, 15))
        allowed = torch.cat((torch.ones_like(kind[:, :1], dtype=torch.bool), kind != 0), dim=1)
        x = torch.cat((global_token[:, None], entity), dim=1)
        # With `recompute` (set by PPO while it learns, config recompute_activations) a block keeps
        # no intermediate results for the backward pass and runs its forward again there: the same
        # operations, so the same gradients, with a fraction of the memory.
        recompute = getattr(self, 'recompute', False) and torch.is_grad_enabled()
        for block in self.blocks:
            if recompute:
                x = torch.utils.checkpoint.checkpoint(block, x, allowed, use_reentrant=False)
            else:
                x = block(x, allowed)
        x = self.final_norm(x)
        return x, allowed, pos, phase, group, counts

    def outcome_logits(self, obs):
        x, _, _, _, _, _ = self._encode_state(obs)
        return self.win(x[:, 0]).squeeze(-1)

    def _read_hidden(self, hidden, ctx):
        """What the hidden rows add to the state summary `ctx` (zero until training moves it)."""
        if hidden.ndim != 3 or hidden.shape[1] != self.hidden_draws or hidden.shape[2] != HIDDEN_COLS:
            raise ValueError(f'hidden rows must have shape [batch, {self.hidden_draws}, {HIDDEN_COLS}]')
        present = hidden[:, :, 0] > 0
        hidden = torch.where(present[:, :, None], hidden, 0.)
        center = hidden[:, :, 2].long().clamp(0, self.center.num_embeddings - 1)
        token = self.center(center) + self.hidden_order.weight[None]
        for name, col, top in (('rank', 3, 14), ('suit', 4, 4), ('edition', 5, 4), ('seal', 6, 4)):
            token = token + self.card_codes[name](hidden[:, :, col].long().clamp(0, top))
        token = token + hidden[:, :, 7:8].to(token.dtype) * self.hidden_debuff
        x = torch.cat((ctx[:, None], token), dim=1)
        allowed = torch.cat((torch.ones_like(present[:, :1]), present), dim=1)
        for block in self.hidden_blocks:
            x = block(x, allowed)
        return self.hidden_out(self.hidden_norm(x[:, 0]))

    def _privileged_summary(self, obs, dtype):
        """The hidden summary the privileged value heads read, or None when the batch has no rows."""
        parts = []
        hidden = obs.get('hidden') if self.privileged_draw_proj is not None else None
        if hidden is not None:
            if hidden.ndim != 3 or hidden.shape[1] != self.privileged_draws or hidden.shape[2] != HIDDEN_COLS:
                raise ValueError(f'hidden rows must have shape [batch, {self.privileged_draws}, {HIDDEN_COLS}]')
            present = hidden[:, :, 0] > 0
            hidden = torch.where(present[:, :, None], hidden, 0.)
            token = self.center(hidden[:, :, 2].long().clamp(0, self.center.num_embeddings - 1))
            for name, col, top in (('rank', 3, 14), ('suit', 4, 4), ('edition', 5, 4), ('seal', 6, 4)):
                token = token + self.card_codes[name](hidden[:, :, col].long().clamp(0, top))
            token = token + hidden[:, :, 7:8].to(token.dtype) * self.privileged_debuff
            weight = self.privileged_weights[None].to(token.dtype) * present.to(token.dtype)
            pooled = (token * weight[:, :, None]).sum(1) / weight.sum(1, keepdim=True).clamp_min(1e-6)
            parts.append(self.privileged_draw_proj(pooled))
        blind = obs.get('hidden_blind') if self.privileged_blind_in is not None else None
        if blind is not None:
            parts.append(self.privileged_blind_in(blind.to(dtype)))
        if not parts:
            return None
        return self.privileged_norm(sum(parts))

    def state_value(self, obs):
        """The value head on the state encoding alone (what a separate critic computes); a
        critic with a hidden reader adds what the hidden rows say, when the batch has them."""
        x, _, _, phase, _, _ = self._encode_state(obs)
        ctx = x[:, 0]
        if self.hidden_blind_in is not None and obs.get('hidden_blind') is not None:
            ctx = ctx + self.hidden_blind_in(obs['hidden_blind'].to(ctx.dtype))
        if self.hidden_out is not None and obs.get('hidden') is not None:
            ctx = ctx + self._read_hidden(obs['hidden'], ctx)
        hand = phase == self.tactical_phase
        return torch.where(hand, self.value_hand(ctx).squeeze(-1), self.value_macro(ctx).squeeze(-1))

    def display_state_logits(self, obs):
        """The display state head's win logit (no gradient to the shared network)."""
        x, _, _, _, _, _ = self._encode_state(obs)
        return self.display_state(x[:, 0].detach()).squeeze(-1)

    def forward(self, obs, value_dist=False, display=False):
        """Logits, value and win logit; with a separate critic the value is the critic's. With
        ``value_dist`` (a model with categorical value heads) also the value distribution's logits."""
        outputs = self.actor_outputs(obs, value_dist=value_dist, display=display)
        if self.critic is not None:
            outputs = (outputs[0], self.critic.state_value(obs)) + tuple(outputs[2:])
        return outputs

    def actor_outputs(self, obs, value_dist=False, display=False):
        """The shared network's own logits, value and win logit (and with ``value_dist`` the value
        distribution's logits; with ``display`` then the display heads' state logit and per-candidate
        logits, the last two outputs)."""
        if display and self.display_state is None:
            raise ValueError('this model has no display heads')
        if value_dist and not self.value_bins:
            raise ValueError('this model has no categorical value head')
        x, allowed, pos, phase, group, counts = self._encode_state(obs)
        ctx = x[:, 0]
        entities = x[:, 1:] * allowed[:, 1:, None]
        cand = obs['candidates']
        if self.candidate_attention is not None:
            cand = torch.where(obs['mask'].unsqueeze(-1), cand, 0.)
        # All candidates reuse one state encoding. Position and selected-card slots preserve trigger order.
        refs = cand[:, :, 1:7].long()
        count = entities.shape[1]
        offsets = torch.arange(len(entities), device=entities.device)[:, None, None] * count
        safe_refs = refs.clamp(0, count-1)
        valid = (refs >= 0) & (refs < count)
        gathered = entities.flatten(0, 1)[offsets + safe_refs] * valid.unsqueeze(-1)
        selected = (gathered[:, :, 1:] * self.slots).sum(2)
        selected_pos = pos.flatten()[offsets + safe_refs[:, :, 1:]].to(entities.dtype)
        chosen = valid[:, :, 1:]
        n = chosen.sum(-1)
        first = selected_pos[:, :, 0] * chosen[:, :, 0]
        last = selected_pos.gather(-1, (n-1).clamp_min(0).unsqueeze(-1)).squeeze(-1) * (n > 0)
        order = torch.stack((n/5, first/16, last/16), dim=-1)
        attrs = cand[:, :, 7:]
        if self.discard_attrs is not None:
            discard = (cand[:, :, 0].long() == DISCARD)[..., None]
            whatif = cand[:, :, 40:48]
            attrs = torch.cat((attrs[:, :, :33], torch.where(discard, torch.zeros_like(whatif), whatif),
                               attrs[:, :, 41:]), -1)
        action = self.action_type(cand[:, :, 0].long().clamp(0, 31)) + self.action_attrs(attrs)
        if self.discard_attrs is not None:
            action = action + self.discard_attrs(torch.where(discard, whatif, torch.zeros_like(whatif)))
        parts = torch.cat((action, gathered[:, :, 0], selected, order), -1)
        if self.candidate_mlp is not None:
            c = self.candidate_mlp(torch.cat((parts, ctx[:, None].expand(-1, parts.shape[1], -1)), -1))
        else:
            c = self.candidate(parts)
        if self.public_arithmetic is not None:
            from .public_calculators import public_action_arithmetic
            c = c + self.public_arithmetic(public_action_arithmetic(obs))
        if self.candidate_mlp is None:
            c = c + ctx[:, None]
        if self.candidate_attention is not None:
            # One cross-attention pass from candidate queries to public state.
            # Inventory groups have no positions. The global token is always present.
            memory = torch.cat((x, group + self.inventory_counts(counts)), dim=1)
            visible = torch.cat((allowed, counts[:, :, 0] > 0), dim=1)
            attended, _ = self.candidate_attention(c, memory, memory, key_padding_mask=~visible,
                                                   need_weights=False)
            c = c + attended
        c = torch.tanh(c)
        hand = phase == self.tactical_phase
        logits = torch.where(hand[:, None], self.policy_hand(c).squeeze(-1), self.policy_macro(c).squeeze(-1))
        if self.score_prior:
            logits = logits + self.score_prior * cand[:, :, 7] * cand[:, :, 10].clamp(0, 1)
        if self.whatif_prior:
            logits = logits + self.whatif_prior * cand[:, :, 40] * cand[:, :, 41].clamp(-1, 1)
        if self.choice is not None:
            # A feeding choice scores as the plain blind selection of the same state plus this
            # head, shared between the feeding choices of that decision: with zero weights all
            # of them together weigh exp(bias) against the plain selection, however many jokers
            # could be fed, and no other candidate moves. (A greedy policy never feeds at the
            # start; a sampling one does, about one time in nine.)
            select = (cand[:, :, 0].long() == SELECT_BLIND) & obs['mask']
            fed, plain = select & valid[:, :, 0], select & ~valid[:, :, 0]
            base = torch.where(plain, logits, torch.zeros_like(logits)).sum(-1, keepdim=True)
            share = fed.sum(-1, keepdim=True).clamp_min(1).to(logits.dtype).log()
            logits = torch.where(fed, base + self.choice(c).squeeze(-1).to(logits.dtype) - share, logits)
        value = torch.where(hand, self.value_hand(ctx).squeeze(-1), self.value_macro(ctx).squeeze(-1))
        if self.privileged_hand is not None:
            summary = self._privileged_summary(obs, ctx.dtype)
            if summary is not None:
                x = torch.cat((ctx, summary.to(ctx.dtype)), -1)
                value = value + torch.where(hand, self.privileged_hand(x).squeeze(-1),
                                            self.privileged_macro(x).squeeze(-1)).to(value.dtype)
        outputs = (logits.masked_fill(~obs['mask'], -torch.inf), value, self.win(ctx).squeeze(-1))
        if self.value_bins and (value_dist or self.value_from == 'categorical'):
            dist = torch.where(hand[:, None], self.value_dist_hand(ctx), self.value_dist_macro(ctx))
            if self.value_from == 'categorical':
                from .value_dist import expectation
                outputs = (outputs[0], expectation(dist, self.value_support).to(value.dtype), outputs[2])
            if value_dist:
                outputs = outputs + (dist,)
        if display:
            state = self.display_state(ctx.detach()).squeeze(-1)
            action = self.display_action(c.detach()).squeeze(-1).masked_fill(~obs['mask'], -torch.inf)
            outputs = outputs + (state, action)
        return outputs
