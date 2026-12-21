"""Promote from quality-controlled, deck-balanced validation of one shared policy."""
from .evaluation_utils import DECKS


def _quality_ok(row):
    if row.get('quality_valid') is False:
        return False
    if any(row.get('diagnostics', {}).get('engine_faults_all_lanes', {}).values()):
        return False
    if any(row.get(k, 0) for k in ('censored', 'censored_episodes', 'truncations', 'refusals', 'rebuild_errors')):
        return False
    return not any(k in row and row[k] != row.get('episodes') for k in ('attempts', 'attempted'))

def validation_counts(row, stake):
    """Return natural episode/win counts only for a fully observed validation batch."""
    if row.get('split') != 'validation':
        return 0, 0
    cells = row.get('cells') or [row]
    if not all(_quality_ok(part) for part in [row, *cells]):
        return 0, 0
    chosen = [c for c in cells if c.get('stake') == stake]
    if any(c.get('episodes', 0) <= 0 or not 0 <= c.get('wins', -1) <= c['episodes'] for c in chosen):
        return 0, 0
    return sum(c['episodes'] for c in chosen), sum(c['wins'] for c in chosen)


class Curriculum:
    def __init__(self, stakes, minimum=32, threshold=.55, enabled=True, last_eval=None,
                 required_decks=None, deck_floor=.2):
        self.stakes = sorted(set(int(s) for s in stakes))
        if not self.stakes or not all(1 <= s <= 8 for s in self.stakes):
            raise ValueError('stakes must be integers from 1 through 8')
        self.minimum, self.threshold = int(minimum), float(threshold)
        self.enabled, self.last_eval = enabled, last_eval
        self.required_decks = tuple(dict.fromkeys(required_decks)) if required_decks is not None else None
        self.deck_floor = float(deck_floor)
        if self.minimum < 1 or not 0 <= self.threshold <= 1 or not 0 <= self.deck_floor <= 1:
            raise ValueError('invalid validation sample minimum or win-rate thresholds')
        if self.required_decks is not None and (not self.required_decks or any(d not in DECKS for d in self.required_decks)):
            raise ValueError('required_decks must name standard Balatro decks')

    def assess(self, row):
        """One checkpoint only; missing or censored decks cannot be filled by older weights."""
        result = dict(coverage_complete=False, eligible=False, episodes=0, wins=0,
                      covered_decks=0, required_decks=len(self.required_decks or (None,)),
                      mean_rate=None, min_rate=None, by_deck={}, reason='invalid_validation')
        if not row or row.get('split') != 'validation':
            return result
        cells = row.get('cells') or [row]
        if not all(_quality_ok(part) for part in [row, *cells]):
            result['reason'] = 'censored_validation'
            return result
        top = max(self.stakes)
        chosen = [part for part in cells if part.get('stake') == top]
        if not chosen or any(part.get('episodes', 0) <= 0 or not 0 <= part.get('wins', -1) <= part['episodes'] for part in chosen):
            return result
        if self.required_decks is None:
            n, wins = validation_counts(row, top)
            complete = n >= self.minimum
            rate = wins/n if n else None
            result.update(coverage_complete=complete, episodes=n, wins=wins,
                          covered_decks=int(complete), mean_rate=rate, min_rate=rate,
                          eligible=complete and rate >= self.threshold,
                          reason='ready' if complete else 'insufficient_episodes')
            return result
        by_deck = {}
        for part in chosen:
            deck = part.get('deck')
            if deck in by_deck:
                result['reason'] = 'duplicate_deck_cells'
                return result
            by_deck[deck] = part
        rates = []
        for deck in self.required_decks:
            part = by_deck.get(deck)
            if part is None:
                continue
            n, wins = part['episodes'], part['wins']
            result['episodes'] += n
            result['wins'] += wins
            result['covered_decks'] += int(n >= self.minimum)
            result['by_deck'][deck] = dict(episodes=n, wins=wins, win_rate=wins/n)
            rates.append(wins/n)
        complete = result['covered_decks'] == len(self.required_decks)
        result.update(coverage_complete=complete,
                      mean_rate=sum(rates)/len(rates) if complete else None,
                      min_rate=min(rates) if complete else None,
                      reason='ready' if complete else 'incomplete_deck_coverage')
        if complete:
            result['eligible'] = result['mean_rate'] >= self.threshold and result['min_rate'] >= self.deck_floor
            if not result['eligible']:
                result['reason'] = 'below_win_rate_gate'
        return result

    def observe(self, row):
        if not row or row.get('split') != 'validation' or not row.get('eval_id'):
            return False
        if row['eval_id'] == self.last_eval:
            return False
        self.last_eval = row['eval_id']
        top = max(self.stakes)
        assessment = self.assess(row)
        if self.enabled and top < 8 and assessment['eligible']:
            self.stakes.append(top + 1)
            return True
        return False
