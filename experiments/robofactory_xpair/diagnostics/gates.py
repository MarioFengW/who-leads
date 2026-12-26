"""Stateful sub-action gates. Replan on the stock six-target schedule."""
MODES = ('base', 'fixed', 'grasp', 'lift', 'both')


class Gate:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.waits = dict(grasp=0, lift=0, fixed=0)
        self.done = set()
        self.leader = set()

    def choose(self, step, dist, width, previous, proposed):
        # Each entry is pass, freeze (hold all commands), open (hold only
        # finger command while approaching), or clamp (hold joints, keep closing).
        move = ['pass', 'pass']
        if self.mode == 'fixed':
            if self.waits['fixed'] < 6 and (self.waits['fixed'] or proposed[0] <= .8):
                self.waits['fixed'] += 1
                move[0] = 'freeze'
            return move
        if self.mode in ('grasp','both') and 'grasp' not in self.done:
            if self.waits['grasp'] or min(proposed) <= .8:
                if max(dist) <= .030 or self.waits['grasp'] >= 48:
                    self.done.add('grasp')
                else:
                    self.waits['grasp'] += 1
                    return ['freeze' if d <= .030 else 'open' for d in dist]
        if self.mode in ('lift','both') and 'lift' not in self.done:
            for i in range(2):
                if width[i] <= .012 and previous[i] <= -.65:
                    self.leader.add(i)
            if len(self.leader) == 2 or self.waits['lift'] >= 48:
                self.done.add('lift')
            elif self.leader:
                self.waits['lift'] += 1
                for i in self.leader:
                    move[i] = 'clamp'
        return move
