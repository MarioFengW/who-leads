"""One fixed protocol per rollout. Index decoding never has access to the raw peer."""
import random
import torch

BITS = (1,2,4,8)
WINDOW = 3


def compress(packet, book):
    scale, centers = book
    index = ((packet[:,None,:]-centers)/scale).square().sum(-1).argmin(-1)
    return centers[index],index


class Channel:
    def __init__(self, mode, scene, books=None):
        self.mode = mode
        self.books = books
        self.step = 0
        self.starts = [None,None]
        self.received = [0,0]
        self.bits = [0,0]
        self.closed = [False,False]
        if mode.endswith('random'):
            rng = random.Random(scene+9017)
            self.starts = [rng.randint(0,max(0,b['length']-WINDOW)) for b in books]

    def receive(self,i,own,peer):
        m = self.mode
        level = 2
        if m in ('self','state','full'):
            level = ('self','state','full').index(m)
        elif m in ('0to1','1to0'):
            level = 2 if i==int(m[-1]) else 0
        elif m.startswith(('only_','mute_')):
            event = m.split('_')[1]
            grip = own[0,7].item()
            self.closed[i] |= grip < 0
            hit = {'closing':grip < .75, 'closed':self.closed[i],
                   'release':self.closed[i] and grip > .1, 'random':False}[event]
            if hit and self.starts[i] is None:
                self.starts[i] = self.step
            start = self.starts[i]
            inside = start is not None and start <= self.step < start+WINDOW
            level = 2 if inside == m.startswith('only_') else 0
        elif m.startswith('bits') and int(m[4:]) in BITS:
            peer,_ = compress(peer,self.books[1-i][int(m[4:])])
        else:
            raise ValueError(m)
        self.received[i] += int(level>0)
        self.bits[i] += int(m[4:]) if m.startswith('bits') else (0,9*32,22*32)[level]
        if i==1:
            self.step += 1
        return level,peer

    def stats(self):
        return dict(mode=self.mode,steps=self.step,starts=self.starts,
                    received=self.received,bits_received=self.bits)
