"""Fit fixed per-sender vector quantizers on train-split predictions only."""
from pathlib import Path
import sys
import torch
from scipy.cluster.vq import kmeans2
from channel import BITS
from intent import Sender


@torch.no_grad()
def fit(root):
    torch.set_num_threads(2)
    saved = torch.load(root/'intent.pt',map_location='cpu',weights_only=True)
    books = []
    for i,weights in enumerate(saved['senders']):
        d = torch.load(root/f'arm{i}.pt',map_location='cpu',weights_only=True)
        sender = Sender().eval()
        sender.load_state_dict(weights)
        ids = d['hist'][~d['val']]
        assert not d['val'][ids].any()
        frames = ids[:,-1]
        starts = (ids[:,0]==frames).nonzero().flatten()
        lengths = torch.diff(torch.cat([starts,torch.tensor([len(ids)])]))
        book = {'length':int(lengths.median().item()+5)//6}
        x = torch.cat([sender.packet(h,sender(h)) for h in (d['z'][idx] for idx in ids.split(512))])
        scale = x.std(0).clamp_min(.01)
        for b in BITS:
            centers, _ = kmeans2((x/scale).numpy(),2**b,iter=25,minit='++',seed=100+i)
            centers = torch.from_numpy(centers)*scale
            assert centers.shape==(2**b,22) and torch.isfinite(centers).all()
            book[b] = (scale,centers)
            print(i,len(x),book['length'],b,flush=True)
        books.append(book)
    torch.save(books,root/'books.tmp')
    (root/'books.tmp').replace(root/'books.pt')


if __name__=='__main__':
    fit(Path(sys.argv[1]))
