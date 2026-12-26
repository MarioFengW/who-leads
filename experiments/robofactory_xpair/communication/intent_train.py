"""Fit both supervised senders, then train small receivers on predicted messages only."""
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
from intent import Sender, Receiver, forecast_loss
from intent_cache import policy, LIFT


def fit(root, smoke=False):
    torch.set_num_threads(2)
    torch.manual_seed(100)
    device = 'cuda:0'
    torch.cuda.set_per_process_memory_fraction(.32,0)
    data = [torch.load(root/f'arm{i}.pt', map_location='cpu', weights_only=True) for i in range(2)]
    for key in ('hist','future','val'):
        assert torch.equal(data[0][key],data[1][key])
    train, val = [(data[0]['val']==v).nonzero().flatten() for v in (False, True)]
    assert not data[0]['val'][data[0]['future'][train]].any()
    print('train/validation frames', len(train),len(val))
    senders, packets = [], []
    for i,d in enumerate(data):
        sender = Sender().to(device)
        optimizer = torch.optim.AdamW(sender.parameters(),lr=.001)
        z = d['z'].to(device)
        hist = d['hist'].to(device)
        labels = d['labels'].to(device)
        for k in range(3 if smoke else 2000):
            idx = train[torch.randint(len(train),(256,))].to(device)
            loss = forecast_loss(sender(z[hist[idx]]),labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        sender.eval()
        with torch.no_grad():
            pred = torch.cat([sender(z[h]) for h in hist.split(512)])
            target = labels[val]
            err = ((pred[val,:9]/10-target[:,:9]).reshape(-1,3,3).norm(dim=-1)*1000).mean(0)
            print('arm',i,'validation tool error mm',err.tolist(),'event accuracy',
                  ((pred[val,9:]>0)==target[:,9:].bool()).float().mean(0).tolist())
            packets.append(torch.cat([sender.packet(z[h],p) for h,p in zip(hist.split(512),pred.split(512))]))
        senders.append(sender.cpu().state_dict())
    receivers = []
    for i,d in enumerate(data):
        p = policy(i, device)
        assert p.noise_scheduler.config.prediction_type == 'epsilon'
        receiver = Receiver().to(device)
        optimizer = torch.optim.AdamW(receiver.parameters(),lr=3e-4)
        z = d['z'].to(device)
        a = d['actions'].to(device)
        targets = d['future'].to(device)
        hist = d['hist'].to(device)

        def objective(idx, modes, noise, t):
            h = z[hist[idx]]
            cond = h.flatten(1) if modes is None else receiver(h,packets[i][idx],packets[1-i][idx],modes)
            if LIFT:
                cond = cond.view(len(idx),3,528)[:,:,:520].flatten(1)
            noisy = p.noise_scheduler.add_noise(a[targets[idx]],noise,t)
            return F.mse_loss(p.model(noisy,t,global_cond=cond),noise)

        for k in range(2 if smoke else 3000):
            idx = train[torch.randint(len(train),(24,))].to(device)
            noise = torch.randn(len(idx),8,8,device=device)
            t = torch.randint(100,(len(idx),),device=device)
            modes = torch.randint(3,(len(idx),),device=device)
            loss = objective(idx,modes,noise,t)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(receiver.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if k%250==0:
                print('arm',i,'step',k,'loss',loss.item(),'peak MiB',torch.cuda.max_memory_allocated()//2**20)
        with torch.no_grad():
            total = torch.zeros(4,device=device)
            for idx in val[:24 if smoke else len(val)].split(24):
                idx = idx.to(device)
                noise = torch.randn(len(idx),8,8,device=device)
                t = torch.randint(100,(len(idx),),device=device)
                for j in range(4):
                    mode = None if j==0 else torch.full_like(idx,j-1)
                    total[j] += len(idx)*objective(idx,mode,noise,t)
            print('paired validation MSE Local/self/state/full', (total/(24 if smoke else len(val))).tolist())
        receivers.append(receiver.cpu().state_dict())
        del p,optimizer
        torch.cuda.empty_cache()
    name = 'smoke' if smoke else 'intent'
    torch.save(dict(senders=senders,receivers=receivers),root/(name+'.tmp'))
    (root/(name+'.tmp')).replace(root/(name+'.pt'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    fit(args.root,args.smoke)
