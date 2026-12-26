"""Export just the EMA weights of our locally trained checkpoints for meow2."""
from pathlib import Path
import sys
import torch
import dill
import zipfile

src, dst = map(Path,sys.argv[1:])
data = torch.load(src, map_location="cpu", pickle_module=dill)
assert data["cfg"].training.use_ema and data["cfg"].training.seed == 200
weights = data["state_dicts"]["ema_model"]
data["state_dicts"] = {"ema_model": weights}
data["pickles"] = {}
dst.parent.mkdir(exist_ok=True, parents=True)
temp = dst.with_suffix(".tmp")
torch.save(data, temp, pickle_module=dill)
with zipfile.ZipFile(temp) as archive:
    assert archive.testzip() is None
loaded = torch.load(temp, map_location='cpu', pickle_module=dill)['state_dicts']['ema_model']
assert loaded.keys()==weights.keys() and all(torch.equal(v, loaded[k]) for k,v in weights.items())
temp.replace(dst)
