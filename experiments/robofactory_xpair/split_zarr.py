"""Split a RoboFactory per-agent zarr into two halves by episode (demos 0-74 / 75-149).
Usage: python split_zarr.py <src.zarr> <dst_half1.zarr> <dst_half2.zarr>"""
import sys, zarr, numpy as np
src, d1, d2 = sys.argv[1:4]
z = zarr.open(src, 'r'); ends = z['meta/episode_ends'][:]
n = len(ends); h = n // 2
starts = np.concatenate([[0], ends[:-1]])
for dst, (e0, e1) in [(d1, (0, h)), (d2, (h, n))]:
    a, b = starts[e0], ends[e1 - 1]
    out = zarr.group(dst, overwrite=True)
    comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    for k in z['data'].keys():
        arr = z['data'][k]
        out.create_dataset(f'data/{k}', data=arr[a:b], chunks=(100,) + arr.shape[1:], compressor=comp, overwrite=True)
    out.create_dataset('meta/episode_ends', data=ends[e0:e1] - a, dtype='int64', compressor=comp, overwrite=True)
    print(dst, e1 - e0, 'episodes', b - a, 'frames')
