"""Inputs for the original 8-state Lift Barrier policies."""
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(None)
def chain():
    from mani_skill import PACKAGE_ASSET_DIR
    model = ET.parse(str(PACKAGE_ASSET_DIR)+'/robots/panda/panda_v2.urdf')
    links = {j.find('child').get('link'): j for j in model.findall('joint')}
    link = 'panda_hand_tcp'
    joints = []
    while link in links:
        j = links[link]
        origin = j.find('origin')
        def vector(key):
            return np.fromstring(origin.get(key,'0 0 0'),sep=' ') if origin is not None else np.zeros(3)
        assert j.get('type') in ('fixed','revolute')
        axis = None if j.get('type')=='fixed' else np.fromstring(j.find('axis').get('xyz'),sep=' ')
        joints.append((vector('xyz'),Rotation.from_euler('xyz',vector('rpy')).as_matrix(),axis))
        link = j.find('parent').get('link')
    return joints[::-1]


def tcp(q):
    pos, rot, k = np.zeros((len(q),3)), np.eye(3), 0
    for offset, orient, axis in chain():
        pos += rot @ offset
        rot = rot @ orient
        if axis is not None:
            rot = rot @ Rotation.from_rotvec(q[:,k:k+1]*axis).as_matrix()
            k += 1
    assert k==7
    return pos
