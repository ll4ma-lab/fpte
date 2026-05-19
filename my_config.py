from __future__ import annotations

import numpy as np


ROBOT_BASE_POSE = np.eye(4, dtype=np.float32)
ROBOT_BASE_POSE[2, 3] = 0.6

OBJECT_TABLE_POSE = np.eye(4, dtype=np.float32)
OBJECT_TABLE_POSE[:3, 3] = np.array([-(0.45 + 0.3), 0.0, 0.14 / 2.0], dtype=np.float32)
OBJECT_TABLE_DIM = np.array([0.6, 1.2, 0.14], dtype=np.float32)

WORKSPACE_POSE = np.eye(4, dtype=np.float32)
WORKSPACE_POSE[:3, 3] = np.array(
    [
        OBJECT_TABLE_POSE[0, 3],
        OBJECT_TABLE_POSE[1, 3],
        OBJECT_TABLE_POSE[2, 3] * 2.0,
    ],
    dtype=np.float32,
)
WORKSPACE_DIM = np.array([0.4, 0.4], dtype=np.float32)

CAMERA_POSE = np.eye(4, dtype=np.float32)
CAMERA_POSE[:3, 3] = np.array([-0.7, 0.8, 0.8], dtype=np.float32)
CAMERA_DIM = np.array([0.1, 0.1, 0.1], dtype=np.float32)

HAND_JOINTS = slice(7, 23)
FLEXION_JOINTS = [1, 2, 3, 5, 6, 7, 9, 10, 11, 14, 15]
