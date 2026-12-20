"""키포인트 전처리 (실험용). motion: (T, 33, 3), 좌표계는 교수님 p1 과 같음 (world landmarks, y 위가 +).

mirror(motion)        : 좌우 반전. x 부호를 뒤집고 왼쪽/오른쪽 관절 번호를 바꾼다.
                        라벨 규칙 "좌우가 반대인 자세는 같은 클래스" 에 맞추는 증강용.
yaw_normalize(motion) : 몸 방향 정규화. 프레임마다 골반 벡터(왼엉덩이-오른엉덩이)를 수평면(x,z)에서 +x 축에
                        맞게 y 축 기준으로 회전한다. 카메라가 정면/측면/대각 어디에 있든 같은 방향을 보게 하려는 것.
"""
import numpy as np

# BlazePose 좌/우 쌍
_LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
             (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
_MIRROR_IDX = np.arange(33)
for _l, _r in _LR_PAIRS:
    _MIRROR_IDX[_l], _MIRROR_IDX[_r] = _r, _l

L_HIP, R_HIP = 23, 24


def mirror(motion):
    out = motion[:, _MIRROR_IDX, :].copy()
    out[:, :, 0] *= -1
    return out


def yaw_normalize(motion):
    hip = motion[:, L_HIP, :] - motion[:, R_HIP, :]          # (T, 3)
    angle = np.arctan2(hip[:, 2], hip[:, 0])                  # 수평면에서 골반 벡터 각도
    c, s = np.cos(-angle), np.sin(-angle)                     # 각도를 0 으로 만드는 회전
    x, y, z = motion[:, :, 0], motion[:, :, 1], motion[:, :, 2]
    c, s = c[:, None], s[:, None]
    out = np.empty_like(motion)
    out[:, :, 0] = c * x - s * z
    out[:, :, 1] = y
    out[:, :, 2] = s * x + c * z
    return out


TRANSFORMS = {"none": lambda m: m, "yaw": yaw_normalize}
