"""二维着陆环境。高度向上为正，下降速度向下为正。"""

# 状态的顺序是 (横向位置, 高度, 横向速度, 下降速度)。
START = (-2, 4, 0, 2)
MAX_STEPS = 30
ACTION_NAMES = ("关推进器", "向上推", "向左上推", "向右上推")

# 每个动作产生的 (横向速度变化, 下降速度变化)，已计入重力。
# 斜推时，竖直推力恰好抵消重力，下降速度保持原值。
ACCELERATION = ((0, 1), (0, -1), (-1, 0), (1, 0))


def step(state, action):
    x, height, vx, fall_speed = state
    ax, change_in_fall_speed = ACCELERATION[action]
    vx += ax
    fall_speed += change_in_fall_speed
    x += vx
    height = max(0, height - fall_speed)
    return x, height, vx, fall_speed


def landing_result(state):
    x, height, vx, fall_speed = state
    if height > 0:
        return "飞行中"
    if abs(x) > 1:
        return "落在平台外"
    if abs(vx) > 1 or fall_speed > 1:
        return "触地过快"
    return "软着陆"
