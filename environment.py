"""二维着陆环境。高度向上为正，竖直速度向下为正。"""

# 状态：(横向位置, 高度, 横向速度, 下降速度)
START = (-2, 4, 0, 2)
MAX_STEPS = 30

ACTION_NAMES = (
    "关推进器",
    "向上推",
    "向左上推",
    "向右上推"
)

# 每个动作产生的 (ax, ay)，已计入重力
# 斜推时，竖直推力恰好抵消重力
ACCELERATION = (
    (0, 1),
    (0, -1),
    (-1, 0),
    (1, 0)
)


# 根据当前状态和动作计算下一状态
def step(state, action):
    x, height, vx, vy = state
    ax, ay = ACCELERATION[action]

    # 更新速度
    vx += ax
    vy += ay

    # 更新位置
    x += vx
    height = max(0, height - vy)

    return x, height, vx, vy


# 判断着陆结果
def landing_result(state):
    x, height, vx, vy = state

    if height > 0:
        return "飞行中"

    if abs(x) > 1:
        return "落在平台外"

    if abs(vx) > 1 or vy > 1:
        return "触地过快"

    return "软着陆"