import argparse

from environment import ACTION_NAMES, MAX_STEPS, START, landing_result, step


def show(state):
    x, height, vx, fall_speed = state
    print(f"x={x:2d}  高度={height:2d}  横向速度={vx:2d}  下降速度={fall_speed:2d}")


def choose_action():
    while True:
        key = input("0 关推进器 / 1 向上推 / 2 向左上推 / 3 向右上推 / q 退出 > ").strip()
        if key == "q":
            return None
        if key in ("0", "1", "2", "3"):
            return int(key)
        print("请输入 0、1、2、3 或 q。")


def main():
    parser = argparse.ArgumentParser(description="机甲软着陆 · 终端练习")
    parser.add_argument("--play", action="store_true", help="手动输入每一步动作")
    args = parser.parse_args()
    state = START
    demo_actions = (3, 1, 2)
    print("平台中心 x=0，着陆范围为 -1 到 1。起点：")
    show(state)
    steps = MAX_STEPS if args.play else len(demo_actions)
    for index in range(steps):
        action = choose_action() if args.play else demo_actions[index]
        if action is None:
            return
        state = step(state, action)
        print(f"第 {index + 1} 步：{ACTION_NAMES[action]}")
        show(state)
        result = landing_result(state)
        if result != "飞行中":
            print(result)
            return
    print("超时" if args.play else "示例动作已执行完毕")


if __name__ == "__main__":
    main()
