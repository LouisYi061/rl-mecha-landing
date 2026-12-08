"""Interactive replay of a greedy policy. Start animates live inference; Reset rewinds."""
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider

from robustness import ACTIONS, MODELS, WINDS, checkpoint, flight, load_agent


class WindDemo:
    def __init__(self, position=(3, 3), seed=42):
        self.position = position
        self.seed = seed
        self.fig = plt.figure(figsize=(10, 6))
        self.ax = self.fig.add_axes([.08, .23, .55, .67])
        self.model = RadioButtons(self.fig.add_axes([.70, .70, .27, .2]), MODELS, active=2)
        self.wind = RadioButtons(self.fig.add_axes([.70, .40, .27, .26]), list(WINDS))
        self.vx = Slider(self.fig.add_axes([.15, .10, .37, .03]), "Initial vx", -2, 2,
                         valinit=0, valstep=1, valfmt="%d")
        self.status = self.fig.text(.68, .33, "", va="top", fontsize=9)
        self.start_button = Button(self.fig.add_axes([.12, .015, .15, .055]), "Start")
        self.reset_button = Button(self.fig.add_axes([.32, .015, .15, .055]), "Reset")
        self.timer = self.fig.canvas.new_timer(interval=450)
        self.timer.add_callback(self.next_tick)
        self.model.on_clicked(self.reset)
        self.wind.on_clicked(self.reset)
        self.vx.on_changed(self.reset)
        self.start_button.on_clicked(self.start)
        self.reset_button.on_clicked(self.reset)
        self.reset()

    def reset(self, event=None):
        self.timer.stop()
        self.stream = None
        self.ax.clear()
        self.ax.set(xlim=(-12, 12), ylim=(-.7, 12), xlabel="Position X", ylabel="Height",
                    title="Mecha Soft Landing 2D")
        self.ax.grid(alpha=.2)
        self.ax.plot([-1, 1], [0, 0], lw=6, color="#087e76")
        self.xs, self.hs = [self.position[0]], [self.position[1]]
        self.line, = self.ax.plot(self.xs, self.hs, "o-", color="#416584")
        self.show((*self.position, int(self.vx.val), 2), "Ready", 0, 0, "Ready")

    def show(self, state, action, wind, total, result):
        x, h, vx, vy = state
        self.status.set_text(f"Position X: {x}     Height: {h}\nHorizontal velocity: {vx}\n"
                             f"Vertical velocity (down): {vy}\nCurrent action: {action}\n"
                             f"Wind disturbance: {wind:+d}\nTotal reward: {total}\nLanding result: {result}")
        self.fig.canvas.draw_idle()

    def start(self, event=None):
        self.reset()
        model = self.model.value_selected
        seed = 42 if model == "Q-learning" else self.seed
        choose = load_agent(checkpoint(model, seed))
        self.stream = flight(choose, (*self.position, int(self.vx.val), 2), self.wind.value_selected)
        self.timer.start()

    def next_tick(self):
        if self.stream is None:
            return
        tick = next(self.stream)
        x, h, _, _ = tick["next_state"]
        self.xs.append(x)
        self.hs.append(h)
        self.line.set_data(self.xs, self.hs)
        self.ax.set_xlim(min(-12, min(self.xs)-1), max(12, max(self.xs)+1))
        self.show(tick["next_state"], ACTIONS[tick["action"]], tick["wind"], tick["total"], tick["result"])
        if tick["result"] != "In flight":
            self.timer.stop()
            self.stream = None


def run(position, seed):
    demo = WindDemo(position, seed)
    plt.show()
    return demo
