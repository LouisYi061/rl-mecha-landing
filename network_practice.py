import torch
from torch import nn
torch.manual_seed(42)

network = nn.Sequential(
    nn.Linear(4,24),
    nn.ReLU(),
    nn.Linear(24,4)
)
state = torch.tensor([2.0,10.0,0.5,1.0])

output = network(state)
action = torch.argmax(output).item()

prediction = network(x)
loss = loss_fn(prediction,y)
optimizer.zero_grad()

