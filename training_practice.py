import torch
from torch import nn

torch.manual_seed(42)
network = nn.Linear(1,1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(
    network.parameters(),
    lr = 0.05
)
x = torch.tensor([2.0])
y = torch.tensor([6.0])
for i in range(200):
    prediction = network(x)
    loss = loss_fn(prediction, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(
        "Step:", i,
        "Prediction:", prediction.item(),
        "Loss:", loss.item()
    )
print("Final Weight:", network.weight.item())
print("Final Bias:", network.bias.item())
print("Final Prediction:", network(x).item())