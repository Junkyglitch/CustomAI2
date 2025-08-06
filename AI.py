import torch
import torch.nn as nn 
import torch.nn.functional as F 

class DerivativeActivation(nn.Module):
    def forward(self, x):
        sigmoid_x = torch.sigmoid(x)
        sigmoid_derivative = sigmoid_x * (1 - sigmoid_x) 
        return x * sigmoid_derivative
    
class ODELayer(nn.Module):
    def __init__ (self, size):
        super().__init__()
        self.W = nn.Parameter(torch.randn(size, size))

    def forward(self, x):
        dy_dt = torch.matmul(x, self.W)
        y_next = x + 0.01 * dy_dt
        return torch.tanh(y_next)
    
class CalculusModel(nn.Module):
    def __init__ (self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.odelayer = ODELayer(input_dim)
        self.derv_activation = DerivativeActivation()
        self.fc_out = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = self.odelayer(x)
        x = self.derv_activation(x)
        return self.fc_out(x)
    
model = CalculusModel(input_dim=16, hidden_dim=16, output_dim=4)
sample_input = torch.randn(5, 16)
output = model(sample_input)
print(output)
