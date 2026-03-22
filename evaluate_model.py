import torch
from model import CNNModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNNModel().to(device)
model.load_state_dict(torch.load("glaucoma_cnn_model.pth", map_location=device))
model.eval()