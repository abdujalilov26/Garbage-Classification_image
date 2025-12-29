import torch
from fastapi import FastAPI, HTTPException, UploadFile, File
import uvicorn
import io
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pydantic import BaseModel


classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(6)
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 10 * 10, 512),
            nn.ReLU(),
            nn.Linear(512, 6),
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('Garbage Classification (1).pth', map_location=device))
model.to(device)
model.eval()


transform_data = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.Grayscale(),
    transforms.ToTensor(),
])


garbage_app = FastAPI()


@garbage_app.post('/predict/')
async def check_image(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='File not found')

        img = Image.open(io.BytesIO(data))
        img_tensor = transform_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_tensor)
            result = pred.argmax(dim=1).item()
        return {'class': classes[result]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    uvicorn.run(garbage_app, host='127.0.0.1', port=8081)