from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
from torchvision import models, transforms
import json
import urllib.request
import io

app = Flask(__name__)
CORS(app)

# ImageNet labels download
url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
with urllib.request.urlopen(url) as f:
    labels = json.load(f)

# Model load
model = models.mobilenet_v2(pretrained=True)
model.eval()

# Food calories database
food_calories = {
    "apple": {"calories": 52, "protein": 0.3, "carbs": 14, "fat": 0.2},
    "banana": {"calories": 89, "protein": 1.1, "carbs": 23, "fat": 0.3},
    "rice": {"calories": 130, "protein": 2.7, "carbs": 28, "fat": 0.3},
    "egg": {"calories": 155, "protein": 13, "carbs": 1.1, "fat": 11},
    "chicken": {"calories": 239, "protein": 27, "carbs": 0, "fat": 14},
    "pizza": {"calories": 266, "protein": 11, "carbs": 33, "fat": 10},
    "burger": {"calories": 295, "protein": 17, "carbs": 24, "fat": 14},
}

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

@app.route('/detect', methods=['POST'])
def detect_food():
    if 'image' not in request.files:
        return jsonify({"error": "No image!"})
    
    file = request.files['image']
    img = Image.open(file.stream).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(tensor)
    
    _, predicted = torch.max(output, 1)
    label = labels[predicted.item()].lower()
    
    # Match with our database
    matched = "egg"  # default
    for food in food_calories:
        if food in label:
            matched = food
            break
    
    result = food_calories[matched]
    return jsonify({
        "food": matched,
        "detected_label": label,
        "calories": result["calories"],
        "protein": result["protein"],
        "carbs": result["carbs"],
        "fat": result["fat"]
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)