

import requests
import json
import numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE = 28
MODEL_PATH = "model/best_model.keras"

DEEPSEEK_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEEPSEEK_API_KEY = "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"
HEADERS = {
    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "<YOUR_SITE_URL>",  # Optional
    "X-Title": "<YOUR_SITE_NAME>"  # Optional
}

model = tf.keras.models.load_model(MODEL_PATH)

classes = {
    0: ('akiec', 'Actinic keratoses'),
    1: ('bcc', 'Basal cell carcinoma'),
    2: ('bkl', 'Benign keratosis-like lesions'),
    3: ('df', 'Dermatofibroma'),
    4: ('nv', 'Melanocytic nevi'),
    5: ('vasc', 'Vascular lesions'),
    6: ('mel', 'Melanoma')
}

def preprocess_image(image: Image.Image) -> np.ndarray:
    print(f"Original Image Size: {image.size}")
    image = image.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")
    print(f"Resized Image Size: {image.size}")
    img_array = np.array(image) / 255.0
    return img_array.reshape(1, IMG_SIZE, IMG_SIZE, 3)

def classify_image(image: Image.Image):
    img = preprocess_image(image)
    preds = model.predict(img)[0]
    print(f"Prediction: {preds}")
    idx = int(np.argmax(preds))
    short, full = classes[idx]
    confidence = preds[idx]
    return short, full, confidence

def ask_deepseek(messages: list) -> str:
    """
    messages: list of dicts [{role: str, content: str}, ...] - full conversation history + context
    
    This sends the whole conversation with system + disease context + history to DeepSeek.
    """
    payload = {
        "model": "deepseek/deepseek-r1:free",
        "messages": messages
    }

    response = requests.post(DEEPSEEK_API_URL, headers=HEADERS, data=json.dumps(payload))

    if response.status_code != 200:
        return f"[DeepSeek API error {response.status_code}]: {response.text}"

    try:
        output = response.json()
        return output['choices'][0]['message']['content'].strip()
    except Exception as e:
        return f"[Parse error]: {str(e)}"