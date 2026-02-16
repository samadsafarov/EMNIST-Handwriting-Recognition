from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import tensorflow as tf
import numpy as np
import cv2
import io
from PIL import Image

app = FastAPI()

model = tf.keras.models.load_model('emnist_model_v2.keras')
class_mapping = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnrtq"

# Simvolların adlarını göstərmək üçün lüğət
names_mapping = {
    '0': 'Sıfır', '1': 'Bir', '2': 'İki', '3': 'Üç', '4': 'Dörd',
    '5': 'Beş', '6': 'Altı', '7': 'Yeddi', '8': 'Səkkiz', '9': 'Doqquz',
    'A': 'Böyük A', 'B': 'Böyük B', 'C': 'Böyük C', 'D': 'Böyük D', 'E': 'Böyük E',
    'F': 'Böyük F', 'G': 'Böyük G', 'H': 'Böyük H', 'I': 'Böyük I', 'J': 'Böyük J',
    'K': 'Böyük K', 'L': 'Böyük L', 'M': 'Böyük M', 'N': 'Böyük N', 'O': 'Böyük O',
    'P': 'Böyük P', 'Q': 'Böyük Q', 'R': 'Böyük R', 'S': 'Böyük S', 'T': 'Böyük T',
    'U': 'Böyük U', 'V': 'Böyük V', 'W': 'Böyük W', 'X': 'Böyük X', 'Y': 'Böyük Y', 'Z': 'Böyük Z',
    'a': 'Kiçik a', 'b': 'Kiçik b', 'd': 'Kiçik d', 'e': 'Kiçik e', 'f': 'Kiçik f',
    'g': 'Kiçik g', 'h': 'Kiçik h', 'n': 'Kiçik n', 'r': 'Kiçik r', 't': 'Kiçik t', 'q': 'Kiçik q'
}

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    if image.mode == 'RGBA':
        background = Image.new('RGBA', image.size, (255, 255, 255))
        image = Image.alpha_composite(background, image).convert('L')
    else:
        image = image.convert('L')

    image = image.resize((28, 28))
    img_array = np.array(image)
    img_array = cv2.bitwise_not(img_array)

    cv2.imwrite("check_input.png", img_array)

    img_array = img_array.astype('float32') / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    # Prediction
    prediction = model.predict(img_array)[0]

    # Ən yüksək 3 ehtimalın indeksini tapırıq
    top_3_indices = np.argsort(prediction)[-3:][::-1]

    top_3_results = []
    for i in top_3_indices:
        char = class_mapping[i]
        top_3_results.append({
            "char": char,
            "name": names_mapping.get(char, ""),
            "prob": f"{float(prediction[i]) * 100:.2f}%"
        })

    # Əsas nəticə (Top 1)
    result = top_3_results[0]["char"]
    name = top_3_results[0]["name"]
    confidence = top_3_results[0]["prob"]

    return {
        "result": result,
        "name": name,
        "confidence": confidence,
        "top_3": top_3_results
    }