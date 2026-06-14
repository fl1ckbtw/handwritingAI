from flask import Flask, request, jsonify
from flask_cors import CORS
import easyocr
from PIL import Image, ImageFilter, ImageEnhance
import io
import numpy as np

app = Flask(__name__)
CORS(app)

reader = easyocr.Reader(['ru', 'en'], gpu=False)

def preprocess_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes))
    
    # Переводим в оттенки серого
    img = img.convert('L')
    
    # Повышаем контраст
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(2.0)
    
    # Резкость
    img = img.filter(ImageFilter.SHARPEN)
    
    # Обратно в байты
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()

@app.route('/recognize', methods=['POST'])
def recognize():
    if 'image' not in request.files:
        return jsonify({'error': 'Нет файла'}), 400

    img_bytes = request.files['image'].read()
    processed = preprocess_image(img_bytes)
    
    results = reader.readtext(processed)
    
    full_text = '\n'.join([item[1] for item in results])
    details = [
        {'text': item[1], 'confidence': round(item[2] * 100, 1)}
        for item in results
    ]
    
    return jsonify({'text': full_text, 'details': details})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
