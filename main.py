from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

model = joblib.load('model.pki')
scaler = joblib.load('scaler.pki')


avocado_app = FastAPI()

class AvocadoShema(BaseModel):
    firmness: float
    hue: int
    saturation: int
    brightness: int
    color_category: str
    sound_db: int
    weight_g: int
    size_cm3: int


color_category_list = ['dark', 'green', 'purple', 'black']


@avocado_app.post('/predict')
async def predict_avocado(avocado: AvocadoShema):
    data = avocado.model_dump()
    color = data['color_category']

    color_features = [
        1 if color == i else 0 for i in color_category_list
    ]

    final_features = [
        data['firmness'],
        data['hue'],
        data['saturation'],
        data['brightness'],
        data['sound_db'],
        data['weight_g'],
        data['size_cm3'],
    ] + color_features
    scaled_data = scaler.transform([final_features])
    pred = model.predict(scaled_data)[0]

    pred_labels = {
        1: 'hard',
        2: 'pre-conditloned',
        3: 'breaking',
        4: 'firm-ripe',
        5: 'ripe',
    }
    label = pred_labels.get(int(pred), 'unknown')
    return {'Answer': label}



if __name__ == '__main__':
    uvicorn.run(avocado_app,host= '127.0.0.1', port=8001)