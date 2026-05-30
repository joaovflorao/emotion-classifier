import pickle
import numpy as np
import tensorflow as tf
from fastapi import FastAPI
from pydantic import BaseModel
from tensorflow.keras.preprocessing.sequence import pad_sequences
from data_prep import MAX_LEN, LABELS_PT


app = FastAPI()
model = tf.keras.models.load_model("datasets/best_model.keras")
tokenizer = pickle.load(open("datasets/tokenizer.pkl", "rb"))

class Phrase(BaseModel):
    text: str

@app.post("/predict-emotion")
def predict_emotion(phrase: Phrase):
    seq = tokenizer.texts_to_sequences([phrase.text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    probs = model.predict(padded, verbose=0)[0]
    idx = int(np.argmax(probs))
    return {
        "emotion": LABELS_PT[idx],
        "score": float(probs[idx]),
        "distribution": {LABELS_PT[i]: round(float(probs[i]), 4) for i in range(6)},
    }
