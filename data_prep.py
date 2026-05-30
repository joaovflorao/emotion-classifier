import pickle
import numpy as np
from datasets import load_dataset
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Configurações
MAX_WORDS = 10000   # tamanho do vocabulário
MAX_LEN = 50        # comprimento máximo de cada frase (em tokens)

LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}

LABELS_PT = {
    0: "tristeza",
    1: "alegria",
    2: "amor",
    3: "raiva",
    4: "medo",
    5: "surpresa",
}


def load_data():
    """ Carrega o dataset dair-ai/emotion do Hugging Face """
    dataset = load_dataset("dair-ai/emotion", trust_remote_code=True)

    train_texts = dataset["train"]["text"]
    train_labels = dataset["train"]["label"]
    val_texts = dataset["validation"]["text"]
    val_labels = dataset["validation"]["label"]
    test_texts = dataset["test"]["text"]
    test_labels = dataset["test"]["label"]

    return (
        train_texts, train_labels,
        val_texts,   val_labels,
        test_texts,  test_labels
    )


def build_tokenizer(train_texts):
    """ Cria e treina o tokenizador no conjunto de treino """
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def prepare_sequences(tokenizer, texts, labels):
    """ Converte textos em sequências numéricas padded """
    seqs = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    return padded, np.array(labels)


def prepare_all():
    """ Pipeline completo: carrega, tokeniza e retorna valores de treino e teste """
    (train_texts, train_labels,
     val_texts, val_labels,
     test_texts, test_labels) = load_data()

    tokenizer = build_tokenizer(train_texts)

    X_train, y_train = prepare_sequences(tokenizer, train_texts, train_labels)
    X_val, y_val = prepare_sequences(tokenizer, val_texts,   val_labels)
    X_test, y_test = prepare_sequences(tokenizer, test_texts,  test_labels)

    # Salva o tokenizador para usar depois no predict.py
    with open("datasets/tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        tokenizer
    )


if __name__ == "__main__":
    prepare_all()
