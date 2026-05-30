import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from datasets import load_dataset
from data_prep import prepare_all


def load_raw_texts():
    """ Carrega textos crus para o TF-IDF da regressão logística """
    dataset = load_dataset("dair-ai/emotion", trust_remote_code=True)

    # Lê o dataset ao invés de baixá-lo
    #from datasets import load_from_disk
    #dataset = load_from_disk('emotion_dataset')

    train_texts = dataset["train"]["text"]
    train_labels = dataset["train"]["label"]
    test_texts = dataset["test"]["text"]
    test_labels = dataset["test"]["label"]
    return train_texts, train_labels, test_texts, test_labels


def run_logistic_baseline():
    """ Treina e avalia a regressão logística com TF-IDF """
    train_texts, train_labels, test_texts, test_labels = load_raw_texts()

    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X_train, train_labels)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(test_labels, y_pred)

    return acc


def run_neural_net():
    """ Avalia a rede neural já treinada """
    model = tf.keras.models.load_model("datasets/best_model.keras")

    (X_train, y_train, X_val, y_val,
     X_test, y_test, tokenizer) = prepare_all()

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_test, y_pred)

    return acc


def compare():
    acc_lr = run_logistic_baseline()
    acc_nn = run_neural_net()

    # Gráfico comparativo
    fig, ax = plt.subplots(figsize=(6, 4))
    models = ["Regressão\nLogística", "Rede\nNeural"]
    accs = [acc_lr * 100, acc_nn * 100]
    colors = ["#DD8452", "#4C72B0"]

    bars = ax.bar(models, accs, color=colors, width=0.4, zorder=3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Acurácia (%)")
    ax.set_title("Comparação: Baseline vs Rede Neural")
    ax.grid(axis="y", alpha=0.3, zorder=0)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{acc:.1f}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig("graphs/comparison.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    compare()
