import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
import pickle
from data_prep import prepare_all, LABELS_PT


def plot_confusion_matrix(y_true, y_pred, class_names):
    """ Plota a matriz de confusão normalizada """
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.Blues
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=1)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)

    # Valores dentro das células
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.2f}",
                    ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_title("Matriz de confusão (normalizada)", fontsize=13, pad=15)
    ax.set_ylabel("Emoção real", fontsize=12)
    ax.set_xlabel("Emoção prevista", fontsize=12)

    plt.tight_layout()
    plt.savefig("graphs/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()


def evaluate():
    # Carrega modelo e tokenizador
    model = tf.keras.models.load_model("datasets/best_model.keras")

    with open("datasets/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    # Dados de teste
    (X_train, y_train, X_val, y_val,
     X_test, y_test, tokenizer) = prepare_all()

    # Predições
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    # Nomes das classes em PT
    class_names = [LABELS_PT[i] for i in range(6)]

    # Matriz de confusão
    plot_confusion_matrix(y_test, y_pred, class_names)


if __name__ == "__main__":
    evaluate()
