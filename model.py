import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from data_prep import prepare_all, MAX_WORDS, MAX_LEN

# Configurações
EMBEDDING_DIM = 64
DENSE_UNITS = 64
DROPOUT_RATE = 0.3
EPOCHS = 10
BATCH_SIZE = 64
NUM_CLASSES = 6


def build_model():
    model = models.Sequential([
        layers.Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM,
                         input_length=MAX_LEN, name="embedding"),
        layers.GlobalAveragePooling1D(name="pooling"),
        layers.Dropout(DROPOUT_RATE, name="dropout"),
        layers.Dense(DENSE_UNITS, activation="relu", name="hidden"),
        layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    """ Gera e salva as curvas de treino/validação """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Acurácia
    ax1.plot(history.history["accuracy"], label="treino", color="#4C72B0", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="validação", color="#DD8452", linewidth=2)
    ax1.set_title("Acurácia por época")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Acurácia")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"], label="treino", color="#4C72B0", linewidth=2)
    ax2.plot(history.history["val_loss"], label="validação", color="#DD8452", linewidth=2)
    ax2.set_title("Loss por época")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("graphs/training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()


def train():
    # Dados
    (X_train, y_train, X_val, y_val,
     X_test, y_test, tokenizer) = prepare_all()

    # Criação do Modelo
    model = build_model()
    model.summary()

    # Épocas
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        "datasets/best_model.keras", monitor="val_accuracy",
        save_best_only=True, verbose=1
    )
    # Treino
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, checkpoint],
        verbose=1,
    )
    # Curvas
    plot_history(history)

    return model, history


if __name__ == "__main__":
    train()
