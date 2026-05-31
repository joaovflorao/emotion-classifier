import requests
import fasttext
from argostranslate import translate


API_URL = "http://localhost:8000/predict-emotion"
detection_model = fasttext.load_model("i18n/lid.176.bin")

installed_languages = translate.get_installed_languages()
lang_pt = next(lang for lang in installed_languages if lang.code == "pt")
lang_en = next(lang for lang in installed_languages if lang.code == "en")
translator = lang_pt.get_translation(lang_en)


def detect_lang(text: str) -> str:
    label, prob = detection_model.predict(text)
    return label[0].replace("__label__", "")


def get_emotion_predict(text: str) -> dict:
    try:
        response = requests.post(API_URL, json={"text": text})
        response.raise_for_status()
        return response.json()
    except Exception as error:
        print(f"Erro na chamada da API: {error}")
        return None


def show_result(result: dict):
    print(f"Retorno da API: {result}")
    print(f"\nEmoção: {result['emotion'].upper()}")
    print(f"Confiança: {result['score']*100:.1f}%")
    print("Distribuição:")
    for emocao, prob in sorted(result['distribution'].items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(prob * 30)
        print(f"  {emocao:<15} {bar:<30} {prob*100:5.1f}%")


def main():
    print("=== Classificador de Emoções ===")
    print("Digite uma frase (pt-br ou en).\n")

    try:
        while True:
            input_text = input("Frase: ").strip()
            if not input_text:
                continue

            if detect_lang(input_text) == "pt":
                input_text = translator.translate(input_text)

            result = get_emotion_predict(input_text)
            if result:
                show_result(result)
            print()
    except KeyboardInterrupt:
        print("\nExecução encerrada.")


if __name__ == "__main__":
    main()
