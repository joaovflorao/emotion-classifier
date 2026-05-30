import requests


API_URL = "http://localhost:8000/predict-emotion"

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
    print("Digite uma frase em inglês.\n")

    try:
        while True:
            input_text = input("Frase: ")
            if not input_text:
                continue

            result = get_emotion_predict(input_text.strip())
            if result:
                show_result(result)
            print()
    except KeyboardInterrupt:
        print("\nExecução encerrada.")


if __name__ == "__main__":
    main()
