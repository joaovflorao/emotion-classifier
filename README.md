# Classificador de Emoções em Texto
**Projeto de Inteligência Artificial e Deep Learning**

Rede neural que classifica frases em 6 emoções: tristeza, alegria, amor, raiva, medo e surpresa.  
Treinada utilizando o dataset `dair-ai/emotion` (16.000 exemplos).

A aplicação também disponibiliza uma API REST desenvolvida com o FastAPI 
para integração do classificador de emoções com outros sistemas.

## Dataset

- **Nome:** `dair-ai/emotion`
- **Tamanho:** 20.000 frases em inglês
- **Split:** 16k treino / 2k validação / 2k teste
- **Classes:** sadness, joy, love, anger, fear, surprise

Este dataset pertence ao trabalho:

> Saravia et al. (2018) - *CARER: Contextualized Affect Representations for Emotion Recognition.*

Disponível em: 
[Dataset](https://huggingface.co/datasets/dair-ai/emotion),
[Artigo](https://aclanthology.org/D18-1404.pdf).

## Citação

```bibtex
@inproceedings{saravia-etal-2018-carer,
    title = "{CARER}: Contextualized Affect Representations for Emotion Recognition",
    author = "Saravia, Elvis and
      Liu, Hsien-Chi Toby and
      Huang, Yen-Hao and
      Wu, Junlin and
      Chen, Yi-Shin",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing",
    year = "2018",
    publisher = "Association for Computational Linguistics",
    doi = "10.18653/v1/D18-1404"
}
```

---

## Estrutura do projeto

```
emotion-classifier/
├── datasets/        # Dataset e tokenizer
├── graphs/          # Gráficos das curvas de treinamento e matriz de confusão
├── i18n/            # Modelo de identificação do idioma da frase 
├── api.py           # API para expor o modelo
├── baseline.py      # Comparação com regressão logística
├── data_prep.py     # Carregamento e tokenização do dataset
├── evaluate.py      # Métricas e matriz de confusão
├── model.py         # Arquitetura, treino e curvas de aprendizado
├── requirements.txt # Bibliotecas necessárias
├── translation.py   # Pacotes de tradução
└── test.py          # Teste de chamada na API
```

## Arquitetura da rede

```
Embedding(10000, 64) → GlobalAveragePooling1D → Dropout(0.3) → Dense(64, relu) → Dense(6, softmax)
```
**Embedding:** Transforma cada palavra em uma representação numérica.  
**GlobalAveragePooling1D:** Resume a frase em um único vetor.  
**Dropout:** Ajuda a reduzir overfitting durante o treinamento.  
**Dense (ReLU):** Aprende padrões e relações entre as palavras.  
**Dense (Softmax):** Retorna a probabilidade para cada emoção.

## Execução passo a passo:
### 1. Ambiente virtual (venv)
```bash
python3 -m venv .venv       # Cria a virtual env (necessário somente na primeira execução)
source .venv/bin/activate   # Ativa o virtual env
```


### 2. Instalando dependências
```bash
pip install -r requirements.txt
```

### 3. Baixa o dataset, treina a rede e salva o melhor modelo
```bash
python3 model.py
```
- Baixa o dataset automaticamente
- Treina a rede por até 10 épocas (early stopping)
- Salva o melhor modelo em `datasets/best_model.keras`
- Gera o gráfico `graphs/training_curves.png`

### 4. Avaliação do modelo (matriz de confusão)
```bash
python3 evaluate.py
```
Gera `graphs/confusion_matrix.png`.

### 5. Comparação
```bash
python3 baseline.py
```
Treina uma regressão logística e compara com a rede neural. Gera `graphs/comparison.png`.

### 6. Identificação de idioma e tradução
#### 6.1 Identificação de idioma
Este projeto utiliza o modelo `lid.176.bin` para identificação automática do idioma das frases.

Por conta do limite de tamanho de arquivos do GitHub, esse modelo não é armazenado no repositório 
e deve ser baixado manualmente antes da execução da aplicação. Baixe o arquivo lid.176.bin em: 
https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

Após o download, mova o arquivo para o diretório `i18n/`.

**OBS:** A instalação deste modelo só é necessária para utilizar a identificação de idioma 
do arquivo de teste da API `test.py`. Se não for utilizar essa funcionalidade, não é necessário baixar o modelo.

#### 6.2 Tradução
O modelo treinado possui apenas frases em inglês, por isso todas as chamadas devem
ser realizadas com com esse padrão (contrato). No script `test.py` quando o idioma da frase é identificado 
como português a mesma é traduzida para inglês antes de fazer a chamada para a API.
Para que isso seja possível, é necessário instalar os pacotes de tradução da biblioteca `argostranslate`.  

Para instalar os pacotes, é necessário executar o arquivo `translation.py`
```bash
python3 translation.py 
```

### 7. Subindo a API
```bash
uvicorn api:app --reload
```

Executar o arquivo `test.py`
```bash
python3 test.py
```
Também é possível utilizar a API em outra aplicação. Ex. de chamada:

```bash
import requests

text = "I am very happy today!" # Ou qualquer outra frase em inglês

api_url = "http://localhost:8000/predict"
response = requests.post(api_url, json={"text": text})
print(response.json())
```