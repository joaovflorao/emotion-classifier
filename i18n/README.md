### 6. Identificação de idioma
Este projeto utiliza o modelo `lid.176.bin` para identificação automática do idioma das frases.

Por conta do limite de tamanho de arquivos do repositório, esse modelo não é versionado 
e deve ser baixado manualmente antes da execução da aplicação. Baixe o arquivo lid.176.bin em: 
https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

Após o download, mova o arquivo para o diretório `i18n/`.

Estrutura esperada:
```
emotion-classifier/
└──  i18n/
    └──  lid.176.bin   # Modelo de identificação do idioma da frase
``` 

**OBS:** A instalação deste modelo só é necessária para utilizar a identificação de idioma 
do arquivo de teste da API `test.py`. Se não for utilizar essa funcionalidade, não é necessário baixar o modelo.