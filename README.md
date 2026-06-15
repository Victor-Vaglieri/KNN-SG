# Classificador de Síndromes Genéticas a partir de Embeddings

Este repositório contém um projeto de Machine Learning para desenvolvimento pessoal focado na classificação de síndromes genéticas a partir de embeddings de imagens utilizando o algoritmo K-Nearest Neighbors (KNN). O projeto demonstra o uso de redução de dimensionalidade e avaliação de métricas de distância em dados multidimensionais.

## 1. Visão Geral

O projeto processa os embeddings das imagens, gera uma visualização dos dados e classifica as síndromes, comparando duas métricas de distância: Cosseno e Euclidiana.

### Etapas do Projeto
1. **Processamento de Dados:** Leitura do arquivo `.p` e conversão dos dados para uma tabela (Pandas DataFrame).
2. **Visualização:** Uso do t-SNE para reduzir as dimensões dos embeddings para 2D e visualizar os grupos de imagens.
3. **Classificação:** Uso do KNN com validação cruzada (10-fold Stratified) para classificar as síndromes.
4. **Métricas:** Cálculo da Acurácia Top-5, F1-Score e geração da Curva ROC média.

## 2. Resultados

Abaixo estão os resultados obtidos pelo classificador, comparando o desempenho das métricas do Cosseno e Euclidiana.

### 2.1 Métricas do Modelo

| Métrica de Distância | Melhor K | Acurácia Top-5 | F1-Score | AUC (Média) |
| :--- | :--- | :--- | :--- | :--- |
| **Cosseno (Cosine)** | 7 | 96.68% | 80.15% | 95.31% |
| **Euclidiana** | 15 | 96.77% | 75.74% | 95.01% |

*O modelo usando a distância do Cosseno atingiu um F1-Score maior e precisou de um K menor em comparação com a distância Euclidiana.*

### 2.2 Curva ROC

![Curva ROC Media](./outputs/curvas_roc.png)

*O gráfico mostra a Curva ROC para ambas as métricas, com a AUC acima de 95%.*

### 2.3 Visualização com t-SNE

![t-SNE por Sindrome](./outputs/visualizacao_tsne.png)

*Gráfico de dispersão 2D das imagens, agrupadas por cor de acordo com a síndrome.*

## 3. Tecnologias Utilizadas

*   **Linguagem:** Python
*   **Manipulação de Dados:** Pandas, Numpy
*   **Machine Learning:** Scikit-Learn
*   **Visualização:** Matplotlib, Seaborn

## 4. Estrutura dos Arquivos

```text
apollo/
├── src/
│   └── main.py                 # Código principal
├── data/
│   └── mini_gm_public_v0.1.p   # Dataset original
├── outputs/
│   ├── visualizacao_tsne.png   # Imagem gerada pelo t-SNE
│   ├── curvas_roc.png          # Imagem gerada das Curvas ROC
│   └── tabela_resultados.csv   # Planilha com os resultados finais
├── docs/                       # Documentações em PDF e Word
├── requirements.txt            # Dependências necessárias
├── .gitignore                  # Arquivos ignorados pelo Git
└── README.md                   # Documentação do projeto
```

## 5. Como Executar

1.  **Instale as dependências:**
    ```bash
    python -m pip install -r requirements.txt
    ```

2.  **Rode o código:** 
    ```bash
    python src/main.py
    ```

3.  **Verifique os resultados:**
    O código irá salvar/atualizar os arquivos `tabela_resultados.csv`, `visualizacao_tsne.png` e `curvas_roc.png` na pasta `outputs/`.
