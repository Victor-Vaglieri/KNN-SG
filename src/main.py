import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# para deixar o texto melhor dos plots
# plt.rcParams.update({
#     'font.size': 18+4, 
#     'axes.titlesize': 24+4, 
#     'axes.labelsize': 20+4, 
#     'legend.fontsize': 16+4,
#     'xtick.labelsize': 16+4,
#     'ytick.labelsize': 16+4
# })
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc, f1_score
from sklearn.preprocessing import label_binarize

# usado a fonte para entender o Pickle: https://www.datacamp.com/pt/tutorial/pickle-python-tutorial 
def processar_dados(caminho_arquivo):
    # Desafio: nunca tinha mexido com .p antes, não sabia que era o pickle
    with open(caminho_arquivo, 'rb') as arquivo:
        dados = pickle.load(arquivo)
    
    registros = []
    
    for id_sindrome, sujeitos in dados.items():
        for id_sujeito, imagens in sujeitos.items():
            for id_imagem, embedding in imagens.items():
                registro = {
                    'id_sindrome': id_sindrome,
                    'id_sujeito': id_sujeito,
                    'id_imagem': id_imagem,
                    'embedding': np.array(embedding)
                }
                registros.append(registro)
                
    dados_df = pd.DataFrame(registros)
    
    # Decisão: Verificar e remover registros com embeddings nulos para evitar erros nas etapas de visualização e avaliação.
    if dados_df.isnull().values.any():
        dados_df = dados_df.dropna()
        
    print(f"total de imagens: {len(dados_df)}")
    print(f"Número de síndromes: {dados_df['id_sindrome'].nunique()}\n")
    print(dados_df['id_sindrome'].value_counts())
        
    return dados_df

# fonte usada para entender o TSNE: https://ianclemence.medium.com/day-37-advanced-visualization-with-t-sne-1db685dc38ea
def visualizar_dados_tsne(dados_df):
    # Desafio: nunca tinha usado o TSNE antes, então tive que ler para entender como funciona e quais parametros usar, e de como transformar os dados em uma matriz 2D.
    caracteristicas = np.stack(dados_df['embedding'].values)
    rotulos = dados_df['id_sindrome'].values
    
    tsne = TSNE(n_components=2, random_state=42)
    caracteristicas_tsne = tsne.fit_transform(caracteristicas)  
    
    plt.figure(figsize=(20, 15))
    
    # Decisão: Trocado a paleta de 'hsv' para 'tab20' para que as cores das síndromes fiquem mais fáceis de distinguir visualmente.
    sns.scatterplot(
        x=caracteristicas_tsne[:, 0], y=caracteristicas_tsne[:, 1],
        hue=rotulos,
        palette=sns.color_palette("tab20", len(np.unique(rotulos)))
    )
    plt.legend(title='Síndromes', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title("t-SNE por Sindrome")
    
    plt.xlabel("Dimensão 1")
    plt.ylabel("Dimensão 2")
    
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    caminho_saida = os.path.join('outputs', 'visualizacao_tsne.png')
    plt.savefig(caminho_saida, dpi=300)
    plt.close()

# para aprender a usar o KNeighborsClassifier : https://medium.com/@sahin.samia/demystifying-k-neighbors-classifier-knn-theory-and-python-implementation-from-scratch-f5e76d6f2d48
# para entender o processo de validação cruzada: https://medium.com/@RobuRishabh/knn-k-nearest-neighbour-5ae18ae8e274
def fazer_KNN(metrica, caracteristicas, rotulos, rotulos_binarios, classes_unicas, numero_classes, validacao, intervalo_k):
    melhor_k = 1
    melhor_f1 = 0
    
    for k in intervalo_k:
        pontuacoes_f1 = []
        
        for indice_treino, indice_val in validacao.split(caracteristicas, rotulos):
            x_treino, x_val = caracteristicas[indice_treino], caracteristicas[indice_val]
            y_treino, y_val = rotulos[indice_treino], rotulos[indice_val]
            
            knn = KNeighborsClassifier(n_neighbors=k, metric=metrica)
            knn.fit(x_treino, y_treino)
            y_predito = knn.predict(x_val)
            
            # Decisão: Usado 'average=weighted' porque os dados tem varias classes e pode ser desbalanceado
            pontuacoes_f1.append(f1_score(y_val, y_predito, average='weighted'))
            
        media_f1 = np.mean(pontuacoes_f1)
        if media_f1 > melhor_f1:
            melhor_f1 = media_f1
            melhor_k = k
    
    # ---
    
    lista_gabarito = []
    lista_previsoes_modelo = []
    lista_probabilidades = []
    lista_gabarito_binario = []
    
    for indice_treino, indice_val in validacao.split(caracteristicas, rotulos):
        x_treino, x_val = caracteristicas[indice_treino], caracteristicas[indice_val]
        y_treino, y_val = rotulos[indice_treino], rotulos[indice_val]
        y_val_bin_fold = rotulos_binarios[indice_val]
        
        knn = KNeighborsClassifier(n_neighbors=melhor_k, metric=metrica)
        knn.fit(x_treino, y_treino)
        
        y_predito = knn.predict(x_val)
        y_pontuacao = knn.predict_proba(x_val)
        
        lista_gabarito.extend(y_val)
        lista_previsoes_modelo.extend(y_predito)
        lista_probabilidades.extend(y_pontuacao)
        lista_gabarito_binario.extend(y_val_bin_fold)
        
    lista_gabarito = np.array(lista_gabarito)
    lista_previsoes_modelo = np.array(lista_previsoes_modelo)
    lista_probabilidades = np.array(lista_probabilidades)
    lista_gabarito_binario = np.array(lista_gabarito_binario)
    
    f1_geral = f1_score(lista_gabarito, lista_previsoes_modelo, average='weighted')
    
    k_top = min(5, numero_classes)
    previsoes_top_k = np.argsort(lista_probabilidades, axis=1)[:, -k_top:]
    
    indices_y_val = np.array([np.where(classes_unicas == rotulo)[0][0] for rotulo in lista_gabarito])
    corretos_top_k = np.any(previsoes_top_k == indices_y_val[:, np.newaxis], axis=1)
    acuracia_top_k = np.mean(corretos_top_k)
    
    # Desafio: Calcular a Curva ROC e a AUC com média Macro
    # fonte usadas: https://mariofilho.com/guia-completo-sobre-roc-auc-em-machine-learning/
    # https://medium.com/@jangdaehan1/a-comprehensive-exploration-of-auc-score-in-supervised-learning-classification-techniques-567f716812e8
    
    taxa_FP = dict()
    taxa_VP = dict()
    auc_roc = dict()
    
    for i in range(numero_classes):
        taxa_FP[i], taxa_VP[i], _ = roc_curve(lista_gabarito_binario[:, i], lista_probabilidades[:, i])
        auc_roc[i] = auc(taxa_FP[i], taxa_VP[i])
        
    todas_taxas_FP = np.unique(np.concatenate([taxa_FP[i] for i in range(numero_classes)]))
    media_taxas_VP = np.zeros_like(todas_taxas_FP)
    for i in range(numero_classes):
        media_taxas_VP += np.interp(todas_taxas_FP, taxa_FP[i], taxa_VP[i])
        
    media_taxas_VP /= numero_classes
    
    taxa_FP["macro"] = todas_taxas_FP
    taxa_VP["macro"] = media_taxas_VP
    auc_roc["macro"] = auc(taxa_FP["macro"], taxa_VP["macro"])
    
    return {
        'melhor_k': melhor_k,
        'f1_score': f1_geral,
        'acuracia_top_k': acuracia_top_k,
        'auc_roc_macro': auc_roc["macro"],
        'tfp_macro': taxa_FP["macro"],
        'tvp_macro': taxa_VP["macro"]
    }

def avaliar_KNN(dados_df):
    # Desafio: transformar os dados do DataFrame em um formato adequado para o KNN ja que precisa de uma matriz 2D.
    caracteristicas = np.stack(dados_df['embedding'].values)
    rotulos = dados_df['id_sindrome'].values
    
    classes_unicas = np.unique(rotulos)
    rotulos_binarios = label_binarize(rotulos, classes=classes_unicas)
    numero_classes = rotulos_binarios.shape[1]
    
    intervalo_k = range(1, 16)
    
    validacao = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    resultados = {}
    
    resultados['cosine'] = fazer_KNN('cosine', caracteristicas, rotulos, rotulos_binarios, classes_unicas, numero_classes, validacao, intervalo_k)
    resultados['euclidean'] = fazer_KNN('euclidean', caracteristicas, rotulos, rotulos_binarios, classes_unicas, numero_classes, validacao, intervalo_k)
    
    return resultados

def gerar_saida(resultados):
    plt.figure(figsize=(20, 15))
    
    for metrica in resultados:
        plt.plot(
            resultados[metrica]['tfp_macro'], 
            resultados[metrica]['tvp_macro'],
            lw=4, 
            label=f"{metrica.capitalize()} (AUC = {resultados[metrica]['auc_roc_macro']:.3f})"
        )
        
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taxa de FP')
    plt.ylabel('Taxa de VP')
    plt.title('Curva ROC Media')
    plt.legend(loc="lower right")
    
    os.makedirs('outputs', exist_ok=True)
    caminho_roc = os.path.join('outputs', 'curvas_roc.png')
    plt.savefig(caminho_roc, dpi=300)
    plt.close()
    
    dados_tabela = []
    for metrica, res in resultados.items():
        dados_tabela.append({
            'Metrica Distancia': metrica.capitalize(),
            'Melhor K': res['melhor_k'],
            'Acuracia Top-K': round(res['acuracia_top_k'], 4),
            'F1-Score': round(res['f1_score'], 4),
            'AUC': round(res['auc_roc_macro'], 4)
        })
        
    tabela_df = pd.DataFrame(dados_tabela)
    caminho_csv = os.path.join('outputs', 'tabela_resultados.csv')
    tabela_df.to_csv(caminho_csv, index=False)

def main():
    arquivo_dados = 'data/mini_gm_public_v0.1.p'
    
    dados_df = processar_dados(arquivo_dados)
    visualizar_dados_tsne(dados_df)
    resultados = avaliar_KNN(dados_df)
    gerar_saida(resultados)

if __name__ == "__main__":
    main()
