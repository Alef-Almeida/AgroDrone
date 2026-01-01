import cv2
import numpy as np
import pandas as pd

# Caminho da imagem original
image_path = "data/raw/plantacao_1.jpg"

# Ler imagem
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Separar canais
red = image_rgb[:, :, 0].astype(float)
green = image_rgb[:, :, 1].astype(float)
blue = image_rgb[:, :, 2].astype(float)

# Índice ExG
exg = 2 * green - red - blue

# Estatísticas globais
dados = {
    "data_coleta": ["2026-01-01"],
    "media_exg": [np.mean(exg)],
    "desvio_padrao_exg": [np.std(exg)],
    "valor_min_exg": [np.min(exg)],
    "valor_max_exg": [np.max(exg)],
    "percentil_25": [np.percentile(exg, 25)],
    "percentil_50": [np.percentile(exg, 50)],
    "percentil_75": [np.percentile(exg, 75)]
}

# Criar DataFrame
df = pd.DataFrame(dados)

# Salvar CSV
output_csv = "data/tables/metricas_vegetacao.csv"
df.to_csv(output_csv, index=False)

print("Tabela de métricas gerada com sucesso!")
print(df)
