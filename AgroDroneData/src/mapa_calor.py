import cv2
import numpy as np
import matplotlib.pyplot as plt

# Caminho da imagem
image_path = "data/raw/plantacao_2.jpg"

# Ler imagem
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Separar canais
red = image_rgb[:, :, 0].astype(float)
green = image_rgb[:, :, 1].astype(float)
blue = image_rgb[:, :, 2].astype(float)

# Índice de vegetação simples (ExG)
exg = 2 * green - red - blue

# Normalizar o índice (0 a 255)
exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX)
exg_norm = exg_norm.astype(np.uint8)

# Criar mapa de calor
heatmap = cv2.applyColorMap(exg_norm, cv2.COLORMAP_JET)

# Converter para RGB
heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# Mostrar resultados
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Imagem Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(heatmap_rgb)
plt.title("Mapa de Calor - Vegetação")
plt.axis("off")

plt.show()

# Salvar imagem processada
output_path = "data/processed/mapa_calor_exg.jpg"
cv2.imwrite(output_path, cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR))

print("Mapa de calor gerado e salvo com sucesso!")
