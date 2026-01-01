import cv2
import numpy as np
import matplotlib.pyplot as plt

# Caminho da imagem
image_path = "data/raw/plantacao_1.jpg"

# Ler imagem
image = cv2.imread(image_path)

# Converter BGR (OpenCV) para RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Mostrar imagem
plt.imshow(image_rgb)
plt.title("Imagem Original")
plt.axis("off")
plt.show()

print("Formato da imagem:", image_rgb.shape)
print("Tipo dos dados:", image_rgb.dtype)

# Separar canais
red = image_rgb[:, :, 0]
green = image_rgb[:, :, 1]
blue = image_rgb[:, :, 2]

# Métricas básicas
media_verde = np.mean(green)
variancia_verde = np.var(green)
media_vermelho = np.mean(red)

print(f"Média do canal verde: {media_verde:.2f}")
print(f"Variância do canal verde: {variancia_verde:.2f}")
print(f"Média do canal vermelho: {media_vermelho:.2f}")

# Índice de vegetação simples (ExG - Excess Green)
exg = 2 * green - red - blue

print(f"Índice ExG médio: {np.mean(exg):.2f}")
