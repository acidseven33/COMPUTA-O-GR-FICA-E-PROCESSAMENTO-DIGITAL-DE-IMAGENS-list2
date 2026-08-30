#
# As questoes estão aqui!!! Com suas funções 
#

import cv2
import numpy as np
import os

# ============================================================
# 1) FILTRO DA MÉDIA DA VIZINHANÇA
# ============================================================

def filtro_media(img, tamanho_janela=3):
    if tamanho_janela % 2 == 0:
        raise ValueError("O tamanho da janela deve ser ímpar.")

    resultado = cv2.blur(img, (tamanho_janela, tamanho_janela))
    return resultado


    # ============================================================
    # 2) FILTRO DA MÉDIA DOS K VIZINHOS MAIS PRÓXIMOS
    # ============================================================

def filtro_media_k_vizinhos(img, tamanho_janela=3, k=4):
    if tamanho_janela % 2 == 0:
        raise ValueError("O tamanho da janela deve ser ímpar.")

    raio = tamanho_janela // 2
    altura, largura = img.shape

    # Padding para tratar as bordas
    padded = cv2.copyMakeBorder(
        img,
        raio,
        raio,
        raio,
        raio,
        cv2.BORDER_REFLECT
    )

    resultado = np.zeros_like(img, dtype=np.uint8)

    quantidade_vizinhos = tamanho_janela * tamanho_janela - 1
    k = min(k, quantidade_vizinhos)

    for i in range(altura):
        for j in range(largura):

            centro = int(padded[i + raio, j + raio])

            janela = padded[
                i:i + tamanho_janela,
                j:j + tamanho_janela
            ].astype(np.int32)

            valores = janela.flatten()

            # Remove o pixel central
            pos_centro = raio * tamanho_janela + raio
            valores = np.delete(valores, pos_centro)

            # Distância entre os valores e o pixel central
            distancias = np.abs(valores - centro)

            # Índices dos k valores mais próximos
            indices = np.argsort(distancias)[:k]

            # Média dos k vizinhos
            media = np.mean(valores[indices])

            resultado[i, j] = np.clip(media, 0, 255)

            return resultado


        # ============================================================
        # 3) FILTRO DA MEDIANA
        # ============================================================

def filtro_mediana(img, tamanho_janela=3):
    if tamanho_janela % 2 == 0:
        raise ValueError("O tamanho da janela deve ser ímpar.")

    resultado = cv2.medianBlur(img, tamanho_janela)
    return resultado


    # ============================================================
    # 4) OPERADOR LAPLACIANO
    # ============================================================

def operador_laplaciano(img):
    kernel = np.array([
        [0,  1, 0],
        [1, -4, 1],
        [0,  1, 0]
    ], dtype=np.float32)

    resultado = cv2.filter2D(
        img,
        cv2.CV_32F,
        kernel
    )

    resultado = cv2.convertScaleAbs(resultado)

    return resultado


# ============================================================
# 5) DETECTOR DE BORDAS DE ROBERTS
# ============================================================

def detector_roberts(img):
    kernel_x = np.array([
        [1,  0],
        [0, -1]
    ], dtype=np.float32)

    kernel_y = np.array([
        [0,  1],
        [-1, 0]
    ], dtype=np.float32)

    gx = cv2.filter2D(img, cv2.CV_32F, kernel_x)
    gy = cv2.filter2D(img, cv2.CV_32F, kernel_y)

    magnitude = cv2.magnitude(gx, gy)

    resultado = cv2.convertScaleAbs(magnitude)

    return resultado


# ============================================================
# 6) DETECTOR DE BORDAS DE PREWITT
# ============================================================

def detector_prewitt(img):
    kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    kernel_y = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1]
    ], dtype=np.float32)

    gx = cv2.filter2D(img, cv2.CV_32F, kernel_x)
    gy = cv2.filter2D(img, cv2.CV_32F, kernel_y)

    magnitude = cv2.magnitude(gx, gy)

    resultado = cv2.convertScaleAbs(magnitude)

    return resultado


# ============================================================
# 7) DETECTOR DE BORDAS DE SOBEL
# ============================================================

def detector_sobel(img):
    gx = cv2.Sobel(
        img,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        img,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(gx, gy)

    resultado = cv2.convertScaleAbs(magnitude)

    return resultado


# ============================================================
# PROCESSAMENTO DE UMA IMAGEM
# ============================================================

def processar_imagem(caminho, nome, tamanho_janela=3, k=4):

    img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Erro ao carregar: {caminho}")
        return

    print(f"\nProcessando: {nome}")

    # Criar pasta de resultados
    pasta = "resultados"
    os.makedirs(pasta, exist_ok=True)

    # --------------------------------------------------------
    # Imagem original
    # --------------------------------------------------------

    cv2.imwrite(
        f"{pasta}/{nome}_original.png",
        img
    )

    # --------------------------------------------------------
    # 1 - Média
    # --------------------------------------------------------

    media = filtro_media(
        img,
        tamanho_janela
    )

    cv2.imwrite(
        f"{pasta}/{nome}_01_media.png",
        media
    )

    # --------------------------------------------------------
    # 2 - Média dos k vizinhos mais próximos
    # --------------------------------------------------------

    media_k = filtro_media_k_vizinhos(
        img,
        tamanho_janela,
        k
    )

    cv2.imwrite(
        f"{pasta}/{nome}_02_media_k_vizinhos.png",
        media_k
    )

    # --------------------------------------------------------
    # 3 - Mediana
    # --------------------------------------------------------

    mediana = filtro_mediana(
        img,
        tamanho_janela
    )

    cv2.imwrite(
        f"{pasta}/{nome}_03_mediana.png",
        mediana
    )

    # --------------------------------------------------------
    # 4 - Laplaciano
    # --------------------------------------------------------

    laplaciano = operador_laplaciano(img)

    cv2.imwrite(
        f"{pasta}/{nome}_04_laplaciano.png",
        laplaciano
    )

    # --------------------------------------------------------
    # 5 - Roberts
    # --------------------------------------------------------

    roberts = detector_roberts(img)

    cv2.imwrite(
        f"{pasta}/{nome}_05_roberts.png",
        roberts
    )

    # --------------------------------------------------------
    # 6 - Prewitt
    # --------------------------------------------------------

    prewitt = detector_prewitt(img)

    cv2.imwrite(
        f"{pasta}/{nome}_06_prewitt.png",
        prewitt
    )

    # --------------------------------------------------------
    # 7 - Sobel
    # --------------------------------------------------------

    sobel = detector_sobel(img)

    cv2.imwrite(
        f"{pasta}/{nome}_07_sobel.png",
        sobel
    )

    # --------------------------------------------------------
    # Exibição
    # --------------------------------------------------------

    imagens = [
        ("Original", img),
        ("Media", media),
        ("Media K vizinhos", media_k),
        ("Mediana", mediana),
        ("Laplaciano", laplaciano),
        ("Roberts", roberts),
        ("Prewitt", prewitt),
        ("Sobel", sobel)
    ]

    for titulo, imagem in imagens:
        cv2.imshow(
            f"{nome} - {titulo}",
            imagem
        )

        print(f"Resultados salvos em: {pasta}/")


        # ============================================================
        # PROGRAMA PRINCIPAL
        # ============================================================

if __name__ == "__main__":

    # Tamanho da janela
    tamanho_janela = 3

    # Quantidade de vizinhos mais próximos
    k = 4

    # Processar Lena
    processar_imagem(
        "lena.png",
        "lena",
        tamanho_janela,
        k
    )

    # Processar imagem do aluno
    processar_imagem(
        "img_aluno.png",
        "img_aluno",
        tamanho_janela,
        k
    )

    print("\nPressione qualquer tecla para fechar.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()