##Actividad: UIII Ac8 - Preprocesamiento de Imágenes Faciales 
## Alumno: Marco Morquecho (NC): 1440 Número de Lista: 43

import os
import math
import cv2
import numpy as np


def mostrar_imagen(titulo: str, imagen: np.ndarray) -> None:
    """Muestra una imagen en pantalla y espera a que el usuario presione una tecla."""
    cv2.imshow(titulo, imagen)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def cargar_clasificadores():
    """Carga los clasificadores Haar Cascade pre-entrenados de rostro y ojos."""
    ruta_rostro = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    ruta_ojos = cv2.data.haarcascades + "haarcascade_eye.xml"

    face_cascade = cv2.CascadeClassifier(ruta_rostro)
    eyes_cascade = cv2.CascadeClassifier(ruta_ojos)

    if face_cascade.empty() or eyes_cascade.empty():
        raise RuntimeError("No se pudieron cargar los archivos XML de Haar Cascade de OpenCV.")

    return face_cascade, eyes_cascade


def calcular_angulo_ojos(centros_ojos: list[tuple[int, int]]) -> float:
    """Calcula el ángulo de inclinación en grados entre los dos ojos detectados."""
    if len(centros_ojos) < 2:
        return 0.0

    # Ordenar los dos ojos principales de izquierda a derecha por su coordenada X
    ojos_ordenados = sorted(centros_ojos[:2], key=lambda punto: punto[0])
    (x_izq, y_izq), (x_der, y_der) = ojos_ordenados[0], ojos_ordenados[1]

    delta_x = x_der - x_izq
    delta_y = y_der - y_izq
    return math.degrees(math.atan2(delta_y, delta_x))


def main() -> None:
    ruta_imagen = os.path.join("img-original-1440", "diego_rivera.jpg")
    carpeta_resultados = "resultados-img-1440"
    os.makedirs(carpeta_resultados, exist_ok=True)

    if not os.path.exists(ruta_imagen):
        print(f"[ERROR] No se encontró la imagen en: '{ruta_imagen}'")
        print("Asegúrate de que 'diego_rivera.jpg' esté dentro de la carpeta 'img-original-1440'.")
        return

    # =========================================================================
    # 1. CARGA DE IMÁGENES Y AISLAMIENTO DE CANALES (BGR)
    # =========================================================================
    print("[1/7] Cargando imagen a color y analizando canales...")
    img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)
    if img_color is None:
        print(f"[ERROR] No se pudo leer el archivo de imagen '{ruta_imagen}'.")
        return

    print(f"      Tipo: {type(img_color)} | Dimensiones (alto, ancho, canales): {img_color.shape}")
    mostrar_imagen("1A. Imagen Original (BGR) 1440", img_color)

    # Aislar el canal verde (índice 1 en BGR) anulando Azul (0) y Rojo (2)
    img_canal_verde = img_color.copy()
    img_canal_verde[:, :, 0] = 0
    img_canal_verde[:, :, 2] = 0
    cv2.imwrite(os.path.join(carpeta_resultados, "1_canal_verde.jpg"), img_canal_verde)
    mostrar_imagen("1B. Canal Verde Aislado 1440", img_canal_verde)

    # =========================================================================
    # 2. CONVERSIÓN A ESCALA DE GRISES
    # =========================================================================
    print("[2/7] Convirtiendo a escala de grises...")
    img_gray = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
    print(f"      Dimensiones en escala de grises (alto, ancho): {img_gray.shape}")
    cv2.imwrite(os.path.join(carpeta_resultados, "2_escala_grises.jpg"), img_gray)
    mostrar_imagen("2. Escala de Grises (1 canal) 1440", img_gray)

    # =========================================================================
    # 3. DETECCIÓN DE ROSTRO Y OJOS (HAAR CASCADE)
    # =========================================================================
    print("[3/7] Detectando rostro y ojos...")
    face_cascade, eyes_cascade = cargar_clasificadores()
    faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces_detected) == 0:
        print("[AVISO] No se detectó ningún rostro en la imagen. Prueba con una foto frontal.")
        return

    img_deteccion = img_color.copy()
    # Seleccionar el rostro principal (el de mayor área)
    (x, y, w, h) = max(faces_detected, key=lambda rect: rect[2] * rect[3])
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Buscar ojos únicamente dentro de la región de interés (ROI) del rostro
    roi_gray = img_gray[y : y + h, x : x + w]
    eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

    centros_ojos = []
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            img_deteccion,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 255, 255),
            2,
        )
        centro_x = x + ex + ew // 2
        centro_y = y + ey + eh // 2
        centros_ojos.append((centro_x, centro_y))

    cv2.imwrite(os.path.join(carpeta_resultados, "3_deteccion_rostro_ojos.jpg"), img_deteccion)
    mostrar_imagen("3. Detección de Rostro y Ojos 1440", img_deteccion)

    # =========================================================================
    # 4. ENDEREZAMIENTO DE LA IMAGEN (ALINEACIÓN POR OJOS)
    # =========================================================================
    print("[4/7] Enderezando imagen según la inclinación de los ojos...")
    angulo = calcular_angulo_ojos(centros_ojos)
    print(f"      Ángulo calculado: {angulo:.2f}°")

    alto, ancho = img_color.shape[:2]
    matriz_rotacion = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1.0)
    img_rotated = cv2.warpAffine(img_color, matriz_rotacion, (ancho, alto))

    cv2.imwrite(os.path.join(carpeta_resultados, "4_imagen_enderezada.jpg"), img_rotated)
    mostrar_imagen("4. Imagen Enderezada 1440", img_rotated)

    # =========================================================================
    # 5. RECORTE DE LA CARA (CON PADDING SEGURO)
    # =========================================================================
    print("[5/7] Recortando rostro enderezado con padding...")
    img_rotated_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    faces_rotated = face_cascade.detectMultiScale(img_rotated_gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces_rotated) > 0:
        (x, y, w, h) = max(faces_rotated, key=lambda rect: rect[2] * rect[3])

    padding = 20
    y1 = max(0, y - padding)
    y2 = min(alto, y + h + padding)
    x1 = max(0, x - padding)
    x2 = min(ancho, x + w + padding)

    img_cropped = img_rotated[y1:y2, x1:x2]
    cv2.imwrite(os.path.join(carpeta_resultados, "5_crop.jpg"), img_cropped)
    mostrar_imagen("5. Rostro Recortado (crop.jpg) 1440", img_cropped)

    # =========================================================================
    # 6. REDIMENSIONAMIENTO DE IMÁGENES (INTERPOLACIONES)
    # =========================================================================
    print("[6/7] Redimensionando rostro...")
    # Reducción de tamaño -> INTER_AREA
    img_reducida = cv2.resize(img_cropped, (128, 128), interpolation=cv2.INTER_AREA)
    # Ampliación de tamaño -> INTER_CUBIC y INTER_LINEAR
    img_ampliada_cubic = cv2.resize(img_cropped, (400, 400), interpolation=cv2.INTER_CUBIC)
    img_ampliada_linear = cv2.resize(img_cropped, (400, 400), interpolation=cv2.INTER_LINEAR)

    cv2.imwrite(os.path.join(carpeta_resultados, "6A_resize_128_area.jpg"), img_reducida)
    cv2.imwrite(os.path.join(carpeta_resultados, "6B_resize_400_cubic.jpg"), img_ampliada_cubic)
    cv2.imwrite(os.path.join(carpeta_resultados, "6C_resize_400_linear.jpg"), img_ampliada_linear)

    mostrar_imagen("6A. Redimensionada 128x128 (INTER_AREA) 1440", img_reducida)
    mostrar_imagen("6B. Ampliada 400x400 (INTER_CUBIC) 1440", img_ampliada_cubic)
    mostrar_imagen("6C. Ampliada 400x400 (INTER_LINEAR) 1440", img_ampliada_linear)

    # =========================================================================
    # 7. NORMALIZACIÓN VISUAL Y ESTADÍSTICA PARA REDES NEURONALES
    # =========================================================================
    print("[7/7] Normalizando imagen para Red Neuronal...")
    # A) Normalización visual Min-Max [0, 255]
    norm_img = np.zeros_like(img_reducida)
    norm_img = cv2.normalize(img_reducida, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(os.path.join(carpeta_resultados, "7_normalizada_minmax.jpg"), norm_img)
    mostrar_imagen("7. Normalización Visual (NORM_MINMAX)", norm_img)

    # B) Estandarización Z-Score por canal (media = 0, desviación estándar = 1)
    img_float = img_reducida.astype(np.float32)
    media = np.mean(img_float, axis=(0, 1), keepdims=True)
    desviacion = np.std(img_float, axis=(0, 1), keepdims=True) + 1e-7
    tensor_cnn = (img_float - media) / desviacion

    print(f"      Tensor listo para CNN -> Shape: {tensor_cnn.shape} | "
          f"Media: {np.mean(tensor_cnn):.4f} | Std: {np.std(tensor_cnn):.4f}")
    print(f"\n[OK] Proceso completado. Todas las imágenes se guardaron en '{carpeta_resultados}/'.")


if __name__ == "__main__":
    main()

print("Marco morquecho NC 1440")