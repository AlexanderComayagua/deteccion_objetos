import av
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

st.set_page_config(
    page_title="Detección de Objetos con Visión Artificial - YOLOv11",
    page_icon="📦",
    layout="wide"
)

TRADUCCION = {
    'person': 'Persona', 'bicycle': 'Bicicleta', 'car': 'Auto', 'motorcycle': 'Moto',
    'airplane': 'Avion', 'bus': 'Autobus', 'train': 'Tren', 'truck': 'Camion',
    'boat': 'Barco', 'traffic light': 'Semaforo', 'fire hydrant': 'Hidrante',
    'stop sign': 'Senal de alto', 'parking meter': 'Parquimetro', 'bench': 'Banca',
    'bird': 'Pajaro', 'cat': 'Gato', 'dog': 'Perro', 'horse': 'Caballo',
    'sheep': 'Oveja', 'cow': 'Vaca', 'elephant': 'Elefante', 'bear': 'Oso',
    'zebra': 'Cebra', 'giraffe': 'Jirafa', 'backpack': 'Mochila', 'umbrella': 'Paraguas',
    'handbag': 'Bolso', 'tie': 'Corbata', 'suitcase': 'Maleta', 'frisbee': 'Frisbee',
    'skis': 'Esquis', 'snowboard': 'Snowboard', 'sports ball': 'Pelota',
    'kite': 'Cometa', 'baseball bat': 'Bate', 'baseball glove': 'Guante de beisbol',
    'skateboard': 'Patineta', 'surfboard': 'Tabla de surf', 'tennis racket': 'Raqueta',
    'bottle': 'Botella', 'wine glass': 'Copa', 'cup': 'Taza', 'fork': 'Tenedor',
    'knife': 'Cuchillo', 'spoon': 'Cuchara', 'bowl': 'Tazon', 'banana': 'Banano',
    'apple': 'Manzana', 'sandwich': 'Sandwich', 'orange': 'Naranja', 'broccoli': 'Brocoli',
    'carrot': 'Zanahoria', 'hot dog': 'Hot dog', 'pizza': 'Pizza', 'donut': 'Dona',
    'cake': 'Pastel', 'chair': 'Silla', 'couch': 'Sofa', 'potted plant': 'Planta',
    'bed': 'Cama', 'dining table': 'Mesa', 'toilet': 'Inodoro', 'tv': 'Televisor',
    'laptop': 'Laptop', 'mouse': 'Mouse', 'remote': 'Control remoto',
    'keyboard': 'Teclado', 'cell phone': 'Celular', 'microwave': 'Microondas',
    'oven': 'Horno', 'toaster': 'Tostador', 'sink': 'Lavabo', 'refrigerator': 'Refrigerador',
    'book': 'Libro', 'clock': 'Reloj', 'vase': 'Florero', 'scissors': 'Tijeras',
    'teddy bear': 'Peluche', 'hair drier': 'Secadora', 'toothbrush': 'Cepillo'
}

OBJETOS_MANO = {
    'cell phone', 'remote', 'mouse', 'cup', 'bottle', 'book',
    'scissors', 'toothbrush', 'fork', 'knife', 'spoon', 'apple', 'banana'
}
CLASES_ESTRICTAS = {'cat', 'dog', 'bird', 'bear', 'teddy bear', 'person'}

rng = np.random.default_rng(10)
COLORES = {i: tuple(int(c) for c in rng.integers(60, 235, 3)) for i in range(80)}

@st.cache_resource
def cargar_modelo():
    # YOLO11n (~5.4 MB) se descarga automáticamente y corre fluido en CPU de Streamlit Cloud
    return YOLO("yolo11n.pt")

def calcular_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter)

class EstabilizadorDetecciones:
    def __init__(self, max_perdidos=2, min_apariciones=2):
        self.tracks = []
        self.max_perdidos = max_perdidos
        self.min_apariciones = min_apariciones

    def actualizar(self, detecciones_frame):
        usados = set()
        for track in self.tracks:
            mejor_iou = 0.25
            mejor_idx = -1
            for idx, det in enumerate(detecciones_frame):
                if idx in usados:
                    continue
                iou = calcular_iou(track['box'], det['box'])
                if iou > mejor_iou:
                    mejor_iou = iou
                    mejor_idx = idx
            if mejor_idx != -1:
                usados.add(mejor_idx)
                det = detecciones_frame[mejor_idx]
                track['box'] = (0.70 * np.array(det['box']) + 0.30 * np.array(track['box'])).astype(int)
                track['historial'].append((det['clase_en'], det['id_clase'], det['conf']))
                if len(track['historial']) > 5:
                    track['historial'].pop(0)
                track['perdidos'] = 0
                track['hits'] += 1
            else:
                track['perdidos'] += 1

        for idx, det in enumerate(detecciones_frame):
            if idx not in usados:
                hits_iniciales = 2 if (det['clase_en'] in OBJETOS_MANO and det['conf'] >= 36.0) else 1
                self.tracks.append({
                    'box': np.array(det['box'], dtype=int),
                    'historial': [(det['clase_en'], det['id_clase'], det['conf'])],
                    'perdidos': 0,
                    'hits': hits_iniciales
                })

        self.tracks = [t for t in self.tracks if t['perdidos'] <= self.max_perdidos]

        estables = []
        for t in self.tracks:
            if t['hits'] < self.min_apariciones:
                continue
            puntajes = {}
            id_por_clase = {}
            for cls, cid, c in t['historial']:
                puntajes[cls] = puntajes.get(cls, 0.0) + c
                id_por_clase[cls] = cid
            clase_ganadora = max(puntajes, key=puntajes.get)
            confs = [c for cls, _, c in t['historial'] if cls == clase_ganadora]
            estables.append({
                'box': tuple(int(v) for v in t['box']),
                'clase_en': clase_ganadora,
                'id_clase': id_por_clase[clase_ganadora],
                'conf': sum(confs) / len(confs)
            })
        return estables

def dibujar_etiqueta(img, texto, x1, y1, color):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_top = max(0, y1 - th - 8)
    cv2.rectangle(img, (x1, y_top), (min(w, x1 + tw + 8), y_top + th + 8), color, -1)
    cv2.putText(img, texto, (x1 + 4, y_top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def detectar_objetos(frame_bgr, modelo, conf_general, conf_mano, estabilizador=None):
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    resultados = modelo(
        img,
        imgsz=416,
        conf=min(conf_general, conf_mano),
        iou=0.45,
        agnostic_nms=True,
        verbose=False
    )[0]

    candidatos = []
    for box in resultados.boxes:
        conf_raw = float(box.conf[0])
        id_clase = int(box.cls[0])
        clase_en = modelo.names[id_clase]

        if clase_en in OBJETOS_MANO:
            if conf_raw < conf_mano:
                continue
        elif clase_en in CLASES_ESTRICTAS:
            if conf_raw < max(0.50, conf_general):
                continue
        else:
            if conf_raw < conf_general:
                continue

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        candidatos.append({
            'box': (int(x1), int(y1), int(x2), int(y2)),
            'clase_en': clase_en,
            'id_clase': id_clase,
            'conf': conf_raw * 100.0
        })

    detecciones = estabilizador.actualizar(candidatos) if estabilizador is not None else candidatos
    conteo_clases = {}

    for det in detecciones:
        x1, y1, x2, y2 = det['box']
        clase_en = det['clase_en']
        id_clase = det['id_clase']
        nombre = TRADUCCION.get(clase_en, clase_en)
        conf = det['conf']

        conteo_clases[nombre] = conteo_clases.get(nombre, 0) + 1
        color = COLORES.get(id_clase, (80, 200, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        dibujar_etiqueta(img, f"{nombre} ({conf:.0f}%)", x1, y1, color)

    cv2.rectangle(img, (0, 0), (w, 30), (15, 20, 28), -1)
    cv2.putText(
        img,
        f"Objetos detectados: {len(detecciones)}",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    return img, len(detecciones), conteo_clases

st.title("Detección de Objetos con Visión Artificial")
st.caption("Modelo YOLOv11 (80 clases COCO) desplegado en Streamlit Community Cloud")

modelo = cargar_modelo()

with st.sidebar:
    st.header("Configuración del Modelo")
    conf_general = st.slider("Confianza objetos generales", 0.20, 0.85, 0.38, 0.02)
    conf_mano = st.slider("Confianza objetos pequeños (celular, taza)", 0.15, 0.70, 0.24, 0.02)

tab_vivo, tab_foto = st.tabs(["Cámara en Vivo (Tiempo Real)", "Captura / Subir Imagen"])

with tab_vivo:
    st.info("Presiona **START** y concede permisos de cámara en el navegador.")
    estabilizador_sesion = EstabilizadorDetecciones(max_perdidos=2, min_apariciones=2)

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        img_proc, _, _ = detectar_objetos(
            img,
            modelo,
            conf_general,
            conf_mano,
            estabilizador=estabilizador_sesion
        )
        return av.VideoFrame.from_ndarray(img_proc, format="bgr24")

    webrtc_streamer(
        key="yolo-object-detector",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        async_processing=True,
    )

with tab_foto:
    fuente = st.radio("Selecciona origen:", ["Tomar foto con cámara", "Subir imagen"], horizontal=True)
    archivo = (
        st.camera_input("Capturar escena")
        if fuente == "Tomar foto con cámara"
        else st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png", "webp"])
    )

    if archivo is not None:
        bytes_img = np.asarray(bytearray(archivo.read()), dtype=np.uint8)
        frame_img = cv2.imdecode(bytes_img, cv2.IMREAD_COLOR)
        if fuente == "Tomar foto con cámara":
            frame_img = cv2.flip(frame_img, 1)
        res_img, total_obj, conteo = detectar_objetos(frame_img, modelo, conf_general, conf_mano)
        st.metric("Total de objetos detectados", total_obj)
        if conteo:
            st.write("**Desglose por clase:**", conteo)
        st.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), use_container_width=True)
