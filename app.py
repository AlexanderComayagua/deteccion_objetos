import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from ultralytics import YOLO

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
    return YOLO("yolo11n.pt")

def dibujar_etiqueta(img, texto, x1, y1, color):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_top = max(0, y1 - th - 8)
    cv2.rectangle(img, (x1, y_top), (min(w, x1 + tw + 8), y_top + th + 8), color, -1)
    cv2.putText(img, texto, (x1 + 4, y_top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def detectar_objetos(frame_bgr, modelo, conf_general, conf_mano):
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

    detecciones = []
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
        detecciones.append({
            'box': (int(x1), int(y1), int(x2), int(y2)),
            'clase_en': clase_en,
            'id_clase': id_clase,
            'conf': conf_raw * 100.0
        })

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
st.caption("Cristopher Alexander Flores Miranda")

modelo = cargar_modelo()

# Parámetros fijos (sin barra lateral)
conf_general = 0.38
conf_mano = 0.24

tab_vivo, tab_foto = st.tabs(["Cámara en Vivo (Tiempo Real)", "Captura / Subir Imagen"])

with tab_vivo:
    st.info("Haz clic en **Iniciar Cámara** para detectar objetos en tiempo real.")
    components.html(
        """
        <div style="text-align:center;font-family:sans-serif;color:#fff;">
          <button id="btnCam" style="padding:10px 22px;font-size:15px;background:#1f77b4;color:#fff;border:none;border-radius:6px;cursor:pointer;margin-bottom:8px;">
            Iniciar Cámara
          </button>
          <p id="status" style="color:#ffd166;font-size:13px;margin:4px 0 10px 0;">Preparando entorno...</p>
          <div style="position:relative;display:inline-block;max-width:100%;">
            <video id="vid" autoplay playsinline muted style="width:640px;max-width:100%;border-radius:8px;transform:scaleX(-1);background:#111;display:block;"></video>
            <canvas id="canvas" style="position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;"></canvas>
          </div>
        </div>

        <script src="https://unpkg.com/@tensorflow/tfjs@4.17.0/dist/tf.min.js"></script>
        <script src="https://unpkg.com/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js"></script>
        <script>
          const TRADUCCION = {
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
          };

          const btn = document.getElementById('btnCam');
          const vid = document.getElementById('vid');
          const canvas = document.getElementById('canvas');
          const ctx = canvas.getContext('2d');
          const status = document.getElementById('status');

          let model = null;
          let stream = null;
          let running = false;

          async function loadModel() {
            if (typeof cocoSsd === 'undefined') {
              status.style.color = '#ef476f';
              status.textContent = 'Error: El navegador bloqueó el script externo (revisa conexión o bloqueador).';
              return;
            }
            try {
              status.textContent = 'Descargando red neuronal (80 clases COCO)...';
              model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
              status.style.color = '#06d6a0';
              status.textContent = 'Modelo listo. Presiona "Iniciar Cámara".';
            } catch (err) {
              status.style.color = '#ef476f';
              status.textContent = 'Error al cargar el modelo: ' + err.message;
            }
          }
          loadModel();

          async function detectLoop() {
            if (!running) return;
            if (vid.readyState >= 2 && vid.videoWidth > 0 && model) {
              if (canvas.width !== vid.videoWidth) {
                canvas.width = vid.videoWidth;
                canvas.height = vid.videoHeight;
              }
              try {
                const preds = await model.detect(vid, 15, 0.35);

                ctx.clearRect(0, 0, canvas.width, canvas.height);

                preds.forEach((p, idx) => {
                  const [bx, by, bw, bh] = p.bbox;
                  const x = canvas.width - bx - bw;
                  const y = by;
                  const nombre = TRADUCCION[p.class] || p.class;
                  const conf = Math.round(p.score * 100);
                  const color = `hsl(${(idx * 67) % 360}, 80%, 50%)`;
                  const label = `${nombre} (${conf}%)`;

                  ctx.strokeStyle = color;
                  ctx.lineWidth = 3;
                  ctx.strokeRect(x, y, bw, bh);

                  ctx.font = 'bold 15px sans-serif';
                  const tw = ctx.measureText(label).width;
                  const yTop = Math.max(0, y - 24);
                  ctx.fillStyle = color;
                  ctx.fillRect(x, yTop, tw + 12, 24);
                  ctx.fillStyle = '#ffffff';
                  ctx.fillText(label, x + 6, yTop + 17);
                });

                ctx.fillStyle = 'rgba(15, 20, 28, 0.8)';
                ctx.fillRect(0, 0, canvas.width, 30);
                ctx.fillStyle = '#ffffff';
                ctx.font = 'bold 15px sans-serif';
                ctx.fillText(`Objetos detectados: ${preds.length}`, 10, 20);
              } catch (e) {
                status.textContent = 'Error en inferencia: ' + e.message;
              }
            }
            requestAnimationFrame(detectLoop);
          }

          btn.onclick = async () => {
            if (!running) {
              try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
                vid.srcObject = stream;
                await vid.play();
                running = true;
                btn.textContent = 'Detener Cámara';
                btn.style.background = '#d9534f';
                if (model) {
                  status.textContent = 'Detección en vivo activa';
                }
                detectLoop();
              } catch (e) {
                status.textContent = 'Error al acceder a la cámara: ' + e.message;
              }
            } else {
              running = false;
              if (stream) stream.getTracks().forEach(t => t.stop());
              vid.srcObject = null;
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              btn.textContent = 'Iniciar Cámara';
              btn.style.background = '#1f77b4';
              status.textContent = 'Cámara detenida';
            }
          };
        </script>
        """,
        height=560,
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
