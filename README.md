# Multi-Face Emotion Detector

Um sistema avançado de detecção de emoções e microexpressões em tempo real para múltiplos rostos usando MediaPipe, DeepFace e análise de blendshapes faciais.

## 🎯 Funcionalidades

- **Detecção Multi-Face**: Rastreia e analisa até 10 rostos simultaneamente
- **Análise Emocional Híbrida**: Combina abordagens rule-based (blendshapes) e CNN (DeepFace)
- **Espaço Valence-Arousal**: Converte emoções categóricas para o espaço contínuo V-A
- **52 Blendshapes Faciais**: Extração completa de características faciais do MediaPipe
- **Rastreamento Temporal**: Mantém histórico de emoções e valores V-A por rosto
- **Visualização em Tempo Real**: Renderização de landmarks faciais e painéis informativos
- **Exportação JSON**: Salva dados estruturados de detecção para análise posterior

## 📋 Pré-requisitos

```bash
python >= 3.8
opencv-python >= 4.6.0
mediapipe >= 0.10.14
numpy >= 1.21.0
deepface >= 0.0.75  # Opcional para detecção CNN
tensorflow >= 2.10.0  # Requerido pelo DeepFace
```

## 🚀 Instalação

### 1. Instalar dependências principais

```bash
pip install opencv-python mediapipe numpy
```

### 2. Instalar DeepFace (opcional, para melhor acurácia)

```bash
pip install deepface tf-keras
```

### 3. Baixar modelo MediaPipe

- Faça download de `face_landmarker.task` do [MediaPipe Solutions](https://developers.google.com/mediapipe/solutions/vision/face_landmarker/guide)
- Coloque o arquivo no diretório raiz do projeto

## 💻 Uso

```bash
python seu_script.py
```

### Controles em Tempo Real

| Tecla | Função |
|-------|--------|
| **C** | Alterna entre detecção CNN+Rules e Rules only |
| **S** | Salva dados em arquivo JSON |
| **ESC** | Encerra a aplicação |

## 📊 Estrutura de Dados

### FaceData

Dados de um rosto detectado:

```python
{
    "face_id": 0,
    "blendshapes": {
        "mouthSmileLeft": 0.85,
        "mouthSmileRight": 0.82,
        ...  # 52 características faciais
    },
    "emotion": "happiness",
    "emotion_confidence": 0.85,
    "valence": 0.75,
    "arousal": 0.60,
    "timestamp": 1699700000.123
}
```

### DetectionOutput

Output estruturado por frame:

```python
{
    "frame_number": 150,
    "timestamp": 1699700000.123,
    "total_faces": 2,
    "faces": [FaceData, ...]
}
```

## 🧠 Emoções Suportadas

- **Happiness** (Alegria) - V: +0.8, A: +0.6
- **Sadness** (Tristeza) - V: -0.7, A: -0.4
- **Anger** (Raiva) - V: -0.6, A: +0.7
- **Fear** (Medo) - V: -0.7, A: +0.8
- **Surprise** (Surpresa) - V: +0.1, A: +0.8
- **Disgust** (Aversão) - V: -0.6, A: +0.2
- **Contempt** (Desprezo) - V: -0.5, A: +0.3
- **Neutral** (Neutro) - V: 0.0, A: 0.0

## 🔧 Arquitetura

### Componentes Principais

#### ValenceArousalConverter

Converte emoções categóricas para espaço contínuo (Valence, Arousal):

- Mapeia cada emoção para coordenadas (V, A)
- Suporta conversão direta de blendshapes
- Normaliza valores para intervalo [-1.0, 1.0]

#### DeepFaceEmotionDetector

Integração com DeepFace para detecção neural:

- Análise CNN com backend RetinaFace
- Combina predições CNN com análise rule-based
- Caching de predições para eficiência (0.8s entre updates)
- Perfis de blendshapes para cada emoção

#### EnhancedMicroExpressionDetector

Gerenciador central de detecção:

- Rastreamento de múltiplos rostos por ID
- Cálculo adaptativo de baseline de blendshapes
- Análise de assimetria facial
- Historicização temporal de emoções
- Limpeza automática de rostos perdidos

### Pipeline de Processamento

```
Frame de Câmera (1280x720)
    ↓
MediaPipe FaceLandmarker
(detecção de landmarks + blendshapes)
    ↓
Inicialização/Atualização de Baseline
(média móvel de 2 segundos)
    ↓
Análise Rule-Based
(comparação com baseline)
    ↓
Análise DeepFace (CNN)
(cached a cada 0.8s)
    ↓
Combinação de Predições
(α=0.7 CNN + 0.3 Rules)
    ↓
Conversão para Valence-Arousal
(espaço contínuo 2D)
    ↓
Historicização e Limpeza
(rastreamento temporal)
    ↓
FaceData + Visualização em Tempo Real
```

## 📈 Análise de Blendshapes

Cada emoção tem perfil específico com componentes:

### Estrutura de Perfil

```python
{
    'emotion_name': {
        'primary': {
            'blendshape_name': threshold_value,
            ...
        },
        'secondary': {
            'blendshape_name': threshold_value,
            ...
        },
        'weight': 1.0,
        'asymmetric': False  # Para emoções assimétricas
    }
}
```

### Cálculo de Score

1. **Componente Primário**: Peso 2.5x (características mais relevantes)
2. **Componente Secundário**: Peso 1.2x (características complementares)
3. **Penalidade de Cobertura**: Se menos de 30% primários detectados → 0.6x
4. **Penalidade de Assimetria**: Para emoções assimétricas (ex: Contempt)

### Blendshapes Principais

- **Olhos**: eyeBlinkLeft/Right, eyeWideLeft/Right, eyeSquintLeft/Right
- **Boca**: mouthSmileLeft/Right, mouthFrownLeft/Right, jawOpen, mouthStretchLeft/Right
- **Sobrancelhas**: browDownLeft/Right, browInnerUp, browOuterUpLeft/Right
- **Nariz**: noseSneerLeft/Right
- **Bochechas**: cheekPuffLeft/Right, cheekSquintLeft/Right

## 💾 Exportação de Dados

Salva em arquivo JSON estruturado:

```json
[
  {
    "frame_number": 1,
    "timestamp": 1699700000.123,
    "total_faces": 2,
    "faces": [
      {
        "face_id": 0,
        "blendshapes": {
          "mouthSmileLeft": 0.85,
          "mouthSmileRight": 0.82,
          ...
        },
        "emotion": "happiness",
        "emotion_confidence": 0.85,
        "valence": 0.75,
        "arousal": 0.60,
        "timestamp": 1699700000.123
      },
      {
        "face_id": 1,
        "blendshapes": {...},
        "emotion": "sadness",
        "emotion_confidence": 0.72,
        "valence": -0.65,
        "arousal": -0.30,
        "timestamp": 1699700000.123
      }
    ]
  }
]
```

Arquivo salvo com nome: `emotion_detection_output_<timestamp>.json`

## ⚙️ Parâmetros Configuráveis

### Inicialização do Detector

```python
emotion_detector = EnhancedMicroExpressionDetector(
    fps=30,              # FPS da câmera
    use_cnn=True,        # Usar DeepFace para análise CNN
    model='emotion'      # Modelo do MediaPipe
)
```

### Ajustes Internos

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| **CNN_UPDATE_INTERVAL** | 0.8s | Intervalo entre updates do DeepFace |
| **BASELINE_FRAMES** | 60 | Frames para calcular baseline (2s @ 30fps) |
| **EMOTION_HISTORY_MAX** | 100 | Máximo de histórico mantido |
| **FACE_TIMEOUT** | 5.0s | Tempo antes de remover rosto não detectado |
| **NUM_FACES** | 10 | Máximo de rostos detectáveis simultaneamente |
| **ALPHA_COMBINE** | 0.7 | Peso da predição CNN na combinação |

### Configuração da Câmera

```python
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
```

## 🎨 Visualização

### Malha Facial (Face Mesh)

- Renderiza 468 landmarks conectados
- Cor varia conforme emoção detectada
- Intensidade proporcional à confiança
- 137 conexões faciais (FACE_CONNECTIONS)

### Painel de Informações

Posicionado no topo esquerdo:

- **Face ID**: Identificador único do rosto
- **Emotion**: Emoção dominante em CAPS
- **Confidence**: Confiança em percentual
- **Valence/Arousal**: Coordenadas no espaço V-A

### Painel de Blendshapes

Posicionado no topo direito:

- **Top 10 Blendshapes**: Features mais ativas
- **Gráfico de Barras**: Visualização de magnitude (0-100%)
- **Código de Cores**:
  - Verde: > 60% ativação
  - Amarelo: 30-60% ativação
  - Branco: < 30% ativação

## ⚡ Performance

| Métrica | Valor |
|---------|-------|
| **FPS (GPU)** | 30-60 fps |
| **FPS (CPU)** | 10-20 fps |
| **Memória Típica** | 500MB - 1GB |
| **Latência CNN** | ~0.8s (cached) |
| **Latência Rules** | ~5-10ms |

### Otimizações Implementadas

- CNN caching para reduzir computação
- Baseline atualizado apenas quando necessário
- Limpeza automática de rostos perdidos
- Deque limitado para histórico

## 🐛 Troubleshooting

### DeepFace não carrega

```bash
pip install deepface tf-keras --upgrade
```

Ou desativar CNN:

```python
emotion_detector = EnhancedMicroExpressionDetector(use_cnn=False)
```

### MediaPipe não encontra model

1. Verifique se `face_landmarker.task` está no diretório raiz
2. Baixe novamente em: https://developers.google.com/mediapipe/solutions/vision/face_landmarker/guide
3. Confirme o arquivo tem permissão de leitura

### Webcam não abre

```python
# Tente utilizar câmera alternativa
cap = cv2.VideoCapture(1)  # Em vez de 0
```

### Baixa acurácia

- Aumente iluminação do ambiente
- Melhore a qualidade de captura (resolução)
- Aumente tempo de baseline (ajuste `BASELINE_FRAMES`)
- Ative DeepFace CNN para maior precisão
- Mantenha face frontal para câmera

### Out of Memory

- Reduza resolução: `(1280, 720)` → `(640, 480)`
- Reduza `NUM_FACES` de 10 para 5
- Reduza `EMOTION_HISTORY_MAX` de 100 para 50

## 📚 Referências

- [MediaPipe Face Landmarker](https://developers.google.com/mediapipe/solutions/vision/face_landmarker)
- [DeepFace Repository](https://github.com/serengp/deepface)
- [Valence-Arousal Model](https://en.wikipedia.org/wiki/Emotional_dimensions)
- [FACS - Facial Action Coding System](https://en.wikipedia.org/wiki/Facial_Action_Coding_System)

## 📝 Exemplos de Uso

### Exemplo 1: Detecção Simples

```python
emotion_detector = EnhancedMicroExpressionDetector(fps=30, use_cnn=True)

blendshapes_list = [(0, blendshapes_dict)]
output = emotion_detector.process_frame(blendshapes_list, frame=frame)

print(f"Detected {output.total_faces} face(s)")
for face in output.detected_faces:
    print(f"Face {face.face_id}: {face.emotion} ({face.emotion_confidence:.1%})")
```

### Exemplo 2: Salvar Dados

```python
# Dentro do loop principal
if key == ord('s'):
    output_file = f"detection_{int(time.time())}.json"
    with open(output_file, 'w') as f:
        json.dump([out.to_dict() for out in all_outputs], f, indent=2)
    print(f"Salvo em: {output_file}")
```

### Exemplo 3: Acessar Histórico

```python
face_id = 0
emotion_history = emotion_detector.face_states[face_id].emotion_history
valence_history = emotion_detector.face_states[face_id].valence_history

print(f"Últimas 10 emoções: {emotion_history[-10:]}")
print(f"Valence médio: {np.mean(valence_history):.2f}")
```
