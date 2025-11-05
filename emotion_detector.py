import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from collections import deque
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import warnings
import json

warnings.filterwarnings('ignore')
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

try:
    from deepface import DeepFace
    import tensorflow as tf

    tf.get_logger().setLevel('ERROR')
    HAS_DEEPFACE = True
except ImportError:
    HAS_DEEPFACE = False
    print("WARNING: DeepFace not installed. Install with: pip install deepface tf-keras")
    print("Continuing with rule-based detection only...")

# ================= VALENCE-AROUSAL MAPPING =================
EMOTION_TO_VA = {
    'happiness': (0.8, 0.6),
    'surprise': (0.1, 0.8),
    'anger': (-0.6, 0.7),
    'fear': (-0.7, 0.8),
    'sadness': (-0.7, -0.4),
    'disgust': (-0.6, 0.2),
    'contempt': (-0.5, 0.3),
    'neutral': (0.0, 0.0)
}

# ================= BLENDSHAPE NAMES (52 FEATURES) =================
BLENDSHAPE_NAMES = [
    '_neutral', 'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight',
    'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
    'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight',
    'eyeWideLeft', 'eyeWideRight', 'eyeXLeft', 'eyeXRight',
    'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
    'mouthApproximatelyClosed', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight',
    'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnelLeft', 'mouthFunnelRight',
    'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft',
    'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower',
    'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft',
    'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft',
    'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight', 'cheekPuff',
    'cheekSquintLeft', 'cheekSquintRight', 'browDownLeft', 'browDownRight',
    'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'
]


# ================= DATA CLASSES =================
@dataclass
class FaceData:
    """Dados de um rosto detectado"""
    face_id: int
    blendshapes: Dict[str, float]  # 52 features
    emotion: str  # emoção dominante
    emotion_confidence: float
    valence: float
    arousal: float
    timestamp: float

    def to_dict(self):
        """Converte para dicionário para serialização"""
        return asdict(self)

    def to_json(self):
        """Converte para JSON string"""
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class DetectionOutput:
    """Output estruturado para múltiplos rostos"""
    frame_number: int
    timestamp: float
    detected_faces: List[FaceData]
    total_faces: int

    def to_dict(self):
        """Converte para dicionário"""
        return {
            'frame_number': self.frame_number,
            'timestamp': self.timestamp,
            'total_faces': self.total_faces,
            'faces': [f.to_dict() for f in self.detected_faces]
        }

    def to_json(self):
        """Converte para JSON string"""
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class EmotionState:
    """Estado emocional de um rosto"""
    current_emotion: str = "neutral"
    confidence: float = 0.0
    emotion_history: List[str] = None
    model_prediction: Dict[str, float] = None
    demographics: Dict = None
    valence: float = 0.0
    arousal: float = 0.0
    valence_history: List[float] = None
    arousal_history: List[float] = None

    def __post_init__(self):
        if self.emotion_history is None:
            self.emotion_history = []
        if self.valence_history is None:
            self.valence_history = []
        if self.arousal_history is None:
            self.arousal_history = []


# ================= VALENCE-AROUSAL CONVERTER =================
class ValenceArousalConverter:
    """Converte emoções categóricas para o espaço contínuo Valence-Arousal"""

    def __init__(self):
        self.emotion_to_va = EMOTION_TO_VA

    def convert_categorical_to_va(self, emotion_scores: Dict[str, float]) -> Tuple[float, float]:
        """Converte scores categóricos em coordenadas (V, A) contínuas"""
        valence = 0.0
        arousal = 0.0
        total_weight = sum(emotion_scores.values())

        if total_weight == 0:
            return 0.0, 0.0

        for emotion, score in emotion_scores.items():
            if emotion in self.emotion_to_va:
                v, a = self.emotion_to_va[emotion]
                weight = score / total_weight
                valence += weight * v
                arousal += weight * a

        valence = np.clip(valence, -1.0, 1.0)
        arousal = np.clip(arousal, -1.0, 1.0)

        return valence, arousal

    def convert_blendshapes_to_va(self, blendshapes: Dict[str, float]) -> Tuple[float, float]:
        """Converte blendshapes diretamente para (V, A)"""
        positive_bs = [
            blendshapes.get('mouthSmileLeft', 0) * 1.5,
            blendshapes.get('mouthSmileRight', 0) * 1.5,
            blendshapes.get('cheekSquintLeft', 0) * 0.8,
            blendshapes.get('cheekSquintRight', 0) * 0.8,
            blendshapes.get('eyeSquintLeft', 0) * 0.6,
            blendshapes.get('eyeSquintRight', 0) * 0.6,
        ]

        negative_bs = [
            blendshapes.get('mouthFrownLeft', 0) * 1.5,
            blendshapes.get('mouthFrownRight', 0) * 1.5,
            blendshapes.get('browDownLeft', 0) * 1.3,
            blendshapes.get('browDownRight', 0) * 1.3,
            blendshapes.get('noseSneerLeft', 0) * 1.0,
            blendshapes.get('noseSneerRight', 0) * 1.0,
            blendshapes.get('mouthPressLeft', 0) * 0.8,
            blendshapes.get('mouthPressRight', 0) * 0.8,
        ]

        valence = np.mean(positive_bs) - np.mean(negative_bs)

        high_arousal_bs = [
            blendshapes.get('eyeWideLeft', 0) * 1.5,
            blendshapes.get('eyeWideRight', 0) * 1.5,
            blendshapes.get('browInnerUp', 0) * 1.3,
            blendshapes.get('browOuterUpLeft', 0) * 1.0,
            blendshapes.get('browOuterUpRight', 0) * 1.0,
            blendshapes.get('jawOpen', 0) * 1.0,
            blendshapes.get('mouthStretchLeft', 0) * 0.8,
            blendshapes.get('mouthStretchRight', 0) * 0.8,
            blendshapes.get('jawForward', 0) * 0.8,
        ]

        low_arousal_bs = [
            blendshapes.get('eyeSquintLeft', 0) * 1.2,
            blendshapes.get('eyeSquintRight', 0) * 1.2,
            blendshapes.get('mouthClose', 0) * 0.8,
            blendshapes.get('eyeBlinkLeft', 0) * 0.6,
            blendshapes.get('eyeBlinkRight', 0) * 0.6,
        ]

        arousal = np.mean(high_arousal_bs) - np.mean(low_arousal_bs) * 0.6

        valence = np.clip(valence * 2.5, -1.0, 1.0)
        arousal = np.clip(arousal * 2.5, -1.0, 1.0)

        return valence, arousal


# ================= DEEPFACE EMOTION DETECTOR =================
class DeepFaceEmotionDetector:
    """Detector usando DeepFace + conversão para Valence-Arousal"""

    DEEPFACE_EMOTION_MAP = {
        'angry': 'anger',
        'disgust': 'disgust',
        'fear': 'fear',
        'happy': 'happiness',
        'sad': 'sadness',
        'surprise': 'surprise',
        'neutral': 'neutral'
    }

    EMOTION_PROFILES = {
        'happiness': {
            'primary': {
                'mouthSmileLeft': 0.15,
                'mouthSmileRight': 0.15
            },
            'secondary': {
                'cheekSquintLeft': 0.15,
                'cheekSquintRight': 0.15,
                'eyeSquintLeft': 0.10,
                'eyeSquintRight': 0.10
            },
            'weight': 1.0
        },
        'surprise': {
            'primary': {
                'browInnerUp': 0.15,
                'eyeWideLeft': 0.20,
                'eyeWideRight': 0.20,
                'jawOpen': 0.20
            },
            'secondary': {
                'browOuterUpLeft': 0.10,
                'browOuterUpRight': 0.10
            },
            'weight': 1.2
        },
        'sadness': {
            'primary': {
                'browInnerUp': 0.12,
                'mouthFrownLeft': 0.12,
                'mouthFrownRight': 0.12
            },
            'secondary': {
                'mouthPressLeft': 0.10,
                'mouthPressRight': 0.10,
                'eyeSquintLeft': 0.10,
                'eyeSquintRight': 0.10,
                'mouthLowerDownLeft': 0.10,
                'mouthLowerDownRight': 0.10
            },
            'weight': 0.9
        },
        'anger': {
            'primary': {
                'browDownLeft': 0.15,
                'browDownRight': 0.15,
                'eyeSquintLeft': 0.15,
                'eyeSquintRight': 0.15
            },
            'secondary': {
                'jawForward': 0.12,
                'mouthPressLeft': 0.12,
                'mouthPressRight': 0.12,
                'noseSneerLeft': 0.10,
                'noseSneerRight': 0.10,
                'mouthFunnelLeft': 0.10,
                'mouthFunnelRight': 0.10
            },
            'weight': 1.1
        },
        'fear': {
            'primary': {
                'browInnerUp': 0.15,
                'eyeWideLeft': 0.18,
                'eyeWideRight': 0.18,
                'mouthStretchLeft': 0.15,
                'mouthStretchRight': 0.15
            },
            'secondary': {
                'jawOpen': 0.12,
                'browOuterUpLeft': 0.10,
                'browOuterUpRight': 0.10
            },
            'weight': 1.1
        },
        'disgust': {
            'primary': {
                'noseSneerLeft': 0.15,
                'noseSneerRight': 0.15,
                'mouthUpperUpLeft': 0.15,
                'mouthUpperUpRight': 0.15
            },
            'secondary': {
                'eyeSquintLeft': 0.12,
                'eyeSquintRight': 0.12,
                'browDownLeft': 0.10,
                'browDownRight': 0.10,
                'mouthFrownLeft': 0.10,
                'mouthFrownRight': 0.10
            },
            'weight': 1.0
        },
        'contempt': {
            'primary': {
                'mouthSmileLeft': 0.15,
                'mouthDimpleLeft': 0.12
            },
            'secondary': {
                'mouthPressRight': 0.10,
                'eyeSquintLeft': 0.10,
                'noseSneerLeft': 0.08
            },
            'weight': 0.8,
            'asymmetric': True
        },
    }

    def __init__(self, use_cnn=True, model='emotion'):
        self.use_cnn = use_cnn and HAS_DEEPFACE
        self.model = model
        self.va_converter = ValenceArousalConverter()

        if self.use_cnn:
            print(f"Carregando DeepFace com modelo '{model}'...")
            try:
                dummy = np.zeros((48, 48, 3), dtype=np.uint8)
                _ = DeepFace.analyze(dummy, actions=['emotion'],
                                     enforce_detection=False,
                                     silent=True)
                print(f"DeepFace carregado com sucesso!")
            except:
                print("Inicializando DeepFace...")

    def detect_with_deepface(self, frame):
        """Detecta emoções usando DeepFace"""
        if not self.use_cnn:
            return None

        try:
            actions = ['emotion']

            results = DeepFace.analyze(
                frame,
                actions=actions,
                enforce_detection=False,
                silent=True,
                detector_backend='retinaface'
            )

            if isinstance(results, list):
                result = results[0]
            else:
                result = results

            emotion_scores = result.get('emotion', {})

            mapped_scores = {}
            for df_emotion, score in emotion_scores.items():
                our_emotion = self.DEEPFACE_EMOTION_MAP.get(df_emotion.lower(), df_emotion)
                mapped_scores[our_emotion] = score / 100.0

            return mapped_scores

        except Exception as e:
            return None

    def combine_predictions(self, rule_scores: Dict[str, float],
                            cnn_scores: Dict[str, float] = None,
                            alpha: float = 0.7) -> Dict[str, float]:
        """Combina predições das regras com DeepFace"""
        if cnn_scores is None or not self.use_cnn:
            return rule_scores

        combined = {}
        all_emotions = set(rule_scores.keys()) | set(cnn_scores.keys())

        for emotion in all_emotions:
            rule_score = rule_scores.get(emotion, 0)
            cnn_score = cnn_scores.get(emotion, 0)

            combined[emotion] = alpha * cnn_score + (1 - alpha) * rule_score

            if rule_score > 0.5 and cnn_score > 0.5:
                combined[emotion] *= 1.3
                combined[emotion] = min(combined[emotion], 1.0)

            if abs(rule_score - cnn_score) > 0.5:
                combined[emotion] *= 0.8

        return combined


# ================= DETECTOR PRINCIPAL =================
class EnhancedMicroExpressionDetector:
    """Detector melhorado para múltiplos rostos"""

    def __init__(self, fps=30, use_cnn=True, model='emotion'):
        self.fps = fps
        self.deepface_detector = DeepFaceEmotionDetector(
            use_cnn=use_cnn,
            model=model
        )

        self.va_converter = ValenceArousalConverter()

        # Estado por rosto
        self.face_states = {}  # Dict[face_id -> EmotionState]
        self.baseline = {}  # Dict[face_id -> baseline blendshapes]
        self.baseline_frames = {}  # Dict[face_id -> deque of blendshapes]

        # Detecção de rosto
        self.cnn_prediction_cache = {}  # Dict[face_id -> (predictions, demographics, timestamp)]
        self.CNN_UPDATE_INTERVAL = 0.8

        self.frame_count = 0
        self.last_face_detection_time = {}

    def initialize_face(self, face_id: int):
        """Inicializa dados para um rosto novo"""
        if face_id not in self.face_states:
            self.face_states[face_id] = EmotionState()
            self.baseline_frames[face_id] = deque(maxlen=int(self.fps * 2))
            self.cnn_prediction_cache[face_id] = (None, None, 0)
            self.last_face_detection_time[face_id] = time.time()
            print(f"[INFO] Novo rosto detectado: ID {face_id}")

    def update_baseline(self, face_id: int, blendshapes: Dict[str, float]):
        """Atualiza o baseline com média móvel"""
        self.initialize_face(face_id)

        self.baseline_frames[face_id].append(blendshapes)

        if len(self.baseline_frames[face_id]) > 30:
            self.baseline[face_id] = {}
            for key in blendshapes.keys():
                values = [frame[key] for frame in self.baseline_frames[face_id]]
                self.baseline[face_id][key] = np.mean(values)

    def calculate_rule_scores(self, face_id: int, blendshapes: Dict[str, float]) -> Dict[str, float]:
        """Calcula scores baseados em regras"""
        if face_id not in self.baseline or self.baseline[face_id] is None:
            self.update_baseline(face_id, blendshapes)
            return {'neutral': 1.0}

        scores = {}
        baseline = self.baseline[face_id]

        for emotion, profile in self.deepface_detector.EMOTION_PROFILES.items():
            score = 0
            primary_count = 0
            primary_total = len(profile['primary'])

            for blend, threshold in profile['primary'].items():
                if blend in blendshapes:
                    delta = blendshapes[blend] - baseline.get(blend, 0)
                    if delta > threshold:
                        score += delta * 2.5
                        primary_count += 1
                    elif delta > threshold * 0.5:
                        score += delta * 1.5
                        primary_count += 0.5

            for blend, threshold in profile.get('secondary', {}).items():
                if blend in blendshapes:
                    delta = blendshapes[blend] - baseline.get(blend, 0)
                    if delta > threshold:
                        score += delta * 1.2
                    elif delta > threshold * 0.5:
                        score += delta * 0.8

            expected = primary_total + len(profile.get('secondary', {}))
            if expected > 0:
                score = score / expected

            score *= profile['weight']

            if primary_count < primary_total * 0.3:
                score *= 0.6
            elif primary_count < primary_total * 0.5:
                score *= 0.8

            if profile.get('asymmetric', False):
                asymmetry = self.calculate_asymmetry(blendshapes)
                if asymmetry < 0.2:
                    score *= 0.3
                elif asymmetry < 0.25:
                    score *= 0.7

            scores[emotion] = score

        max_score = max(scores.values(), default=0)
        scores['neutral'] = max(0, 1.0 - max_score * 1.2)

        return scores

    def calculate_asymmetry(self, blendshapes: Dict[str, float]) -> float:
        """Calcula assimetria facial"""
        pairs = [
            ('mouthSmileLeft', 'mouthSmileRight'),
            ('eyeBlinkLeft', 'eyeBlinkRight'),
            ('browDownLeft', 'browDownRight'),
            ('cheekSquintLeft', 'cheekSquintRight'),
        ]

        asymmetry_scores = []
        for left, right in pairs:
            if left in blendshapes and right in blendshapes:
                diff = abs(blendshapes[left] - blendshapes[right])
                asymmetry_scores.append(diff)

        return np.mean(asymmetry_scores) if asymmetry_scores else 0

    def process_face(self, face_id: int, blendshapes: Dict[str, float],
                     frame=None) -> FaceData:
        """
        Processa um rosto e retorna FaceData

        Returns:
            FaceData com todas as informações do rosto
        """
        current_time = time.time()
        self.initialize_face(face_id)
        self.last_face_detection_time[face_id] = current_time

        if self.face_states[face_id] is None or len(self.baseline_frames.get(face_id, [])) < 60:
            self.update_baseline(face_id, blendshapes)
            return None

        # Obter predição DeepFace (cached)
        cnn_scores = None

        if frame is not None and self.deepface_detector.use_cnn:
            cached_scores, cache_time = self.cnn_prediction_cache.get(
                face_id, (None, 0)
            )

            if current_time - cache_time > self.CNN_UPDATE_INTERVAL:
                cnn_scores = self.deepface_detector.detect_with_deepface(frame)
                self.cnn_prediction_cache[face_id] = (cnn_scores, current_time)
            else:
                cnn_scores = cached_scores

        # Calcular scores de emoções
        rule_scores = self.calculate_rule_scores(face_id, blendshapes)

        if cnn_scores:
            emotion_scores = self.deepface_detector.combine_predictions(
                rule_scores, cnn_scores, alpha=0.7
            )
            self.face_states[face_id].model_prediction = cnn_scores
        else:
            emotion_scores = rule_scores
            self.face_states[face_id].model_prediction = None

        # Conversão para Valence-Arousal
        valence, arousal = self.va_converter.convert_categorical_to_va(emotion_scores)
        valence_bs, arousal_bs = self.va_converter.convert_blendshapes_to_va(blendshapes)

        if cnn_scores:
            valence = 0.7 * valence + 0.3 * valence_bs
            arousal = 0.7 * arousal + 0.3 * arousal_bs
        else:
            valence = 0.5 * valence + 0.5 * valence_bs
            arousal = 0.5 * arousal + 0.5 * arousal_bs

        self.face_states[face_id].valence = valence
        self.face_states[face_id].arousal = arousal

        self.face_states[face_id].valence_history.append(valence)
        self.face_states[face_id].arousal_history.append(arousal)

        if len(self.face_states[face_id].valence_history) > 100:
            self.face_states[face_id].valence_history.pop(0)
        if len(self.face_states[face_id].arousal_history) > 100:
            self.face_states[face_id].arousal_history.pop(0)

        # Emoção dominante
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        confidence = emotion_scores[dominant_emotion]

        self.face_states[face_id].current_emotion = dominant_emotion
        self.face_states[face_id].confidence = confidence
        self.face_states[face_id].emotion_history.append(dominant_emotion)

        # Preparar blendshapes com nomes
        blendshapes_named = {}
        for i, (name, value) in enumerate(blendshapes.items()):
            blendshapes_named[name] = value

        # Criar FaceData
        face_data = FaceData(
            face_id=face_id,
            blendshapes=blendshapes_named,
            emotion=dominant_emotion,
            emotion_confidence=confidence,
            valence=valence,
            arousal=arousal,
            timestamp=current_time
        )

        return face_data

    def process_frame(self, blendshapes_list: List[Tuple[int, Dict[str, float]]],
                      frame=None) -> DetectionOutput:
        """
        Processa um frame com múltiplos rostos

        Args:
            blendshapes_list: Lista de tuplas (face_id, blendshapes_dict)
            frame: Frame da câmera (opcional, para DeepFace)

        Returns:
            DetectionOutput com dados de todos os rostos detectados
        """
        self.frame_count += 1
        current_time = time.time()

        detected_faces = []
        detected_face_ids = set()

        for face_id, blendshapes in blendshapes_list:
            detected_face_ids.add(face_id)
            face_data = self.process_face(face_id, blendshapes, frame)

            if face_data is not None:
                detected_faces.append(face_data)

        # Limpar faces que não foram detectadas há muito tempo
        self._cleanup_old_faces(current_time)

        return DetectionOutput(
            frame_number=self.frame_count,
            timestamp=current_time,
            detected_faces=detected_faces,
            total_faces=len(detected_faces)
        )

    def _cleanup_old_faces(self, current_time: float, timeout: float = 5.0):
        """Remove rostos não detectados há mais de timeout segundos"""
        faces_to_remove = []

        for face_id, last_time in self.last_face_detection_time.items():
            if current_time - last_time > timeout:
                faces_to_remove.append(face_id)

        for face_id in faces_to_remove:
            if face_id in self.face_states:
                del self.face_states[face_id]
            if face_id in self.baseline:
                del self.baseline[face_id]
            if face_id in self.baseline_frames:
                del self.baseline_frames[face_id]
            if face_id in self.cnn_prediction_cache:
                del self.cnn_prediction_cache[face_id]
            print(f"[INFO] Rosto ID {face_id} removido do rastreamento")


# ================= VISUALIZAÇÃO =================

FACE_CONNECTIONS = [
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389),
    (389, 356), (356, 454), (454, 323), (323, 361), (361, 340), (340, 346),
    (346, 347), (347, 348), (348, 349), (349, 350), (350, 451), (451, 452),
    (452, 453), (453, 464), (464, 435), (435, 410), (410, 287), (287, 273),
    (273, 335), (335, 406), (406, 313), (313, 18), (18, 83), (83, 182),
    (182, 106), (106, 43), (43, 57), (57, 186), (186, 92), (92, 165),
    (165, 167), (167, 164), (164, 393), (393, 391), (391, 322), (322, 270),
    (270, 269), (269, 267), (267, 271), (271, 272), (272, 278), (278, 279),
    (279, 280), (280, 281), (281, 282), (282, 283), (283, 284),
    (33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154),
    (154, 155), (155, 133), (133, 173), (173, 157), (157, 158), (158, 159),
    (159, 160), (160, 161), (161, 246), (246, 33),
    (263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381),
    (381, 382), (382, 362), (362, 398), (398, 384), (384, 385), (385, 386),
    (386, 387), (387, 388), (388, 466), (466, 263),
    (61, 84), (84, 17), (17, 314), (314, 405), (405, 320), (320, 307),
    (307, 375), (375, 321), (321, 308), (308, 324), (324, 318), (318, 402),
    (402, 317), (317, 14), (14, 87), (87, 178), (178, 88), (88, 95),
    (95, 78), (78, 191), (191, 80), (80, 81), (81, 82), (82, 13),
    (13, 312), (312, 311), (311, 310), (310, 415), (415, 308),
    (1, 2), (2, 5), (5, 4), (4, 6), (6, 168), (168, 8), (8, 55), (55, 285),
    (285, 55), (55, 8), (8, 193), (193, 168), (168, 417), (417, 351),
    (351, 419), (419, 248), (248, 281), (281, 275), (275, 305), (305, 4)
]


def draw_facial_landmarks(image, face_landmarks, emotion_state=None):
    """Desenha a malha facial"""
    height, width = image.shape[:2]

    emotion_colors = {
        'happiness': (0, 255, 0),
        'surprise': (255, 255, 0),
        'sadness': (255, 0, 0),
        'anger': (0, 0, 255),
        'fear': (255, 0, 255),
        'disgust': (0, 128, 255),
        'contempt': (128, 0, 128),
        'neutral': (200, 200, 200)
    }

    if emotion_state and emotion_state.current_emotion in emotion_colors:
        base_color = emotion_colors[emotion_state.current_emotion]
        intensity = emotion_state.confidence
        connection_color = tuple(int(c * (0.3 + 0.7 * intensity)) for c in base_color)
    else:
        connection_color = (200, 200, 200)

    for connection in FACE_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx < len(face_landmarks) and end_idx < len(face_landmarks):
            start_point = face_landmarks[start_idx]
            end_point = face_landmarks[end_idx]

            x1 = int(start_point.x * width)
            y1 = int(start_point.y * height)
            x2 = int(end_point.x * width)
            y2 = int(end_point.y * height)

            cv2.line(image, (x1, y1), (x2, y2), connection_color, 1)

    landmark_color = (0, 255, 0)
    for landmark in face_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(image, (x, y), 1, landmark_color, -1)


def draw_face_info(image, face_data: FaceData, position_y: int = 10):
    """Desenha informações de um rosto na tela"""
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Background
    overlay = image.copy()
    panel_height = 150
    cv2.rectangle(overlay, (10, position_y), (400, position_y + panel_height),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    cv2.rectangle(image, (10, position_y), (400, position_y + panel_height),
                  (255, 255, 255), 2)

    # Título
    cv2.putText(image, f"Face ID: {face_data.face_id}",
                (20, position_y + 25),
                font, 0.6, (0, 255, 255), 2)

    y_offset = position_y + 50

    # Emoção
    emotion_color = (0, 255, 0) if face_data.emotion_confidence > 0.6 else (0, 255, 255)
    cv2.putText(image, f"Emotion: {face_data.emotion.upper()}",
                (20, y_offset), font, 0.5, emotion_color, 1)
    y_offset += 25

    # Confiança
    cv2.putText(image, f"Confidence: {face_data.emotion_confidence:.1%}",
                (20, y_offset), font, 0.45, (255, 255, 255), 1)
    y_offset += 25

    # Valence e Arousal
    va_text = f"V: {face_data.valence:+.2f} | A: {face_data.arousal:+.2f}"
    cv2.putText(image, va_text, (20, y_offset), font, 0.4, (100, 200, 255), 1)


def draw_blendshapes_panel(image, blendshapes: Dict[str, float], top_n: int = 10):
    """Desenha as top N blendshapes"""
    font = cv2.FONT_HERSHEY_SIMPLEX

    panel_width = 350
    panel_height = 320
    x_start = image.shape[1] - panel_width - 10
    y_start = 10

    overlay = image.copy()
    cv2.rectangle(overlay, (x_start, y_start),
                  (x_start + panel_width, y_start + panel_height),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)

    cv2.rectangle(image, (x_start, y_start),
                  (x_start + panel_width, y_start + panel_height),
                  (255, 255, 255), 2)

    cv2.putText(image, "TOP 10 BLENDSHAPES",
                (x_start + 10, y_start + 25),
                font, 0.5, (0, 255, 255), 2)

    sorted_blendshapes = sorted(blendshapes.items(),
                                key=lambda x: x[1],
                                reverse=True)[:top_n]

    y_offset = y_start + 50
    bar_width_max = 200

    for i, (name, value) in enumerate(sorted_blendshapes):
        if value > 0.6:
            color = (0, 255, 0)
        elif value > 0.3:
            color = (0, 255, 255)
        else:
            color = (255, 255, 255)

        display_name = name[:20] if len(name) > 20 else name

        text = f"{i + 1}. {display_name}"
        cv2.putText(image, text,
                    (x_start + 10, y_offset),
                    font, 0.35, color, 1)

        cv2.putText(image, f"{value:.2%}",
                    (x_start + 230, y_offset),
                    font, 0.35, color, 1)

        bar_length = int(value * bar_width_max)
        bar_y = y_offset + 5

        cv2.rectangle(image,
                      (x_start + 10, bar_y),
                      (x_start + 10 + bar_width_max, bar_y + 8),
                      (50, 50, 50), -1)

        if bar_length > 0:
            cv2.rectangle(image,
                          (x_start + 10, bar_y),
                          (x_start + 10 + bar_length, bar_y + 8),
                          color, -1)

        y_offset += 28

    cv2.putText(image, f"Total: {len(blendshapes)}",
                (x_start + 10, y_start + panel_height - 10),
                font, 0.35, (150, 150, 150), 1)


# ================= MAIN =================
def main():
    print("=" * 70)
    print("MULTI-FACE EMOTION DETECTOR")
    print("=" * 70)

    use_cnn = True

    if HAS_DEEPFACE:
        response = input("\nUse DeepFace CNN for better accuracy? (Y/n): ").lower()
        use_cnn = response != 'n'

    # Configurar MediaPipe
    MODEL_PATH = "face_landmarker.task"
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=10  # Detectar até 10 rostos
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Inicializar detector
    emotion_detector = EnhancedMicroExpressionDetector(
        fps=30,
        use_cnn=use_cnn
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n" + "=" * 70)
    print("CONTROLS:")
    print("  [C] - Toggle CNN detection")
    print("  [S] - Save output to JSON")
    print("  [ESC] - Exit")
    print("=" * 70 + "\n")

    frame_count = 0
    all_outputs = []

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            frame_count += 1

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = detector.detect(mp_image)

            # Processar múltiplos rostos
            blendshapes_list = []
            face_landmarks_list = []

            if result.face_landmarks:
                for face_idx, face_landmarks in enumerate(result.face_landmarks):
                    if result.face_blendshapes and face_idx < len(result.face_blendshapes):
                        blendshapes_dict = {b.category_name: b.score
                                            for b in result.face_blendshapes[face_idx]}

                        blendshapes_list.append((face_idx, blendshapes_dict))
                        face_landmarks_list.append((face_idx, face_landmarks))

            # Processar detecção
            if blendshapes_list:
                detection_output = emotion_detector.process_frame(
                    blendshapes_list,
                    frame=frame
                )

                all_outputs.append(detection_output)

                # Visualização
                for face_idx, face_landmarks in face_landmarks_list:
                    face_data = next((f for f in detection_output.detected_faces
                                      if f.face_id == face_idx), None)

                    if face_data:
                        draw_facial_landmarks(frame, face_landmarks,
                                              emotion_detector.face_states.get(face_idx))
                        draw_face_info(frame, face_data, position_y=10 + (face_idx * 160))

                        if face_idx == 0:  # Mostrar blendshapes do primeiro rosto
                            draw_blendshapes_panel(frame, face_data.blendshapes, top_n=10)

                # Info de captura
                status_text = f"Faces: {detection_output.total_faces} | Frame: {detection_output.frame_number}"
                cv2.putText(frame, status_text, (10, frame.shape[0] - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Print no console
                if frame_count % 30 == 0:  # A cada segundo (30 fps)
                    print(f"\n[Frame {detection_output.frame_number}] "
                          f"Detected {detection_output.total_faces} face(s)")
                    for face in detection_output.detected_faces:
                        print(f"  Face {face.face_id}: {face.emotion} "
                              f"({face.emotion_confidence:.1%})")

            else:
                cv2.putText(frame, "No faces detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Instruções
            cv2.putText(frame, "[ESC] Exit | [C] CNN | [S] Save JSON",
                        (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Multi-Face Emotion Detector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('c'):
                if HAS_DEEPFACE:
                    use_cnn = not use_cnn
                    emotion_detector = EnhancedMicroExpressionDetector(
                        fps=30,
                        use_cnn=use_cnn
                    )
                    print(f"\nSwitched to: {'DeepFace+Rules' if use_cnn else 'Rules Only'}")
            elif key == ord('s'):
                # Salvar output em JSON
                output_file = f"emotion_detection_output_{int(time.time())}.json"
                with open(output_file, 'w') as f:
                    json.dump([out.to_dict() for out in all_outputs], f, indent=2)
                print(f"\n[SAVED] Output salvo em: {output_file}")
                print(f"Total frames capturados: {len(all_outputs)}")

    finally:
        print("\n" + "=" * 70)
        print("SESSION SUMMARY")
        print("=" * 70)
        print(f"Total frames processados: {frame_count}")
        print(f"Total outputs capturados: {len(all_outputs)}")

        if all_outputs:
            total_faces_detected = sum(out.total_faces for out in all_outputs)
            print(f"Total faces detectados: {total_faces_detected}")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()