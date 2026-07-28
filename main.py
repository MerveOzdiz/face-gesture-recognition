import math
import os
import pickle
import shutil
import sys
import time
import urllib.request
from collections import Counter, deque
from datetime import datetime

# MediaPipe'in istege bagli internet gunlukleme uyarilarini azaltir.
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# DOSYA YOLLARI
# ============================================================
FACE_DETECTOR_MODEL = os.path.join("models", "blaze_face_short_range.tflite")
FACE_LANDMARKER_MODEL = os.path.join("models", "face_landmarker.task")
GESTURE_MODEL = os.path.join("models", "gesture_recognizer.task")
POSE_MODEL = os.path.join("models", "pose_landmarker_lite.task")
DATASET_DIR = "dataset"
TRAINED_FACE_MODEL = os.path.join("trainer", "face_model.yml")
LABELS_FILE = os.path.join("trainer", "labels.pkl")
FRESH_TEST_MARKER = os.path.join("trainer", ".fresh_registration_test_ready")

MODEL_DOWNLOADS = {
    FACE_DETECTOR_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_detector/blaze_face_short_range/float16/latest/"
        "blaze_face_short_range.tflite"
    ),
    FACE_LANDMARKER_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/"
        "face_landmarker.task"
    ),
    GESTURE_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "gesture_recognizer/gesture_recognizer/float16/1/"
        "gesture_recognizer.task"
    ),
    POSE_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/"
        "pose_landmarker_lite.task"
    ),
}



# ============================================================
# AYARLAR
# ============================================================
FACE_DISTANCE_THRESHOLD = 67.0
ANALYSIS_INTERVAL = 3
UNKNOWN_FRAME_LIMIT = 8
STABLE_FRAME_LIMIT = 3
MOTION_HISTORY_LENGTH = 12
REGISTRATION_SAMPLE_COUNT = 30
FACE_IMAGE_SIZE = (200, 200)
REGISTRATION_CAPTURE_INTERVAL = 3

GESTURE_NAMES = {
    "None": "Algilanmadi",
    "Unknown": "Bilinmeyen Hareket",
    "Closed_Fist": "Yumruk",
    "Open_Palm": "Acik El / Dur",
    "Pointing_Up": "Yukari Isaret",
    "Thumb_Down": "Basparmak Asagi",
    "Thumb_Up": "Basparmak Yukari",
    "Victory": "Zafer Isareti",
    "ILoveYou": "Seni Seviyorum Isareti",
}


# ============================================================
# KARAR SABITLEME VE HAREKET HAFIZASI
# ============================================================
class StableValue:
    """Bir deger art arda gorulmeden paneli degistirmez."""

    def __init__(self, initial_value, required_frames=STABLE_FRAME_LIMIT):
        self.value = initial_value
        self.candidate = initial_value
        self.candidate_count = 0
        self.required_frames = required_frames

    def update(self, new_value):
        if not new_value:
            return self.value

        if new_value == self.value:
            self.candidate = new_value
            self.candidate_count = 0
            return self.value

        if new_value == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate = new_value
            self.candidate_count = 1

        if self.candidate_count >= self.required_frames:
            self.value = self.candidate
            self.candidate_count = 0

        return self.value


class MotionMemory:
    def __init__(self):
        self.left_wrist_x = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.right_wrist_x = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.left_wrist_y = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.right_wrist_y = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.shoulder_width = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.body_center_x = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.face_yaw = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.face_pitch = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.face_scale = deque(maxlen=MOTION_HISTORY_LENGTH)
        self.left_finger_counts = deque(maxlen=7)
        self.right_finger_counts = deque(maxlen=7)
        self.hand_action_value = ""
        self.hand_action_until = 0.0
        self.previous_left_eye_closed = False
        self.previous_right_eye_closed = False
        self.both_eyes_closed_since = None
        self.blink_times = deque(maxlen=6)
        self.eye_event_value = "Gozler Acik"
        self.eye_event_until = 0.0
        self.expression_history = deque(maxlen=7)
        self.face_action_history = deque(maxlen=7)
        self.body_history = deque(maxlen=7)

    def clear_missing_pose(self):
        if len(self.shoulder_width) > 2:
            self.shoulder_width.popleft()



# ============================================================
# GENEL YARDIMCILAR
# ============================================================
def check_required_files():
    os.makedirs("models", exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs("trainer", exist_ok=True)

    missing_models = [
        model_path
        for model_path in MODEL_DOWNLOADS
        if not os.path.exists(model_path)
    ]

    if missing_models:
        print("\nGerekli MediaPipe model dosyalari ilk kez indiriliyor...")
        print("Bu islem yalnizca ilk calistirmada yapilir.\n")

        for model_path in missing_models:
            model_url = MODEL_DOWNLOADS[model_path]
            temporary_path = model_path + ".download"

            try:
                print(f"Indiriliyor: {os.path.basename(model_path)}")
                urllib.request.urlretrieve(model_url, temporary_path)
                os.replace(temporary_path, model_path)
            except Exception as error:
                if os.path.exists(temporary_path):
                    try:
                        os.remove(temporary_path)
                    except OSError:
                        pass

                print("\nHATA: Model dosyasi indirilemedi:")
                print(os.path.basename(model_path))
                print(error)
                print("\nInternet baglantisini kontrol edip tekrar python main.py calistirin.")
                sys.exit(1)

        print("\nTum model dosyalari hazir.\n")

    if not hasattr(cv2, "face"):
        print("\nHATA: OpenCV face modulu bulunamadi.")
        print("Asagidaki komutu calistirin:")
        print("pip install opencv-contrib-python mediapipe numpy")
        sys.exit(1)


def open_camera():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    return camera



def prepare_fresh_registration_test():
    """Yeni proje klasorlerini hazirlar; mevcut yeni kayitlari silmez."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(TRAINED_FACE_MODEL), exist_ok=True)
    return False


def load_face_recognizer():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    label_map = {}

    if os.path.exists(TRAINED_FACE_MODEL) and os.path.exists(LABELS_FILE):
        try:
            recognizer.read(TRAINED_FACE_MODEL)
            with open(LABELS_FILE, "rb") as labels_file:
                label_map = pickle.load(labels_file)
        except (cv2.error, OSError, EOFError, pickle.PickleError):
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            label_map = {}

    return recognizer, label_map


def category_scores(categories):
    return {
        item.category_name: float(item.score)
        for item in categories
        if item.category_name
    }


def average_score(scores, left_name, right_name):
    return (scores.get(left_name, 0.0) + scores.get(right_name, 0.0)) / 2.0


def distance_2d(point_a, point_b):
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def angle_degrees(point_a, point_b, point_c):
    """B noktasindaki aciyi derece olarak hesaplar."""
    vector_1 = (point_a.x - point_b.x, point_a.y - point_b.y)
    vector_2 = (point_c.x - point_b.x, point_c.y - point_b.y)
    length_1 = math.hypot(*vector_1)
    length_2 = math.hypot(*vector_2)
    if length_1 < 1e-6 or length_2 < 1e-6:
        return 180.0
    cosine = (vector_1[0] * vector_2[0] + vector_1[1] * vector_2[1]) / (length_1 * length_2)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def landmark_visible(landmark, minimum_visibility=0.45):
    return getattr(landmark, "visibility", 1.0) >= minimum_visibility


def oscillation_detected(values, minimum_range=0.11, minimum_changes=2):
    if len(values) < 7:
        return False
    values = list(values)
    if max(values) - min(values) < minimum_range:
        return False

    directions = []
    for previous, current in zip(values, values[1:]):
        delta = current - previous
        if abs(delta) > 0.012:
            directions.append(1 if delta > 0 else -1)

    changes = sum(1 for a, b in zip(directions, directions[1:]) if a != b)
    return changes >= minimum_changes


def trend(values, threshold):
    if len(values) < 6:
        return 0
    first = sum(list(values)[:3]) / 3.0
    last = sum(list(values)[-3:]) / 3.0
    difference = last - first
    if difference > threshold:
        return 1
    if difference < -threshold:
        return -1
    return 0


def stable_mode(values, minimum_votes=4):
    """Son olcumlerde yeterli cogunluk varsa sonucu dondurur."""
    if not values:
        return None
    value, votes = Counter(values).most_common(1)[0]
    return value if votes >= minimum_votes else None


def analyze_eye_state(left_blink, right_blink, motion_memory):
    """Tek goz, iki goz ve art arda kirpmayi zaman icinde yorumlar."""
    now = time.time()
    left_closed = left_blink > 0.58
    right_closed = right_blink > 0.58
    both_closed = left_closed and right_closed

    previous_left = motion_memory.previous_left_eye_closed
    previous_right = motion_memory.previous_right_eye_closed
    previous_both = previous_left and previous_right

    if both_closed:
        if motion_memory.both_eyes_closed_since is None:
            motion_memory.both_eyes_closed_since = now
        duration = now - motion_memory.both_eyes_closed_since
        result = "Gozler Uzun Sure Kapali" if duration >= 0.80 else "Gozler Kapali"
        motion_memory.eye_event_value = result
        motion_memory.eye_event_until = now + 0.25

    elif previous_both:
        motion_memory.both_eyes_closed_since = None
        motion_memory.blink_times.append(now)
        recent = [value for value in motion_memory.blink_times if now - value <= 2.0]
        result = "Art Arda Goz Kirpildi" if len(recent) >= 3 else "Iki Goz Kirpildi"
        motion_memory.eye_event_value = result
        motion_memory.eye_event_until = now + 0.75

    elif left_closed and right_blink < 0.42:
        result = "Sol Goz Kirpiliyor"
        motion_memory.eye_event_value = result
        motion_memory.eye_event_until = now + 0.60

    elif right_closed and left_blink < 0.42:
        result = "Sag Goz Kirpiliyor"
        motion_memory.eye_event_value = result
        motion_memory.eye_event_until = now + 0.60

    elif left_blink > 0.38 and right_blink > 0.38:
        result = "Gozler Kisik"

    elif now < motion_memory.eye_event_until:
        result = motion_memory.eye_event_value

    else:
        result = "Gozler Acik"

    motion_memory.previous_left_eye_closed = left_closed
    motion_memory.previous_right_eye_closed = right_closed
    if not both_closed and not previous_both:
        motion_memory.both_eyes_closed_since = None

    return result


# ============================================================
# YUZ, MIMIK, BAKIS VE BAS ANALIZI
# ============================================================
def analyze_expression(face_result, motion_memory):
    """Blendshape degerlerini hassas, kurala dayali olarak yorumlar."""
    if not face_result.face_blendshapes or not face_result.face_landmarks:
        return (
            "Yuz Algilanmadi",
            "Yok",
            "Goz Algilanmadi",
            "Bakis Algilanmadi",
            "Bas Algilanmadi",
        )

    scores = category_scores(face_result.face_blendshapes[0])
    landmarks = face_result.face_landmarks[0]

    smile_left = scores.get("mouthSmileLeft", 0.0)
    smile_right = scores.get("mouthSmileRight", 0.0)
    smile = (smile_left + smile_right) / 2.0
    smile_asymmetry = abs(smile_left - smile_right)

    frown = average_score(scores, "mouthFrownLeft", "mouthFrownRight")
    brow_down = average_score(scores, "browDownLeft", "browDownRight")
    brow_outer_up = average_score(scores, "browOuterUpLeft", "browOuterUpRight")
    brow_inner_up = scores.get("browInnerUp", 0.0)
    brow_up = max(brow_inner_up, brow_outer_up)

    eye_wide = average_score(scores, "eyeWideLeft", "eyeWideRight")
    eye_squint = average_score(scores, "eyeSquintLeft", "eyeSquintRight")
    eye_blink_left = scores.get("eyeBlinkLeft", 0.0)
    eye_blink_right = scores.get("eyeBlinkRight", 0.0)

    jaw_open = scores.get("jawOpen", 0.0)
    mouth_press = average_score(scores, "mouthPressLeft", "mouthPressRight")
    mouth_pucker = scores.get("mouthPucker", 0.0)
    mouth_funnel = scores.get("mouthFunnel", 0.0)
    mouth_shrug = average_score(scores, "mouthShrugLower", "mouthShrugUpper")
    mouth_dimple = average_score(scores, "mouthDimpleLeft", "mouthDimpleRight")
    mouth_stretch = average_score(scores, "mouthStretchLeft", "mouthStretchRight")
    mouth_upper_up = average_score(scores, "mouthUpperUpLeft", "mouthUpperUpRight")
    nose_sneer = average_score(scores, "noseSneerLeft", "noseSneerRight")
    cheek_puff = scores.get("cheekPuff", 0.0)
    cheek_squint = average_score(scores, "cheekSquintLeft", "cheekSquintRight")
    mouth_left = scores.get("mouthLeft", 0.0)
    mouth_right = scores.get("mouthRight", 0.0)

    eye_status = analyze_eye_state(
        eye_blink_left,
        eye_blink_right,
        motion_memory,
    )

    look_left = average_score(scores, "eyeLookOutLeft", "eyeLookInRight")
    look_right = average_score(scores, "eyeLookInLeft", "eyeLookOutRight")
    look_up = average_score(scores, "eyeLookUpLeft", "eyeLookUpRight")
    look_down = average_score(scores, "eyeLookDownLeft", "eyeLookDownRight")

    if eye_blink_left > 0.65 and eye_blink_right > 0.65:
        gaze = "Iki Goz Kapali"
    elif look_left > 0.38 and look_left > look_right + 0.07:
        gaze = "Sola Bakiyor"
    elif look_right > 0.38 and look_right > look_left + 0.07:
        gaze = "Saga Bakiyor"
    elif look_up > 0.38:
        gaze = "Yukari Bakiyor"
    elif look_down > 0.38:
        gaze = "Asagi Bakiyor"
    else:
        gaze = "Kameraya Bakiyor"

    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose = landmarks[1]
    chin = landmarks[152]
    forehead = landmarks[10]

    eye_mid_x = (left_eye.x + right_eye.x) / 2.0
    eye_mid_y = (left_eye.y + right_eye.y) / 2.0
    eye_distance = max(abs(right_eye.x - left_eye.x), 0.01)
    face_height = max(abs(chin.y - forehead.y), 0.01)

    yaw = (nose.x - eye_mid_x) / eye_distance
    pitch = (nose.y - eye_mid_y) / face_height
    roll = math.degrees(
        math.atan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x)
    )

    motion_memory.face_yaw.append(yaw)
    motion_memory.face_pitch.append(pitch)
    motion_memory.face_scale.append(eye_distance)

    if oscillation_detected(motion_memory.face_yaw, minimum_range=0.20):
        head = "Hayir Hareketi"
    elif oscillation_detected(motion_memory.face_pitch, minimum_range=0.09):
        head = "Evet Hareketi"
    elif roll > 9:
        head = "Bas Saga Egik"
    elif roll < -9:
        head = "Bas Sola Egik"
    elif yaw > 0.17:
        head = "Bas Saga Donuk"
    elif yaw < -0.17:
        head = "Bas Sola Donuk"
    elif pitch < 0.23:
        head = "Bas Yukari"
    elif pitch > 0.39:
        head = "Bas Asagi"
    else:
        head = "Bas Duz"

    expression = "Normal"

    surprise_score = jaw_open * 0.46 + eye_wide * 0.30 + brow_up * 0.24
    fear_score = (
        eye_wide * 0.35
        + brow_inner_up * 0.25
        + mouth_stretch * 0.22
        + jaw_open * 0.18
    )
    anger_score = (
        brow_down * 0.46
        + mouth_press * 0.28
        + nose_sneer * 0.16
        + eye_squint * 0.10
    )
    disgust_score = (
        nose_sneer * 0.52
        + mouth_upper_up * 0.28
        + brow_down * 0.20
    )
    sadness_score = (
        frown * 0.48
        + brow_inner_up * 0.30
        + mouth_shrug * 0.22
    )

    if (
        surprise_score > 0.34
        and jaw_open > 0.40
        and eye_wide > 0.13
        and smile < 0.34
    ):
        expression = "Saskin"
    elif (
        fear_score > 0.34
        and eye_wide > 0.26
        and brow_inner_up > 0.20
        and smile < 0.24
    ):
        expression = "Korkmus Gibi"
    elif disgust_score > 0.27 and nose_sneer > 0.23:
        expression = "Igrenmis Gibi"
    elif anger_score > 0.28 and brow_down > 0.23:
        expression = "Sinirli Gibi"
    elif sadness_score > 0.36 and frown > 0.30:
        expression = "Cok Uzgun Gibi"
    elif sadness_score > 0.24 and (frown > 0.20 or brow_inner_up > 0.26):
        expression = "Uzgun Gibi"
    elif smile > 0.62 or (smile > 0.50 and cheek_squint > 0.25):
        expression = "Cok Mutlu"
    elif smile > 0.29:
        expression = "Mutlu"
    elif eye_squint > 0.34 and brow_down > 0.13 and jaw_open < 0.25:
        expression = "Supheci Gibi"
    elif mouth_press > 0.33 or mouth_stretch > 0.40:
        expression = "Gergin Gibi"

    face_action = "Notr Ifade"

    if eye_blink_left > 0.62 and eye_blink_right < 0.42:
        face_action = "Sol Goz Kirpiliyor"
    elif eye_blink_right > 0.62 and eye_blink_left < 0.42:
        face_action = "Sag Goz Kirpiliyor"
    elif eye_blink_left > 0.62 and eye_blink_right > 0.62:
        face_action = "Iki Goz Kapali"
    elif cheek_puff > 0.42:
        face_action = "Yanaklar Sisirilmis"
    elif mouth_pucker > 0.45 or mouth_funnel > 0.47:
        face_action = "Dudaklar Buzulmus"
    elif jaw_open > 0.43:
        face_action = "Agiz Acik"
    elif smile > 0.30:
        face_action = "Gulumsuyor"
    elif smile_asymmetry > 0.28 and max(smile_left, smile_right) > 0.34:
        face_action = "Tek Tarafli Gulumsuyor"
    elif nose_sneer > 0.27:
        face_action = "Burun Kiristirilmis"
    elif brow_down > 0.28:
        face_action = "Kaslar Catilmis"
    elif brow_up > 0.35:
        face_action = "Kaslar Kalkmis"
    elif eye_squint > 0.35:
        face_action = "Gozler Kisilmis"
    elif mouth_press > 0.34:
        face_action = "Dudaklar Sikilmis"
    elif abs(mouth_left - mouth_right) > 0.32:
        face_action = "Agiz Tek Tarafa Cekilmis"
    elif mouth_dimple > 0.35:
        face_action = "Agiz Kenarlari Gerilmis"

    scale_direction = trend(motion_memory.face_scale, threshold=0.012)
    if face_action == "Notr Ifade":
        if scale_direction > 0:
            face_action = "Kameraya Yaklasiyor"
        elif scale_direction < 0:
            face_action = "Kameradan Uzaklasiyor"

    motion_memory.expression_history.append(expression)
    motion_memory.face_action_history.append(face_action)

    stable_expression = stable_mode(
        motion_memory.expression_history,
        minimum_votes=2,
    )
    stable_action = stable_mode(
        motion_memory.face_action_history,
        minimum_votes=2,
    )

    return (
        stable_expression or expression,
        stable_action or face_action,
        eye_status,
        gaze,
        head,
    )


# ============================================================
# EL, PARMAK VE DINAMIK EL HAREKETI ANALIZI
# ============================================================
def count_fingers(hand_landmarks, handedness_name):
    """Parmaklari eklem acisi ve avuca uzaklikla sayar."""
    if len(hand_landmarks) < 21:
        return 0

    wrist = hand_landmarks[0]
    palm_center = hand_landmarks[9]
    palm_size = max(distance_2d(wrist, palm_center), 0.02)

    thumb_angle = angle_degrees(
        hand_landmarks[2],
        hand_landmarks[3],
        hand_landmarks[4],
    )
    thumb_to_palm = distance_2d(hand_landmarks[4], palm_center) / palm_size
    thumb_to_index_base = (
        distance_2d(hand_landmarks[4], hand_landmarks[5]) / palm_size
    )

    thumb_open = (
        thumb_angle > 130
        and thumb_to_palm > 0.72
        and thumb_to_index_base > 0.48
    )

    count = 1 if thumb_open else 0

    for mcp_index, pip_index, dip_index, tip_index in [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]:
        pip_angle = angle_degrees(
            hand_landmarks[mcp_index],
            hand_landmarks[pip_index],
            hand_landmarks[tip_index],
        )
        dip_angle = angle_degrees(
            hand_landmarks[pip_index],
            hand_landmarks[dip_index],
            hand_landmarks[tip_index],
        )
        tip_distance = distance_2d(hand_landmarks[tip_index], wrist) / palm_size
        pip_distance = distance_2d(hand_landmarks[pip_index], wrist) / palm_size

        extended = (
            pip_angle > 143
            and dip_angle > 135
            and tip_distance > pip_distance + 0.09
        )
        if extended:
            count += 1

    return max(0, min(5, count))


def custom_hand_shape(hand_landmarks):
    if len(hand_landmarks) < 21:
        return ""

    palm_size = max(distance_2d(hand_landmarks[0], hand_landmarks[9]), 0.02)
    thumb_index = distance_2d(hand_landmarks[4], hand_landmarks[8]) / palm_size
    index_middle = distance_2d(hand_landmarks[8], hand_landmarks[12]) / palm_size

    extended = {
        "index": angle_degrees(hand_landmarks[5], hand_landmarks[6], hand_landmarks[8]) > 154,
        "middle": angle_degrees(hand_landmarks[9], hand_landmarks[10], hand_landmarks[12]) > 154,
        "ring": angle_degrees(hand_landmarks[13], hand_landmarks[14], hand_landmarks[16]) > 154,
        "little": angle_degrees(hand_landmarks[17], hand_landmarks[18], hand_landmarks[20]) > 154,
    }

    if thumb_index < 0.30 and extended["middle"] and extended["ring"]:
        return "OK Isareti"

    if extended["index"] and not extended["middle"] and not extended["ring"] and not extended["little"]:
        return "Tek Parmakla Isaret"

    if extended["index"] and extended["middle"] and not extended["ring"] and not extended["little"]:
        return "Iki Parmak / Zafer"

    if extended["index"] and extended["little"] and not extended["middle"] and not extended["ring"]:
        return "Rock Isareti"

    if index_middle < 0.18 and extended["index"] and extended["middle"]:
        return "Parmaklar Birlesik"

    return ""


def analyze_gesture(gesture_result, motion_memory):
    """El hareketini kararlı biçimde analiz eder.

    Dinamik hareket algılandığında kısa süre ekranda tutulur.
    Parmak sayısı yalnızca el yeterince sabitken ve son ölçümlerde
    çoğunluk oluştuğunda değiştirilir.
    """
    now = time.time()

    if not gesture_result.hand_landmarks:
        if now < motion_memory.hand_action_until:
            return motion_memory.hand_action_value
        motion_memory.left_finger_counts.clear()
        motion_memory.right_finger_counts.clear()
        return "El Algilanmadi"

    ready_results = []
    custom_results = []
    finger_results = []
    waving_results = []
    hand_is_moving = False

    for hand_index, landmarks in enumerate(gesture_result.hand_landmarks):
        handedness_name = "Unknown"
        if hand_index < len(gesture_result.handedness) and gesture_result.handedness[hand_index]:
            handedness_name = gesture_result.handedness[hand_index][0].category_name

        wrist = landmarks[0]
        if handedness_name == "Left":
            x_history = motion_memory.left_wrist_x
            y_history = motion_memory.left_wrist_y
            finger_history = motion_memory.left_finger_counts
            hand_label = "Sol"
        else:
            x_history = motion_memory.right_wrist_x
            y_history = motion_memory.right_wrist_y
            finger_history = motion_memory.right_finger_counts
            hand_label = "Sag"

        x_history.append(wrist.x)
        y_history.append(wrist.y)

        recent_x = list(x_history)[-5:]
        recent_y = list(y_history)[-5:]
        x_range = max(recent_x) - min(recent_x) if len(recent_x) >= 3 else 0.0
        y_range = max(recent_y) - min(recent_y) if len(recent_y) >= 3 else 0.0
        this_hand_moving = x_range > 0.045 or y_range > 0.045
        hand_is_moving = hand_is_moving or this_hand_moving

        if oscillation_detected(x_history, minimum_range=0.085, minimum_changes=2):
            waving_results.append(f"{hand_label} El Salliyor")

        raw_finger_count = count_fingers(landmarks, handedness_name)

        ready_name = ""
        ready_score = 0.0
        if hand_index < len(gesture_result.gestures) and gesture_result.gestures[hand_index]:
            best = gesture_result.gestures[hand_index][0]
            ready_name = best.category_name
            ready_score = float(best.score)

        # Hazir modelin cok guvenli acik avuc/yumruk sonucu parmak sayisini destekler.
        if ready_name == "Open_Palm" and ready_score >= 0.55:
            raw_finger_count = 5
        elif ready_name == "Closed_Fist" and ready_score >= 0.60:
            raw_finger_count = 0

        if not this_hand_moving:
            finger_history.append(raw_finger_count)

        stable_count = stable_mode(finger_history, minimum_votes=4)
        if stable_count is not None:
            finger_results.append(f"{stable_count} Parmak")

        custom_shape = custom_hand_shape(landmarks)
        if custom_shape and not this_hand_moving:
            custom_results.append(custom_shape)

        if ready_score >= 0.68 and not this_hand_moving:
            ready_gesture = GESTURE_NAMES.get(ready_name, ready_name)
            if ready_gesture not in {
                "Algilanmadi",
                "Bilinmeyen Hareket",
            }:
                ready_results.append(ready_gesture)

    if len(gesture_result.hand_landmarks) == 2:
        first_hand = gesture_result.hand_landmarks[0]
        second_hand = gesture_result.hand_landmarks[1]
        palm_scale = max(
            (distance_2d(first_hand[0], first_hand[9]) +
             distance_2d(second_hand[0], second_hand[9])) / 2.0,
            0.02,
        )
        wrists_close = distance_2d(first_hand[0], second_hand[0]) / palm_scale < 1.20
        fingertips_close = distance_2d(first_hand[8], second_hand[8]) / palm_scale < 0.70
        thumbs_close = distance_2d(first_hand[4], second_hand[4]) / palm_scale < 0.70

        palms_close = distance_2d(first_hand[9], second_hand[9]) / palm_scale < 1.00
        wrists_high = first_hand[0].y < 0.48 and second_hand[0].y < 0.48

        if not hand_is_moving:
            if fingertips_close and thumbs_close:
                custom_results = ["Kalp Benzeri Isaret"]
            elif palms_close and wrists_close:
                custom_results = ["Eller Birlesik / Dua"]
            elif wrists_high:
                custom_results = ["Iki El Yukarida"]

    if waving_results:
        value = " / ".join(dict.fromkeys(waving_results))
        motion_memory.hand_action_value = value
        motion_memory.hand_action_until = now + 1.15
        return value

    if now < motion_memory.hand_action_until:
        return motion_memory.hand_action_value

    # El yeni bir harekete geciyorsa eski sonucu hemen baska bir etikete cevirme.
    if hand_is_moving:
        return ""

    if custom_results:
        return " / ".join(dict.fromkeys(custom_results))
    if ready_results:
        return " / ".join(dict.fromkeys(ready_results))
    if finger_results:
        return " / ".join(dict.fromkeys(finger_results))

    return ""


# ============================================================
# KOL VE VUCUT DURUSU ANALIZI
# ============================================================
def analyze_pose(pose_result, motion_memory):
    """Kol durusunu ve vücut görünürlüğünü güven puanlarıyla yorumlar."""
    if not pose_result.pose_landmarks:
        motion_memory.clear_missing_pose()
        return "Kollar Algilanmadi", "Vucut Algilanmadi"

    lm = pose_result.pose_landmarks[0]
    ls, rs = lm[11], lm[12]
    le, re = lm[13], lm[14]
    lw, rw = lm[15], lm[16]
    lh, rh = lm[23], lm[24]
    lk, rk = lm[25], lm[26]
    la, ra = lm[27], lm[28]
    nose = lm[0]

    shoulder_width = distance_2d(ls, rs)
    shoulders_visible = (
        landmark_visible(ls, 0.58)
        and landmark_visible(rs, 0.58)
        and 0.085 <= shoulder_width <= 0.62
        and 0.03 < ls.x < 0.97
        and 0.03 < rs.x < 0.97
    )

    if not shoulders_visible:
        return "Kollar Algilanmadi", "Vucut Algilanmadi"

    left_arm_visible = all(landmark_visible(point, 0.45) for point in (ls, le, lw))
    right_arm_visible = all(landmark_visible(point, 0.45) for point in (rs, re, rw))
    hips_visible = landmark_visible(lh, 0.45) and landmark_visible(rh, 0.45)
    knees_visible = landmark_visible(lk, 0.38) and landmark_visible(rk, 0.38)
    ankles_visible = (
        landmark_visible(la, 0.34)
        and landmark_visible(ra, 0.34)
        and la.y < 1.02
        and ra.y < 1.02
    )

    left_elbow_angle = angle_degrees(ls, le, lw) if left_arm_visible else 0.0
    right_elbow_angle = angle_degrees(rs, re, rw) if right_arm_visible else 0.0

    left_arm_up = left_arm_visible and lw.y < ls.y - 0.11 and le.y < ls.y + 0.02
    right_arm_up = right_arm_visible and rw.y < rs.y - 0.11 and re.y < rs.y + 0.02

    left_arm_side = (
        left_arm_visible
        and abs(lw.y - ls.y) < 0.11
        and abs(lw.x - ls.x) > shoulder_width * 0.75
        and left_elbow_angle > 145
    )
    right_arm_side = (
        right_arm_visible
        and abs(rw.y - rs.y) < 0.11
        and abs(rw.x - rs.x) > shoulder_width * 0.75
        and right_elbow_angle > 145
    )

    both_arms_visible = left_arm_visible and right_arm_visible
    arms_crossed = (
        both_arms_visible
        and distance_2d(lw, rs) < shoulder_width * 0.68
        and distance_2d(rw, ls) < shoulder_width * 0.68
        and lw.y > ls.y + 0.02
        and rw.y > rs.y + 0.02
    )

    hands_near_head = (
        both_arms_visible
        and distance_2d(lw, nose) < shoulder_width * 1.25
        and distance_2d(rw, nose) < shoulder_width * 1.25
        and lw.y < ls.y + 0.02
        and rw.y < rs.y + 0.02
    )

    elbows_bent_front = (
        both_arms_visible
        and left_elbow_angle < 115
        and right_elbow_angle < 115
        and lw.y > ls.y
        and rw.y > rs.y
    )

    if hands_near_head:
        arm_status = "Iki El Bas Yakininda"
    elif arms_crossed:
        arm_status = "Kollar Capraz"
    elif left_arm_up and right_arm_up:
        arm_status = "Iki Kol Yukarida"
    elif left_arm_side and right_arm_side:
        arm_status = "Iki Kol Yana Acik"
    elif elbows_bent_front:
        arm_status = "Iki Kol Dirsekten Bukulu"
    elif left_arm_up:
        arm_status = "Sol Kol Yukarida"
    elif right_arm_up:
        arm_status = "Sag Kol Yukarida"
    elif left_arm_side:
        arm_status = "Sol Kol Yana Acik"
    elif right_arm_side:
        arm_status = "Sag Kol Yana Acik"
    elif both_arms_visible:
        arm_status = "Kollar Normal"
    elif left_arm_visible:
        arm_status = "Yalniz Sol Kol Gorunuyor"
    elif right_arm_visible:
        arm_status = "Yalniz Sag Kol Gorunuyor"
    else:
        arm_status = "Kollar Algilanmadi"

    if not hips_visible:
        body_status = "Ust Govde Gorunuyor"
    else:
        shoulder_mid_x = (ls.x + rs.x) / 2.0
        hip_mid_x = (lh.x + rh.x) / 2.0
        torso_lean = shoulder_mid_x - hip_mid_x

        if torso_lean > 0.105:
            body_status = "Govde Saga Egilmis"
        elif torso_lean < -0.105:
            body_status = "Govde Sola Egilmis"
        elif knees_visible and ankles_visible:
            left_knee_angle = angle_degrees(lh, lk, la)
            right_knee_angle = angle_degrees(rh, rk, ra)

            if left_knee_angle < 110 and right_knee_angle < 110:
                body_status = "Comelmis"
            elif left_knee_angle < 142 and right_knee_angle < 142:
                body_status = "Oturuyor"
            elif left_knee_angle > 154 and right_knee_angle > 154:
                body_status = "Tam Vucut - Ayakta Dik"
            else:
                body_status = "Tam Vucut Gorunuyor"
        elif knees_visible:
            knee_drop = ((lk.y - lh.y) + (rk.y - rh.y)) / 2.0
            if knee_drop > 0.13:
                body_status = "Ayakta - Dizlere Kadar Gorunuyor"
            else:
                body_status = "Govde ve Dizler Gorunuyor"
        else:
            # Kalçalar görünüyorsa artık yalnızca "üst gövde" demeyiz.
            hip_drop = ((lh.y - ls.y) + (rh.y - rs.y)) / 2.0
            if hip_drop > 0.20:
                body_status = "Ust ve Orta Govde Gorunuyor"
            else:
                body_status = "Ust Govde Gorunuyor"

    motion_memory.body_history.append(body_status)
    stable_body = stable_mode(motion_memory.body_history, minimum_votes=4)
    return arm_status, stable_body or body_status



def combine_hand_and_arm_status(hand_status, arm_status):
    """El işareti ile kol duruşunu tek satırda, tekrarsız gösterir."""
    hand_missing = hand_status in {"", "El Algilanmadi", "Algilanmadi"}
    arm_missing = arm_status in {"", "Kollar Algilanmadi", "Algilanmadi"}
    arm_neutral = arm_status == "Kollar Normal"

    if hand_missing and arm_missing:
        return "El ve Kollar Algilanmadi"

    if hand_missing:
        return arm_status

    if arm_missing or arm_neutral:
        return hand_status

    # Aynı başlık altında iki farklı, faydalı bilgi birlikte verilir.
    return f"{hand_status} / {arm_status}"


# ============================================================
# BILGI PANELI
# ============================================================
def fit_text(text, maximum_length=31):
    text = str(text)
    return text if len(text) <= maximum_length else text[: maximum_length - 3] + "..."


def draw_information_panel(
    frame,
    person_name,
    recognition_confidence,
    expression,
    face_action,
    eye_status,
    gaze_status,
    head_status,
    movement_status,
    body_status,
    unknown_person,
    registration_enabled,
):
    frame_height, frame_width = frame.shape[:2]
    panel_width = min(430, max(360, frame_width // 3))
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (frame_width - panel_width, 0),
        (frame_width, frame_height),
        (25, 25, 25),
        -1,
    )
    frame = cv2.addWeighted(overlay, 0.90, frame, 0.10, 0)

    panel_x = frame_width - panel_width + 18
    panel_right = frame_width - 18
    current_time = datetime.now()

    cv2.putText(frame, "AKILLI GORUNTU ANALIZI", (panel_x, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (panel_x, 52), (panel_right, 52), (180, 180, 180), 1)

    information_lines = [
        ("Kisi", person_name),
        ("Tanima", recognition_confidence),
        ("Tahmini Mimik", expression),
        ("Yuz Hareketi", face_action),
        ("Goz", eye_status),
        ("Bakis", gaze_status),
        ("Bas Hareketi", head_status),
        ("El / Kol Hareketi", movement_status),
        ("Vucut", body_status),
    ]

    y_position = 78
    for title, value in information_lines:
        cv2.putText(frame, f"{title}:", (panel_x, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, fit_text(value), (panel_x + 112, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
        y_position += 36

    cv2.line(frame, (panel_x, y_position + 2), (panel_right, y_position + 2), (100, 100, 100), 1)
    y_position += 26
    cv2.putText(frame, "Tarih: " + current_time.strftime("%d.%m.%Y"), (panel_x, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "Saat:  " + current_time.strftime("%H:%M:%S"), (panel_x, y_position + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)

    if unknown_person and registration_enabled:
        warning_y = frame_height - 76
        cv2.putText(frame, "K: Yeni Kisi Kaydet", (panel_x, warning_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "C: Kaydetmeden Devam", (panel_x, warning_y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 220, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, "Q: Cikis", (panel_x, frame_height - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
    return frame



# ============================================================
# YENI KISI KAYDI
# ============================================================
def clean_person_name(name):
    """Dosya/model etiketi için kullanilabilecek sade bir isim döndürür."""
    cleaned = " ".join(name.strip().split())
    cleaned = "".join(
        character
        for character in cleaned
        if character.isalnum() or character in {" ", "-", "_"}
    )
    return cleaned[:32]


def next_person_label(label_map):
    numeric_labels = [
        int(label)
        for label in label_map.keys()
        if isinstance(label, (int, np.integer))
        or str(label).isdigit()
    ]
    return max(numeric_labels, default=-1) + 1


def safe_folder_name(person_name):
    """Kişi adı için güvenli klasör adı oluşturur."""
    cleaned = clean_person_name(person_name)
    return cleaned.replace(" ", "_")


def save_person_samples_to_dataset(person_name, face_samples):
    """Yüz örneklerini dataset/<kisi>/ klasörüne kaydeder."""
    folder_name = safe_folder_name(person_name)
    person_dir = os.path.join(DATASET_DIR, folder_name)

    if os.path.isdir(person_dir):
        shutil.rmtree(person_dir)
    os.makedirs(person_dir, exist_ok=True)

    saved_count = 0
    for index, face_image in enumerate(face_samples, start=1):
        file_path = os.path.join(person_dir, f"{index:03d}.png")
        if cv2.imwrite(file_path, face_image):
            saved_count += 1

    return saved_count


def load_dataset_for_training():
    """Dataset içindeki tüm kişileri ve yüz görüntülerini yükler."""
    faces = []
    labels = []
    label_map = {}

    if not os.path.isdir(DATASET_DIR):
        return faces, labels, label_map

    person_folders = sorted(
        folder_name
        for folder_name in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, folder_name))
    )

    for person_label, folder_name in enumerate(person_folders):
        person_dir = os.path.join(DATASET_DIR, folder_name)
        person_name = folder_name.replace("_", " ")
        person_face_count = 0

        for file_name in sorted(os.listdir(person_dir)):
            if not file_name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue

            image_path = os.path.join(person_dir, file_name)
            gray_face = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if gray_face is None:
                continue

            gray_face = cv2.resize(gray_face, FACE_IMAGE_SIZE)
            gray_face = cv2.equalizeHist(gray_face)
            faces.append(gray_face)
            labels.append(person_label)
            person_face_count += 1

        if person_face_count > 0:
            label_map[person_label] = person_name

    return faces, labels, label_map


def train_recognizer_from_dataset():
    """LBPH modelini dataset içindeki tüm kişilerden sıfırdan eğitir."""
    faces, labels, label_map = load_dataset_for_training()

    if not faces:
        return cv2.face.LBPHFaceRecognizer_create(), {}, False

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.asarray(labels, dtype=np.int32))
    save_updated_face_model(recognizer, label_map)
    return recognizer, label_map, True


def save_updated_face_model(recognizer, label_map):
    os.makedirs(os.path.dirname(TRAINED_FACE_MODEL), exist_ok=True)
    recognizer.write(TRAINED_FACE_MODEL)
    with open(LABELS_FILE, "wb") as labels_file:
        pickle.dump(label_map, labels_file)


def update_recognizer_with_person(recognizer, label_map, person_name, face_samples):
    """Yeni kişiyi datasete kaydeder ve modeli tüm datasetten yeniden eğitir."""
    if len(face_samples) < REGISTRATION_SAMPLE_COUNT:
        return recognizer, label_map, False, "Yeterli yuz ornegi toplanamadi."

    saved_count = save_person_samples_to_dataset(person_name, face_samples)
    if saved_count < REGISTRATION_SAMPLE_COUNT:
        return recognizer, label_map, False, "Yuz fotograflari datasete kaydedilemedi."

    new_recognizer, new_label_map, trained = train_recognizer_from_dataset()
    if not trained:
        return recognizer, label_map, False, "Model egitilemedi."

    return (
        new_recognizer,
        new_label_map,
        True,
        f"{person_name} kaydedildi ve model yeniden egitildi.",
    )


def reset_all_face_records():
    """Dataset, model ve etiketleri tamamen siler."""
    try:
        if os.path.isdir(DATASET_DIR):
            shutil.rmtree(DATASET_DIR)
        os.makedirs(DATASET_DIR, exist_ok=True)

        for file_path in (TRAINED_FACE_MODEL, LABELS_FILE):
            if os.path.exists(file_path):
                os.remove(file_path)
    except OSError as error:
        return None, {}, f"Kayitlar silinemedi: {error}"

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    return recognizer, {}, "Dataset ve tum yuz kayitlari silindi."


def registration_guidance(sample_count):
    """30 ornegi bes farkli bakis acisina dagitir."""
    if sample_count < 6:
        return "DUZ BAKIN"
    if sample_count < 12:
        return "BASINIZI HAFIFCE SAGA CEVIRIN"
    if sample_count < 18:
        return "BASINIZI HAFIFCE SOLA CEVIRIN"
    if sample_count < 24:
        return "CENENIZI HAFIFCE YUKARI KALDIRIN"
    return "CENENIZI HAFIFCE ASAGI INDIRIN"


def draw_registration_overlay(frame, mode, name_buffer, sample_count, message=""):
    """Isim girisi ve yuz toplama durumunu kamera penceresinde gösterir."""
    overlay = frame.copy()
    frame_height, frame_width = frame.shape[:2]

    box_width = min(650, frame_width - 60)
    box_height = 175
    x1 = (frame_width - box_width) // 2
    y1 = max(30, (frame_height - box_height) // 2)
    x2 = x1 + box_width
    y2 = y1 + box_height

    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 18), -1)
    frame = cv2.addWeighted(overlay, 0.90, frame, 0.10, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 255), 2)

    if mode == "name":
        title = "YENI KISI KAYDI"
        line_1 = "Kisinin adini yazin:"
        shown_name = name_buffer if name_buffer else "_"
        line_2 = shown_name + ("|" if int(time.time() * 2) % 2 == 0 else "")
        footer = "ENTER: Onayla   ESC: Iptal   BACKSPACE: Sil"
    elif mode == "reset_confirm":
        title = "TUM YUZ KAYITLARI SILINSIN MI?"
        line_1 = "Bu islem kayitli tum kisileri modelden kaldirir."
        line_2 = "ENTER: Evet, sil     ESC: Iptal"
        footer = "Silme isleminden sonra kisiler yeniden kaydedilmelidir."
    else:
        title = "YUZ ORNEKLERI TOPLANIYOR"
        line_1 = registration_guidance(sample_count)
        line_2 = f"Toplanan ornek: {sample_count}/{REGISTRATION_SAMPLE_COUNT}"
        footer = "ESC: Kaydi iptal et"

    cv2.putText(
        frame, title, (x1 + 22, y1 + 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, line_1, (x1 + 22, y1 + 72),
        cv2.FONT_HERSHEY_SIMPLEX, 0.53, (220, 220, 220), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, line_2, (x1 + 22, y1 + 108),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, footer, (x1 + 22, y1 + 145),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA
    )

    if message:
        cv2.putText(
            frame, message, (x1 + 22, y2 + 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA
        )
    return frame


# ============================================================
# ANA PROGRAM
# ============================================================
def main():
    check_required_files()
    fresh_test_started = prepare_fresh_registration_test()
    recognizer, label_map = load_face_recognizer()

    if not label_map and os.path.isdir(DATASET_DIR):
        dataset_recognizer, dataset_labels, trained = train_recognizer_from_dataset()
        if trained:
            recognizer = dataset_recognizer
            label_map = dataset_labels

    BaseOptions = mp.tasks.BaseOptions
    RunningMode = mp.tasks.vision.RunningMode
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    GestureRecognizer = mp.tasks.vision.GestureRecognizer
    GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

    face_detector_options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=FACE_DETECTOR_MODEL),
        running_mode=RunningMode.IMAGE,
        min_detection_confidence=0.60,
    )
    face_landmarker_options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.55,
        min_face_presence_confidence=0.55,
        min_tracking_confidence=0.50,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    gesture_options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=GESTURE_MODEL),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.50,
    )
    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.55,
        min_pose_presence_confidence=0.55,
        min_tracking_confidence=0.50,
        output_segmentation_masks=False,
    )

    camera = open_camera()
    if not camera.isOpened():
        print("\nHATA: Kamera acilamadi.")
        sys.exit(1)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\nAkilli goruntu analiz sistemi baslatildi.")
    if fresh_test_started:
        print("TEST MODU: Eski dataset, model ve etiketler temizlendi.")
        print("Simdi Bilinmeyen olarak gorunup K ile yeniden kaydolabilirsiniz.")
    print("Q: Cikis")
    print("K: Bilinmeyen kisiyi kamera ekraninda kaydet")
    print("C: Kaydetmeden devam et")
    print("R: Tum yuz kayitlarini sifirla")
    print("SURUM: Kamera ici kayit ve sifirlama aktif")
    print(f"Yuz tanima esigi: {FACE_DISTANCE_THRESHOLD}")

    stabilizers = {
        "expression": StableValue("Yuz Algilanmadi", 2),
        "face_action": StableValue("Yok", 2),
        "eye": StableValue("Goz Algilanmadi", 2),
        "gaze": StableValue("Bakis Algilanmadi", 4),
        "head": StableValue("Bas Algilanmadi", 4),
        "hand": StableValue("El Algilanmadi", 3),
        "arm": StableValue("Kollar Algilanmadi", 4),
        "body": StableValue("Vucut Algilanmadi", 4),
    }
    memory = MotionMemory()

    frame_number = 0
    unknown_frame_count = 0
    registration_enabled = True
    registration_mode = None
    registration_name = ""
    registration_samples = []
    registration_message = ""
    registration_capture_tick = 0
    registration_grace_name = None
    registration_grace_until = 0.0
    recognition_history = deque(maxlen=9)
    held_recognition_name = None
    held_recognition_until = 0.0

    with (
        FaceDetector.create_from_options(face_detector_options) as face_detector,
        FaceLandmarker.create_from_options(face_landmarker_options) as face_landmarker,
        GestureRecognizer.create_from_options(gesture_options) as gesture_recognizer,
        PoseLandmarker.create_from_options(pose_options) as pose_landmarker,
    ):
        while True:
            success, frame = camera.read()
            if not success:
                print("\nHATA: Kameradan goruntu alinamadi.")
                break

            frame = cv2.flip(frame, 1)
            frame_number += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # ---------------- YUZ TANIMA ----------------
            face_detection_result = face_detector.detect(mp_image)
            person_name = "Yuz Algilanmadi"
            recognition_confidence = "-"
            unknown_person = False
            current_face_sample = None

            if not face_detection_result.detections:
                unknown_frame_count = 0

            for detection in face_detection_result.detections:
                box = detection.bounding_box
                margin = 25
                x1 = max(0, box.origin_x - margin)
                y1 = max(0, box.origin_y - margin)
                x2 = min(frame.shape[1], box.origin_x + box.width + margin)
                y2 = min(frame.shape[0], box.origin_y + box.height + margin)
                face_image = frame[y1:y2, x1:x2]

                person_name = "Bilinmeyen"
                recognition_confidence = "-"

                if face_image.size > 0:
                    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
                    gray_face = cv2.resize(gray_face, FACE_IMAGE_SIZE)
                    gray_face = cv2.equalizeHist(gray_face)
                    current_face_sample = gray_face.copy()
                    if label_map:
                        label, distance = recognizer.predict(gray_face)
                    else:
                        label, distance = -1, float("inf")

                    if distance <= FACE_DISTANCE_THRESHOLD and label in label_map:
                        candidate_name = label_map[label]
                        recognition_history.append(
                            (candidate_name, float(distance))
                        )
                    else:
                        recognition_history.append(
                            ("Bilinmeyen", float(distance))
                        )

                    name_votes = Counter(
                        name for name, _ in recognition_history
                    )
                    stable_name, stable_votes = name_votes.most_common(1)[0]

                    if stable_name != "Bilinmeyen" and stable_votes >= 4:
                        matching_distances = [
                            saved_distance
                            for saved_name, saved_distance in recognition_history
                            if saved_name == stable_name
                        ]
                        median_distance = (
                            float(np.median(matching_distances))
                            if matching_distances
                            else float(distance)
                        )
                        person_name = stable_name
                        held_recognition_name = stable_name
                        held_recognition_until = time.time() + 1.0
                        unknown_frame_count = 0
                        unknown_person = False

                        if median_distance <= 47:
                            recognition_confidence = "Yuksek"
                        elif median_distance <= 59:
                            recognition_confidence = "Orta"
                        else:
                            recognition_confidence = "Dusuk"
                    elif held_recognition_name and time.time() < held_recognition_until:
                        person_name = held_recognition_name
                        recognition_confidence = "Kontrol Ediliyor"
                        unknown_frame_count = 0
                        unknown_person = False
                    elif (
                        registration_grace_name
                        and time.time() < registration_grace_until
                    ):
                        person_name = registration_grace_name
                        recognition_confidence = "Yeni Kayit"
                        unknown_frame_count = 0
                        unknown_person = False
                    else:
                        unknown_frame_count += 1
                        if unknown_frame_count >= UNKNOWN_FRAME_LIMIT:
                            person_name = "Bilinmeyen"
                            unknown_person = True
                        else:
                            person_name = "Kontrol Ediliyor"

                if person_name in {"Bilinmeyen", "Kontrol Ediliyor"}:
                    box_color = (0, 165, 255)
                elif recognition_confidence == "Dusuk":
                    box_color = (0, 210, 210)
                else:
                    box_color = (0, 220, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
                cv2.putText(frame, person_name, (x1, max(30, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, box_color, 2, cv2.LINE_AA)
                break

            # ---------------- GELISMIS ANALIZ ----------------
            if frame_number % ANALYSIS_INTERVAL == 0:
                face_result = face_landmarker.detect(mp_image)
                gesture_result = gesture_recognizer.recognize(mp_image)
                pose_result = pose_landmarker.detect(mp_image)

                expression, face_action, eye_status, gaze, head = analyze_expression(face_result, memory)
                hand_status = analyze_gesture(gesture_result, memory)
                arm, body = analyze_pose(pose_result, memory)

                stable_values = {
                    "expression": stabilizers["expression"].update(expression),
                    "face_action": stabilizers["face_action"].update(face_action),
                    "eye": stabilizers["eye"].update(eye_status),
                    "gaze": stabilizers["gaze"].update(gaze),
                    "head": stabilizers["head"].update(head),
                    "hand": stabilizers["hand"].update(hand_status),
                    "arm": stabilizers["arm"].update(arm),
                    "body": stabilizers["body"].update(body),
                }
            else:
                stable_values = {key: stabilizer.value for key, stabilizer in stabilizers.items()}


            # ---------------- KAMERA ICINDE YENI KISI KAYDI ----------------
            if registration_mode == "capture":
                registration_capture_tick += 1

                if (
                    current_face_sample is not None
                    and registration_capture_tick % REGISTRATION_CAPTURE_INTERVAL == 0
                ):
                    # Ayni kareyi arka arkaya eklememek icin parlaklik farkini kontrol et.
                    should_add = True
                    if registration_samples:
                        difference = cv2.absdiff(
                            registration_samples[-1],
                            current_face_sample,
                        )
                        should_add = float(np.mean(difference)) >= 0.75

                    if should_add:
                        registration_samples.append(current_face_sample.copy())

                if len(registration_samples) >= REGISTRATION_SAMPLE_COUNT:
                    (
                        recognizer,
                        label_map,
                        success_registration,
                        registration_message,
                    ) = update_recognizer_with_person(
                        recognizer,
                        label_map,
                        registration_name,
                        registration_samples,
                    )

                    if success_registration:
                        person_name = registration_name
                        recognition_confidence = "Yeni Kayit"
                        unknown_person = False
                        unknown_frame_count = 0
                        registration_enabled = False
                        recognition_history.clear()
                        held_recognition_name = registration_name
                        held_recognition_until = time.time() + 2.0

                    registration_mode = None
                    registration_samples = []
                    registration_capture_tick = 0

            combined_movement_status = combine_hand_and_arm_status(
                stable_values["hand"],
                stable_values["arm"],
            )

            frame = draw_information_panel(
                frame=frame,
                person_name=person_name,
                recognition_confidence=recognition_confidence,
                expression=stable_values["expression"],
                face_action=stable_values["face_action"],
                eye_status=stable_values["eye"],
                gaze_status=stable_values["gaze"],
                head_status=stable_values["head"],
                movement_status=combined_movement_status,
                body_status=stable_values["body"],
                unknown_person=unknown_person,
                registration_enabled=registration_enabled,
            )

            if registration_mode in {"name", "capture", "reset_confirm"}:
                frame = draw_registration_overlay(
                    frame,
                    registration_mode,
                    registration_name,
                    len(registration_samples),
                    registration_message,
                )

            cv2.imshow("Akilli Goruntu Analiz Sistemi", frame)
            raw_key = cv2.waitKeyEx(1)
            key = raw_key & 0xFF if raw_key != -1 else -1

            if registration_mode == "reset_confirm":
                if key == 27:
                    registration_mode = None
                    registration_message = "Sifirlama iptal edildi."
                elif key in (10, 13):
                    new_recognizer, new_label_map, reset_message = reset_all_face_records()
                    if new_recognizer is not None:
                        recognizer = new_recognizer
                        label_map = new_label_map
                        unknown_frame_count = 0
                        registration_enabled = True
                        recognition_history.clear()
                        held_recognition_name = None
                        held_recognition_until = 0.0
                        registration_message = reset_message
                        registration_mode = None
                    else:
                        registration_message = reset_message
                continue

            if registration_mode == "name":
                if key in (27,):  # ESC
                    registration_mode = None
                    registration_name = ""
                    registration_message = "Kayit iptal edildi."
                elif key in (8, 127):  # Backspace
                    registration_name = registration_name[:-1]
                elif key in (10, 13):  # Enter
                    cleaned_name = clean_person_name(registration_name)
                    if cleaned_name:
                        registration_name = cleaned_name
                        registration_samples = []
                        registration_capture_tick = 0
                        registration_message = ""
                        registration_mode = "capture"
                    else:
                        registration_message = "Gecerli bir isim yazin."
                elif 32 <= key <= 126 and len(registration_name) < 32:
                    registration_name += chr(key)
                continue

            if registration_mode == "capture":
                if key == 27:
                    registration_mode = None
                    registration_samples = []
                    registration_capture_tick = 0
                    registration_message = "Kayit iptal edildi."
                continue

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("r"), ord("R")) or raw_key in (82, 114):
                registration_mode = "reset_confirm"
                registration_message = ""
                continue

            if key in (ord("c"), ord("C")) and unknown_person:
                registration_enabled = False
                registration_message = "Bilinmeyen kisi kaydedilmeden devam ediliyor."

            if (
                key in (ord("k"), ord("K"))
                and unknown_person
                and registration_enabled
            ):
                registration_mode = "name"
                registration_name = ""
                registration_samples = []
                registration_capture_tick = 0
                registration_message = ""

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()