"""
Modul analisis postur duduk untuk model 4-keypoint custom.

Urutan keypoint (sesuai anotasi):
    Index 0: kepala/leher (head)
    Index 1: bahu (shoulder)
    Index 2: pinggul (hip)
    Index 3: lutut (knee)
"""

import numpy as np


# Index keypoint (sesuai urutan anotasi model)
KP_HEAD = 2
KP_SHOULDER = 1
KP_HIP = 3
KP_KNEE = 0


# ==================== RANGE SUDUT ERGONOMIS ====================
# Threshold sesuai Tabel 3.2 skripsi
ANGLE_RANGES = {
    'neck': {
        'name': 'Leher',
        'good_max': 25,
        'warning_max': 35,
        'bad_min': 35,
        'optimal_range': '0° - 25°',
        'unit': '°',
        'description': 'Kemiringan kepala-bahu vs vertikal'
    },
    'back': {
        'name': 'Punggung',
        'good_max': 20,
        'warning_max': 30,
        'bad_min': 30,
        'optimal_range': '0° - 20°',
        'unit': '°',
        'description': 'Kemiringan bahu-pinggul vs vertikal'
    },
    'hip': {
        'name': 'Pinggul',
        'good_min': 80,
        'good_max': 130,
        'warning_offset': 10,
        'optimal_range': '80° - 130°',
        'unit': '°',
        'description': 'Sudut bahu-pinggul-lutut'
    }
}


def calculate_angle(p1, p2, p3):
    """Hitung sudut di p2 dibentuk vektor p1->p2 dan p3->p2."""
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    p3 = np.array(p3, dtype=float)

    v1 = p1 - p2
    v2 = p3 - p2

    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm < 1e-6:
        return 0.0

    cosine = np.dot(v1, v2) / norm
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def calculate_vertical_angle(point_top, point_bottom):
    """Hitung kemiringan garis vs sumbu vertikal."""
    dx = point_top[0] - point_bottom[0]
    dy = point_bottom[1] - point_top[1]
    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))


def get_angle_status(angle_name, angle_value):
    """Tentukan status (good/warning/bad) untuk satu sudut."""
    if angle_name not in ANGLE_RANGES:
        return None

    config = ANGLE_RANGES[angle_name]

    if angle_name == 'hip':
        good_min = config['good_min']
        good_max = config['good_max']
        warning_offset = config['warning_offset']

        if good_min <= angle_value <= good_max:
            return {
                'status': 'good', 'label': 'Baik', 'color': '#10b981',
                'emoji': '✅', 'message': 'Sudut pinggul ergonomis'
            }
        elif (good_min - warning_offset) <= angle_value < good_min:
            return {
                'status': 'warning', 'label': 'Peringatan', 'color': '#f59e0b',
                'emoji': '⚠️', 'message': 'Pinggul terlalu menutup'
            }
        elif good_max < angle_value <= (good_max + warning_offset):
            return {
                'status': 'warning', 'label': 'Peringatan', 'color': '#f59e0b',
                'emoji': '⚠️', 'message': 'Pinggul terlalu membuka'
            }
        else:
            return {
                'status': 'bad', 'label': 'Buruk', 'color': '#ef4444',
                'emoji': '❌', 'message': 'Posisi pinggul sangat tidak ergonomis'
            }
    else:
        good_max = config['good_max']
        warning_max = config['warning_max']

        if angle_value <= good_max:
            return {
                'status': 'good', 'label': 'Baik', 'color': '#10b981',
                'emoji': '✅', 'message': f'{config["name"]} tegak (ergonomis)'
            }
        elif angle_value <= warning_max:
            return {
                'status': 'warning', 'label': 'Peringatan', 'color': '#f59e0b',
                'emoji': '⚠️', 'message': f'{config["name"]} mulai miring'
            }
        else:
            return {
                'status': 'bad', 'label': 'Buruk', 'color': '#ef4444',
                'emoji': '❌',
                'message': f'{config["name"]} terlalu menunduk/membungkuk'
            }


def classify_posture(keypoints, model_predicted_class=None):
    """Klasifikasi postur dari 4 keypoint dengan detail per sudut."""
    if keypoints is None or len(keypoints) < 4:
        return {
            'class': 'no_person',
            'angles': {},
            'feedback': 'Tidak ada orang terdeteksi',
            'overall_status': 'neutral'
        }

    head = keypoints[KP_HEAD]
    shoulder = keypoints[KP_SHOULDER]
    hip = keypoints[KP_HIP]
    knee = keypoints[KP_KNEE]

    # Cek visibility
    min_vis = 0.3
    if (head[2] < min_vis or shoulder[2] < min_vis or hip[2] < min_vis):
        return {
            'class': 'unclear',
            'angles': {},
            'feedback': 'Posisi kurang jelas, atur ulang kamera',
            'overall_status': 'neutral'
        }

    # Hitung 3 sudut
    neck_angle = calculate_vertical_angle(head[:2], shoulder[:2])
    back_angle = calculate_vertical_angle(shoulder[:2], hip[:2])
    hip_angle = calculate_angle(shoulder[:2], hip[:2], knee[:2])

    # Status per sudut
    neck_status = get_angle_status('neck', neck_angle)
    back_status = get_angle_status('back', back_angle)
    hip_status = get_angle_status('hip', hip_angle)

    angles = {
        'neck': {
            'value': round(neck_angle, 1),
            'status': neck_status,
            'config': ANGLE_RANGES['neck']
        },
        'back': {
            'value': round(back_angle, 1),
            'status': back_status,
            'config': ANGLE_RANGES['back']
        },
        'hip': {
            'value': round(hip_angle, 1),
            'status': hip_status,
            'config': ANGLE_RANGES['hip']
        }
    }

    # Tentukan kelas overall
    if model_predicted_class is not None:
        class_name = 'Good' if model_predicted_class == 1 else 'Bad'
    else:
        bad_count = sum(1 for a in angles.values()
                        if a['status']['status'] == 'bad')
        if bad_count == 0:
            class_name = 'Good'
        else:
            class_name = 'Bad'

    # Feedback
    issues = []
    for angle_name, data in angles.items():
        if data['status']['status'] in ['bad', 'warning']:
            issues.append(data['status']['message'])

    if not issues:
        feedback = 'Postur sudah baik, pertahankan!'
    else:
        feedback = ' | '.join(issues)

    # Overall status
    if class_name == 'Good' and not issues:
        overall_status = 'good'
    elif class_name == 'Bad':
        overall_status = 'bad'
    else:
        overall_status = 'warning'

    return {
        'class': class_name,
        'angles': angles,
        'feedback': feedback,
        'overall_status': overall_status
    }
