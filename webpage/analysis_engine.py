import cv2
import numpy as np
import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from datetime import datetime
import base64
import sqlite3

# Import models from parent directory (assuming this script is in ./webpage/ and models.py is in ./)
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from models import FastScreenNet, ForensicNet
except ImportError:
    print("Warning: Could not import models.py. Ensure it exists in the parent directory.")

# --- CONFIG ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUTPUT_DIR = "processed_reports"
MATCH_THRESHOLD = 0.363

# --- TRANSFORMATIONS ---
trans_s1 = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((128, 128)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
trans_s2 = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def _classify_liveness(avg_blur, avg_fft, avg_s1, avg_s2, avg_fft_peak=0.0, temporal=None):
    """
    Three-stage liveness decision logic combining:
      Stage 1: Classical sharpness + FastScreenNet (gatekeeper; escalates rather than auto-failing live webcam frames)
      Stage 2: ForensicNet (RGB + FFT) + frequency-domain screen moire peak ratio
      Stage 3: Multi-frame temporal motion & 3D facial landmark variation (rejects static/frozen photos)
    """
    spoof_votes = 0.0
    live_votes = 0.0

    # Frequency-domain screen moire / halftone checks
    if avg_fft > 0.35:
        spoof_votes += 2.0
    if avg_fft_peak > 22.0:
        spoof_votes += 2.0

    # Stage 1: FastScreenNet (positive gatekeeper; does not override Stage 2/3 when webcam domain outputs ~0)
    if avg_s1 is not None:
        if avg_s1 > 0.85:
            live_votes += 2.0
        elif avg_s1 >= 0.50:
            live_votes += 1.0

    # Stage 2: ForensicNet (BONAFIDE probability)
    if avg_s2 is not None:
        if avg_s2 < 0.0001:
            print("Model S2 score is ~0.0. Relying on classical FFT and Stage 3 temporal signals.")
            if avg_fft > 0.31 or avg_fft_peak > 18.0:
                spoof_votes += 2.0
        elif avg_s2 < 0.20:
            spoof_votes += 2.5
        elif avg_s2 < 0.50:
            spoof_votes += 1.5
        else:
            live_votes += 2.0
            if avg_s2 > 0.75:
                live_votes += 1.0

    # Stage 3: Temporal & 3D motion analysis (when multi-frame batch is present)
    static_spoof = False
    if temporal and temporal.get("frames_analyzed", 0) >= 4:
        roi_diff = temporal.get("roi_diff", 0.0)
        lm_std = temporal.get("landmark_std", 0.0)
        if roi_diff < 5.0 and lm_std < 0.011:
            static_spoof = True
            spoof_votes += 4.5
        elif lm_std >= 0.012 and roi_diff >= 6.0 and avg_fft <= 0.33 and avg_fft_peak <= 20.0:
            live_votes += 1.5

    verdict = "UNCERTAIN"
    confidence = 0.0
    if spoof_votes > live_votes:
        verdict = "SPOOF DETECTED"
        confidence = min(99.5, (spoof_votes / (spoof_votes + live_votes + 0.1)) * 100.0)
        # Boundary override when classical signals + sharp live frames are clean and S2 is near boundary
        if (
            not static_spoof
            and avg_fft < 0.33
            and avg_fft_peak < 20.0
            and avg_blur > 50
            and (avg_s2 is None or avg_s2 >= 0.35)
            and confidence <= 66.0
        ):
            verdict = "LIVE PERSON"
            confidence = max(55.0, 100.0 - confidence)
    elif live_votes > 0:
        verdict = "LIVE PERSON"
        confidence = min(99.5, (live_votes / (spoof_votes + live_votes + 0.1)) * 100.0)
        if avg_s2 is not None and avg_s2 >= 0.50:
            confidence = max(confidence, min(99.5, avg_s2 * 100.0))

    quality_warning = bool(avg_blur < 30)
    strong_spoof_signal = (
        avg_fft > 0.35
        or avg_fft_peak > 22.0
        or static_spoof
        or (avg_s2 is not None and 0.0001 <= avg_s2 < 0.001)
    )
    if quality_warning and verdict == "SPOOF DETECTED" and not strong_spoof_signal:
        verdict = "UNCERTAIN"
        confidence = 0.0

    return verdict, float(confidence), quality_warning


class AnalysisEngine:
    def __init__(self, base_dir, database_path=None):
        self.base_dir = base_dir
        self.database_path = database_path or os.path.join(base_dir, "instance", "users.sqlite3")
        self.output_dir = os.path.join(base_dir, "webpage", OUTPUT_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

        # Face Detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # SFace Face Recognizer & YuNet Face Detector
        self.yunet = None
        self.sface = None
        self.init_face_recognizer()

        self.model_s1 = None
        self.model_s2 = None
        self.load_error = None
        self.load_models()
        print(f"Analysis Engine Initialized. Device: {DEVICE}")

    def init_face_recognizer(self):
        try:
            yunet_path = os.path.join(self.base_dir, "weights", "face_detection_yunet_2023mar.onnx")
            sface_path = os.path.join(self.base_dir, "weights", "face_recognition_sface_2021dec.onnx")
            if os.path.exists(yunet_path) and os.path.exists(sface_path):
                self.yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320))
                self.yunet.setScoreThreshold(0.6)
                self.sface = cv2.FaceRecognizerSF.create(sface_path, "")
                print("FaceRecognizer (SFace) and FaceDetector (YuNet) initialized successfully.")
            else:
                print("Warning: YuNet/SFace models not found in weights directory.")
        except Exception as e:
            print(f"Error initializing face recognizer: {e}")

    def load_registered_faces(self, user_id=None):
        if user_id is None:
            return []
        registered = []
        db_path = self.database_path
        if not os.path.exists(db_path):
            return registered
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """SELECT id, name, image_filename, feature_vector
                   FROM registered_faces WHERE user_id = ?""",
                (user_id,),
            )
            for row in cur.fetchall():
                feat = np.frombuffer(row[3], dtype=np.float32).reshape(1, -1)
                registered.append({
                    "id": row[0],
                    "name": row[1],
                    "angle": "front",
                    "image_url": f"/static/registered_faces/{row[2]}",
                    "image_filename": row[2],
                    "feature": feat,
                })

            # Also include any additional multi-angle embeddings for this user
            has_angles_table = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='registered_face_angles'"
            ).fetchone()
            if has_angles_table:
                cur.execute(
                    """SELECT id, angle, image_filename, feature_vector
                       FROM registered_face_angles WHERE user_id = ?""",
                    (user_id,),
                )
                primary_name = registered[0]["name"] if registered else "Account Owner"
                for row in cur.fetchall():
                    feat = np.frombuffer(row[3], dtype=np.float32).reshape(1, -1)
                    registered.append({
                        "id": row[0],
                        "name": primary_name,
                        "angle": row[1],
                        "image_url": f"/static/registered_faces/{row[2]}",
                        "image_filename": row[2],
                        "feature": feat,
                    })
        except (sqlite3.Error, ValueError) as error:
            print(f"Error reading registered faces from {db_path}: {error}")
        finally:
            conn.close()
        return registered

    def _find_closest_other_registered(self, live_feat, exclude_user_id):
        """Diagnostic lookup to see if the captured face resembles another DB entry (still NOT authorized)."""
        if not self.sface or not os.path.exists(self.database_path):
            return None
        conn = sqlite3.connect(self.database_path)
        try:
            rows = conn.execute(
                "SELECT id, name, user_id, feature_vector FROM registered_faces"
            ).fetchall()
            best_sim = -1.0
            best_label = None
            for row in rows:
                if row[2] == exclude_user_id:
                    continue
                feat = np.frombuffer(row[3], dtype=np.float32).reshape(1, -1)
                sim = float(self.sface.match(live_feat, feat, cv2.FaceRecognizerSF_FR_COSINE))
                if sim >= MATCH_THRESHOLD and sim > best_sim:
                    best_sim = sim
                    best_label = f"{row[1]} (DB Record #{row[0]})"
            return best_label
        except (sqlite3.Error, ValueError):
            return None
        finally:
            conn.close()

    @staticmethod
    def _similarity_to_percentage(best_sim, is_matched):
        if is_matched:
            # Map [MATCH_THRESHOLD (0.363) .. 0.80] -> [75.0% .. 99.0%]
            scaled = 75.0 + ((best_sim - MATCH_THRESHOLD) / max(0.80 - MATCH_THRESHOLD, 1e-6)) * 24.0
            return min(99.0, max(75.0, scaled))
        return max(0.0, min(49.0, (best_sim / MATCH_THRESHOLD) * 49.0))

    def match_face(self, frame, user_id=None):
        """Extract face feature from a single frame and compare with enrolled account owner."""
        return self.match_face_across_frames([frame], user_id=user_id)

    def match_face_across_frames(self, frames, user_id=None):
        """Compare multiple captured angles/frames against the signed-in account owner's enrolled face(s)."""
        if not self.yunet or not self.sface:
            return None
        try:
            registered_faces = self.load_registered_faces(user_id=user_id)
            if not registered_faces:
                return None

            best_overall_sim = -1.0
            best_person = None
            best_live_feat = None
            per_frame_sims = []
            detected_any = False

            for frame in frames:
                if frame is None:
                    continue
                h, w, _ = frame.shape
                self.yunet.setInputSize((w, h))
                _, faces = self.yunet.detect(frame)
                if faces is None or len(faces) == 0:
                    continue
                detected_any = True
                # Pick largest detected face
                face = max(faces, key=lambda f: float(f[2] * f[3]))
                aligned = self.sface.alignCrop(frame, face)
                live_feat = self.sface.feature(aligned)

                frame_best = -1.0
                frame_person = None
                for person in registered_faces:
                    sim = float(self.sface.match(live_feat, person["feature"], cv2.FaceRecognizerSF_FR_COSINE))
                    if sim > frame_best:
                        frame_best = sim
                        frame_person = person
                if frame_best > -1.0:
                    per_frame_sims.append(frame_best)
                if frame_best > best_overall_sim:
                    best_overall_sim = frame_best
                    best_person = frame_person
                    best_live_feat = live_feat

            if not detected_any or best_person is None:
                return None

            # Use top-3 average when multiple frames are checked for multi-angle robustness
            sorted_sims = sorted(per_frame_sims, reverse=True)
            top_sims = sorted_sims[: min(3, len(sorted_sims))]
            effective_sim = float(np.mean(top_sims))
            is_matched = bool(effective_sim >= MATCH_THRESHOLD or best_overall_sim >= (MATCH_THRESHOLD + 0.04))
            score_for_pct = max(effective_sim, best_overall_sim) if is_matched else effective_sim
            percentage = self._similarity_to_percentage(score_for_pct, is_matched)

            other_db_match = None
            if not is_matched and best_live_feat is not None:
                other_db_match = self._find_closest_other_registered(best_live_feat, user_id)

            return {
                "detected": True,
                "matched": is_matched,
                "owner_id": best_person["id"],
                "name": best_person["name"],
                "matched_angle": best_person.get("angle", "front"),
                "image": best_person["image_url"],
                "similarity": f"{percentage:.1f}%",
                "raw_score": round(score_for_pct, 4),
                "threshold": MATCH_THRESHOLD,
                "frames_checked": len(per_frame_sims),
                "other_db_match": other_db_match,
            }
        except Exception as e:
            print(f"Error in match_face_across_frames: {e}")
        return None

    def load_models(self):
        print("Loading models...")
        self.load_error = []

        def load_checkpoint(model, paths, stage_name):
            for path in paths:
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as checkpoint_file:
                    if checkpoint_file.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                        self.load_error.append(
                            f"{stage_name} weights are Git LFS pointers, not downloaded model files: {path}"
                        )
                        continue
                model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
                model.eval()
                print(f"{stage_name} loaded from {path}.")
                return model
            self.load_error.append(f"{stage_name} weights not found or unavailable.")
            return None

        try:
            try:
                self.model_s1 = FastScreenNet().to(DEVICE)
                self.model_s1 = load_checkpoint(
                    self.model_s1,
                    [
                        os.path.join(self.base_dir, "weights", "stage1_v3_best.pth"),
                        os.path.join(self.base_dir, "weights", "stage1_best.pth"),
                    ],
                    "Stage 1",
                )
            except Exception as e:
                print(f"Error loading Stage 1: {e}")
                self.load_error.append(f"Stage 1 Error: {str(e)}")
                self.model_s1 = None

            try:
                self.model_s2 = ForensicNet().to(DEVICE)
                self.model_s2 = load_checkpoint(
                    self.model_s2,
                    [
                        os.path.join(self.base_dir, "weights_1", "stage2_v3_best.pth"),
                        os.path.join(self.base_dir, "weights", "stage2_best.pth"),
                        os.path.join(self.base_dir, "weights", "stage2_last.pth"),
                    ],
                    "Stage 2",
                )
            except Exception as e:
                print(f"Error loading Stage 2: {e}")
                self.load_error.append(f"Stage 2 Error: {str(e)}")
                self.model_s2 = None

        except Exception as e:
            print(f"Critical error in load_models: {e}")
            self.load_error.append(f"Critical Load Error: {str(e)}")

    def detect_face_info(self, frame):
        """Return (bbox (x, y, w, h), 5-point landmarks or None) using YuNet, falling back to Haar."""
        h, w = frame.shape[:2]
        if self.yunet is not None:
            try:
                self.yunet.setInputSize((w, h))
                _, faces = self.yunet.detect(frame)
                if faces is not None and len(faces) > 0:
                    face = max(faces, key=lambda f: float(f[2] * f[3]))
                    x, y, fw, fh = [int(v) for v in face[:4]]
                    x = max(0, x)
                    y = max(0, y)
                    fw = max(1, min(w - x, fw))
                    fh = max(1, min(h - y, fh))
                    landmarks = face[4:14].reshape(5, 2)
                    return (x, y, fw, fh), landmarks
            except Exception:
                pass

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda rect: rect[2] * rect[3])
            return (int(x), int(y), int(fw), int(fh)), None
        return None, None

    def get_face_crop(self, frame, bbox=None, pad_ratio=0.20):
        """Detect and crop the largest face with head/chin padding so ForensicNet matches training framing."""
        try:
            h, w, _ = frame.shape
            if bbox is None:
                bbox, _ = self.detect_face_info(frame)
            if bbox is not None:
                x, y, fw, fh = bbox
                px = int(pad_ratio * fw)
                py = int(pad_ratio * fh)
                x1 = max(0, x - px)
                y1 = max(0, y - py)
                x2 = min(w, x + fw + px)
                y2 = min(h, y + fh + py)
                face = frame[y1:y2, x1:x2]
                if face.size > 0:
                    return cv2.resize(face, (224, 224))

            short_edge = min(h, w)
            start_x = (w - short_edge) // 2
            start_y = (h - short_edge) // 2
            crop = frame[start_y:start_y + short_edge, start_x:start_x + short_edge]
            return cv2.resize(crop, (224, 224))
        except Exception as e:
            print(f"Face crop error: {e}")
            return cv2.resize(frame, (224, 224))

    def enhance_contrast(self, frame):
        """Apply Global Histogram Equalization to Y channel (Luminance)"""
        try:
            img_yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
            return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        except Exception as e:
            print(f"Error in enhancement: {e}")
            return frame

    def compute_multiscale_blur(self, frame):
        """Multi-scale Laplacian blur detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scales = [1.0, 0.75, 0.5]
        blur_scores = []

        for scale in scales:
            if scale != 1.0:
                h, w = gray.shape
                resized = cv2.resize(gray, (int(w * scale), int(h * scale)))
            else:
                resized = gray
            laplacian = cv2.Laplacian(resized, cv2.CV_64F)
            blur_scores.append(laplacian.var())

        weights = [0.5, 0.3, 0.2]
        return sum(s * w for s, w in zip(blur_scores, weights))

    def compute_fft_analysis(self, frame):
        """FFT-based frequency domain analysis for screen moire and print grain"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude_spectrum = np.abs(fft_shift)

        magnitude_log = 20 * np.log(magnitude_spectrum + 1e-8)
        magnitude_vis = cv2.normalize(magnitude_log, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        magnitude_spectrum = magnitude_spectrum / (magnitude_spectrum.max() + 1e-8)

        h, w = magnitude_spectrum.shape
        center_y, center_x = h // 2, w // 2
        low_freq_radius = min(h, w) // 8
        high_freq_radius = min(h, w) // 3

        y, x = np.ogrid[:h, :w]
        distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

        high_freq_mask = (distance > low_freq_radius) & (distance <= high_freq_radius)

        high_freq_power = np.sum(magnitude_spectrum[high_freq_mask])
        total_power = np.sum(magnitude_spectrum)

        spectral_ratio = float(high_freq_power / (total_power + 1e-8))
        high_freq_region = magnitude_spectrum[high_freq_mask]
        moire_score = float(np.std(high_freq_region)) if len(high_freq_region) > 0 else 0.0
        fft_peak = (
            float(np.max(high_freq_region) / (np.mean(high_freq_region) + 1e-8))
            if len(high_freq_region) > 0
            else 0.0
        )

        return {
            'spectral_ratio': spectral_ratio,
            'moire_score': moire_score,
            'fft_peak': fft_peak,
            'vis': magnitude_vis,
        }

    def decode_frame(self, data_uri):
        try:
            header, encoded = data_uri.split(",", 1)
            data = base64.b64decode(encoded)
            np_arr = np.frombuffer(data, np.uint8)
            return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"Frame decode error: {e}")
            return None

    def analyze_batch(self, frame_data_list, user_id=None):
        stats = {
            'total': len(frame_data_list),
            'processed': 0,
            'blur_scores': [],
            'fft_ratios': [],
            'fft_peaks': [],
            's1_scores': [],
            's2_scores': [],
        }

        images_to_save = {}
        inference_errors = []
        decoded_frames = []
        face_rois = []
        normalized_landmarks = []
        yaw_ratios = []

        sample_step = 3 if len(frame_data_list) > 12 else 1
        print(f"Processing batch of {len(frame_data_list)} frames...")

        for i, uri in enumerate(frame_data_list):
            frame = self.decode_frame(uri)
            if frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            if avg_brightness > 170:
                frame_metrics = self.enhance_contrast(frame)
                frame_model = frame
            else:
                frame_metrics = frame
                frame_model = frame

            stats['processed'] += 1
            blur = self.compute_multiscale_blur(frame_metrics)
            stats['blur_scores'].append(blur)

            bbox, landmarks = self.detect_face_info(frame_model)
            if bbox is not None:
                x, y, fw, fh = bbox
                roi_gray = cv2.resize(gray[y:y + fh, x:x + fw], (96, 96))
                face_rois.append(roi_gray)
                if landmarks is not None:
                    lm_norm = np.column_stack([
                        (landmarks[:, 0] - x) / max(fw, 1),
                        (landmarks[:, 1] - y) / max(fh, 1),
                    ])
                    normalized_landmarks.append(lm_norm)
                    eye_dist = abs(landmarks[1, 0] - landmarks[0, 0])
                    if eye_dist > 5:
                        yaw_ratios.append(float((landmarks[2, 0] - landmarks[0, 0]) / eye_dist))

            if i == len(frame_data_list) // 2:
                fft_mid = self.compute_fft_analysis(frame_model)
                images_to_save['fft_vis'] = fft_mid['vis']
                images_to_save['sample_frame'] = frame_metrics

            if i % sample_step == 0 or i == len(frame_data_list) // 2:
                decoded_frames.append(frame_model)
                face_bgr = self.get_face_crop(frame_model, bbox=bbox, pad_ratio=0.20)
                face_fft = self.compute_fft_analysis(face_bgr)
                stats['fft_ratios'].append(face_fft['spectral_ratio'])
                stats['fft_peaks'].append(face_fft['fft_peak'])

                frame_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

                if self.model_s1 is not None:
                    try:
                        t_s1 = trans_s1(frame_rgb).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            s1_score = self.model_s1(t_s1).item()
                        stats['s1_scores'].append(s1_score)
                    except Exception as e:
                        err_msg = f"S1 Error: {str(e)}"
                        if err_msg not in inference_errors:
                            inference_errors.append(err_msg)

                if self.model_s2 is not None:
                    try:
                        t_s2 = trans_s2(frame_rgb).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            logit = self.model_s2(t_s2)
                            s2_score = torch.sigmoid(logit).item()
                        stats['s2_scores'].append(s2_score)
                    except Exception as e:
                        err_msg = f"S2 Error: {str(e)}"
                        if err_msg not in inference_errors:
                            inference_errors.append(err_msg)

        # Stage 3 Temporal Metrics
        roi_diff = 0.0
        if len(face_rois) >= 2:
            diffs = [
                float(np.mean(np.abs(face_rois[idx].astype(np.float32) - face_rois[idx - 1].astype(np.float32))))
                for idx in range(1, len(face_rois))
            ]
            roi_diff = float(np.mean(diffs))
        landmark_std = (
            float(np.mean(np.std(np.array(normalized_landmarks), axis=0)))
            if len(normalized_landmarks) >= 2
            else 0.0
        )
        yaw_range = float(np.ptp(yaw_ratios)) if len(yaw_ratios) >= 2 else 0.0
        temporal_info = {
            "frames_analyzed": len(face_rois),
            "roi_diff": round(roi_diff, 3),
            "landmark_std": round(landmark_std, 4),
            "yaw_range": round(yaw_range, 4),
        }

        # Aggregate Results
        avg_blur = float(np.mean(stats['blur_scores'])) if stats['blur_scores'] else 0.0
        avg_fft = float(np.mean(stats['fft_ratios'])) if stats['fft_ratios'] else 0.0
        avg_fft_peak = float(np.mean(stats['fft_peaks'])) if stats['fft_peaks'] else 0.0
        avg_s1 = float(np.mean(stats['s1_scores'])) if stats['s1_scores'] else None

        s2_effective = None
        if stats['s2_scores']:
            sorted_s2 = sorted(stats['s2_scores'], reverse=True)
            top_s2 = sorted_s2[: min(3, len(sorted_s2))]
            s2_effective = float(0.4 * np.mean(stats['s2_scores']) + 0.6 * np.mean(top_s2))

        verdict, confidence, quality_warning = _classify_liveness(
            avg_blur,
            avg_fft,
            avg_s1,
            s2_effective,
            avg_fft_peak=avg_fft_peak,
            temporal=temporal_info,
        )

        # Face Recognition / Multi-angle match against signed-in account owner
        face_match = None
        if decoded_frames:
            face_match = self.match_face_across_frames(decoded_frames, user_id=user_id)
        elif 'sample_frame' in images_to_save:
            face_match = self.match_face(images_to_save['sample_frame'], user_id=user_id)

        if face_match:
            if verdict == "SPOOF DETECTED":
                face_match["status"] = (
                    f"Account Owner Matched ({face_match['name']}); liveness check failed"
                    if face_match["matched"]
                    else "Unauthorized Person / Spoof Detected (Account Identity NOT Matched)"
                )
            elif verdict == "LIVE PERSON":
                if face_match["matched"]:
                    face_match["status"] = f"Account Owner Matched ({face_match['name']})"
                else:
                    face_match["status"] = "Unauthorized Person Detected (Account Identity NOT Matched)"
            else:
                face_match["status"] = (
                    f"Account Owner Matched ({face_match['name']}); liveness inconclusive"
                    if face_match["matched"]
                    else "Account Owner NOT Matched; liveness inconclusive"
                )
        else:
            face_match = {
                "detected": bool(face_rois),
                "matched": False,
                "name": "Unknown Person",
                "image": None,
                "similarity": "0.0%",
                "raw_score": 0.0,
                "threshold": MATCH_THRESHOLD,
                "frames_checked": 0,
                "other_db_match": None,
                "status": (
                    "Unauthorized Person / Spoof Detected"
                    if verdict == "SPOOF DETECTED"
                    else "Unauthorized Person (Account Identity NOT Matched)"
                ),
            }

        # Structured decision fields matching 5-state security matrix
        is_live = verdict == "LIVE PERSON"
        is_spoof = verdict == "SPOOF DETECTED"
        is_matched = bool(face_match.get("matched"))
        if is_matched and is_live:
            auth_result = "SUCCESS"
            liveness_label = "LIVE / BONAFIDE"
            identity_label = "SUCCESS"
        elif is_matched and is_spoof:
            auth_result = "FAILED"
            liveness_label = "SPOOF"
            identity_label = "SUCCESS"
        elif not is_matched and is_live:
            auth_result = "UNAUTHORIZED"
            liveness_label = "LIVE / BONAFIDE"
            identity_label = "UNAUTHORIZED"
        elif not is_matched and is_spoof:
            auth_result = "FAILED"
            liveness_label = "SPOOF"
            identity_label = "UNAUTHORIZED"
        else:
            auth_result = "BLOCKED"
            liveness_label = "UNVERIFIED"
            identity_label = "SUCCESS" if is_matched else "UNAUTHORIZED"

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        report_id = f"report_{timestamp}"

        report_data = {
            "id": report_id,
            "timestamp": timestamp,
            "verdict": verdict,
            "liveness_label": liveness_label,
            "identity_label": identity_label,
            "auth_result": auth_result,
            "confidence": f"{confidence:.1f}%",
            "confidence_value": round(confidence, 1),
            "quality_warning": quality_warning,
            "temporal": temporal_info,
            "metrics": {
                "avg_blur": f"{avg_blur:.2f}",
                "avg_fft_ratio": f"{avg_fft:.4f}",
                "avg_fft_peak": f"{avg_fft_peak:.2f}",
                "avg_model_s2": f"{s2_effective:.4f}" if s2_effective is not None else "N/A",
            },
            "face_match": face_match,
        }

        img_paths = {}
        if 'fft_vis' in images_to_save:
            path = os.path.join(self.output_dir, f"{report_id}_fft.png")
            cv2.imwrite(path, images_to_save['fft_vis'])
            img_paths['fft'] = os.path.basename(path)

        if 'sample_frame' in images_to_save:
            path = os.path.join(self.output_dir, f"{report_id}_sample.jpg")
            cv2.imwrite(path, images_to_save['sample_frame'])
            img_paths['sample'] = os.path.basename(path)

        report_data['images'] = img_paths

        txt_path = os.path.join(self.output_dir, f"{report_id}.txt")
        with open(txt_path, 'w') as f:
            f.write(f"Live Analysis Report: {report_id}\n")
            f.write("=" * 40 + "\n")
            f.write(f"Verdict: {verdict} ({liveness_label})\n")
            f.write(f"Liveness Confidence: {confidence:.1f}%\n")
            f.write(f"Authentication Result: {auth_result}\n")
            f.write(f"Account Match: {face_match.get('status', 'N/A')}\n")
            if face_match.get('name') and face_match['name'] != 'Unknown Person':
                f.write(f"Matched Identity: {face_match['name']} (Similarity: {face_match.get('similarity', 'N/A')})\n")
            if face_match.get('other_db_match'):
                f.write(f"Note: Face resembles another DB record ({face_match['other_db_match']}), NOT the signed-in owner.\n")
            f.write("-" * 30 + "\n")
            f.write(f"Metrics (Avg of {stats['processed']} frames):\n")
            f.write(f"  - Blur Score: {avg_blur:.2f} (Target > 50)\n")
            f.write(f"  - FFT Ratio: {avg_fft:.4f} (Target < 0.35)\n")
            f.write(f"  - FFT Moire Peak: {avg_fft_peak:.2f} (Target < 22.0)\n")
            s2_display = f"{s2_effective:.4f}" if s2_effective is not None else "N/A (Model Not Loaded)"
            f.write(f"  - Model S2 Score: {s2_display} (Target > 0.5)\n")
            f.write(
                f"  - Stage 3 Temporal: ROI Diff={temporal_info['roi_diff']}, "
                f"Landmark Var={temporal_info['landmark_std']}, Yaw Range={temporal_info['yaw_range']}\n"
            )
            if quality_warning:
                f.write("  - Warning: Image quality is too low for a reliable liveness verdict.\n")
            f.write("-" * 30 + "\n")
            f.write("Breakdown:\n")
            f.write(f"  - Frames Processed: {stats['processed']}\n")
            s1_display = f"{avg_s1:.4f}" if avg_s1 is not None else "N/A"
            f.write(f"  - Stage 1 (Face) Avg: {s1_display}\n")

            if self.load_error:
                f.write("\n System Warnings (Loading):\n")
                for err in self.load_error:
                    f.write(f"  ! {err}\n")

            if inference_errors:
                f.write("\n System Warnings (Inference):\n")
                for err in inference_errors:
                    f.write(f"  ! {err}\n")

        report_data['full_report_path'] = txt_path
        return report_data
