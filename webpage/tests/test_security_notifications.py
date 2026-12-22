import json
import os
import sqlite3
import sys
import tempfile
import unittest
import urllib.parse
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as webapp
from analysis_engine import AnalysisEngine, _classify_liveness


class SecurityNotificationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = webapp.DATABASE_PATH
        webapp.DATABASE_PATH = os.path.join(self.temp_dir.name, "users.sqlite3")
        webapp.initialize_database()
        connection = webapp.get_db()
        cursor = connection.execute(
            "INSERT INTO users (username, full_name, password_hash) VALUES (?, ?, ?)",
            ("maadesh", "Maadesh Rubiga", "test-hash"),
        )
        self.user_id = cursor.lastrowid
        connection.execute(
            "INSERT INTO profiles (user_id, email, phone) VALUES (?, ?, ?)",
            (self.user_id, "maadesh@example.com", "+919876543210"),
        )
        connection.execute(
            """INSERT INTO registered_faces
               (name, image_filename, feature_vector, user_id)
               VALUES (?, ?, ?, ?)""",
            ("Maadesh Rubiga", "person.jpg", b"feature", self.user_id),
        )
        connection.execute(
            """INSERT INTO registered_faces
               (name, image_filename, feature_vector, user_id)
               VALUES (?, ?, ?, NULL)""",
            ("Legacy face", "legacy.jpg", b"legacy-feature"),
        )
        connection.commit()
        connection.close()

    def tearDown(self):
        webapp.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def test_live_unmatched_face_sends_both_account_alerts(self):
        report = {
            "verdict": "LIVE PERSON",
            "face_match": {
                "detected": True,
                "matched": False,
                "status": "Account Owner NOT Matched",
            },
        }
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            with (
                patch.object(webapp, "send_email_security_alert", return_value="sent") as send_email,
                patch.object(webapp, "send_voice_security_alert", return_value="call initiated") as send_call,
            ):
                result = webapp.add_security_alert(report)

        self.assertIn("suspicious face activity", result["security_alert"]["message"])
        self.assertEqual(
            result["security_alert"]["notifications"],
            {"email": "sent", "call": "call initiated"},
        )
        self.assertTrue(result["security_alert"]["email_sent"])
        send_email.assert_called_once()
        self.assertEqual(send_email.call_args.args[0], "maadesh@example.com")
        self.assertEqual(
            send_email.call_args.args[1],
            "SECURITY ALERT – Unauthorized Face Authentication Attempt Detected",
        )
        self.assertIn("Alert Type: Unauthorized Person Detected", send_email.call_args.args[2])
        self.assertIn("Payment Status: BLOCKED", send_email.call_args.args[2])
        send_call.assert_called_once()
        self.assertEqual(send_call.call_args.args[0], "+919876543210")

    def test_duplicate_attempt_is_suppressed_but_new_attempt_sends_alert(self):
        report = {
            "verdict": "LIVE PERSON",
            "face_match": {
                "detected": True,
                "matched": False,
                "status": "Account Owner NOT Matched",
            },
        }
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            with (
                patch.object(webapp, "send_email_security_alert", return_value="sent") as send_email,
                patch.object(webapp, "send_voice_security_alert", return_value="call initiated"),
            ):
                first = webapp.add_security_alert(dict(report), attempt_id="attempt-1")
                duplicate = webapp.add_security_alert(dict(report), attempt_id="attempt-1")
                next_attempt = webapp.add_security_alert(dict(report), attempt_id="attempt-2")

        self.assertTrue(first["security_alert"]["email_sent"])
        self.assertFalse(duplicate["security_alert"]["email_sent"])
        self.assertEqual(
            duplicate["security_alert"]["notifications"]["email"],
            "suppressed (duplicate authentication attempt)",
        )
        self.assertTrue(next_attempt["security_alert"]["email_sent"])
        self.assertEqual(send_email.call_count, 2)

    def test_analyze_endpoint_blocks_unknown_person_and_dedupes_replayed_attempt(self):
        webapp.app.config["TESTING"] = True
        client = webapp.app.test_client()
        with client.session_transaction() as browser_session:
            browser_session["user_id"] = self.user_id
            browser_session["_csrf_token"] = "test-token"

        report = {
            "verdict": "LIVE PERSON",
            "auth_result": "UNAUTHORIZED",
            "face_match": {"detected": True, "matched": False},
        }
        payload = {
            "frames": ["test-frame"],
            "receiver": "Rubiga",
            "amount": "500.00",
            "mode": "payment",
            "auth_attempt_id": "f385eb85-7752-4c33-9ef8-8ee8fcc4f31c",
        }
        with (
            patch.object(webapp.engine, "analyze_batch", return_value=report),
            patch.object(webapp, "send_email_security_alert", return_value="sent") as send_email,
            patch.object(webapp, "send_voice_security_alert", return_value="call initiated"),
        ):
            first = client.post(
                "/analyze", json=payload, headers={"X-CSRF-Token": "test-token"}
            )
            replay = client.post(
                "/analyze", json=payload, headers={"X-CSRF-Token": "test-token"}
            )
            blocked = client.post(
                "/complete_payment",
                json={"receiver": "Rubiga", "amount": "500.00"},
                headers={"X-CSRF-Token": "test-token"},
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(first.get_json()["report"]["auth_result"], "UNAUTHORIZED")
        self.assertEqual(
            replay.get_json()["report"]["security_alert"]["notifications"]["email"],
            "suppressed (duplicate authentication attempt)",
        )
        self.assertEqual(blocked.status_code, 403)
        send_email.assert_called_once()

    def test_email_failure_is_reported_without_suppressing_payment_block(self):
        report = {
            "verdict": "LIVE PERSON",
            "auth_result": "UNAUTHORIZED",
            "face_match": {"detected": True, "matched": False},
        }
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            with (
                patch.object(
                    webapp,
                    "send_email_security_alert",
                    side_effect=webapp.smtplib.SMTPException("SMTP unavailable"),
                ),
                patch.object(webapp, "send_voice_security_alert", return_value="call initiated"),
            ):
                result = webapp.add_security_alert(report, attempt_id="email-failure")

        self.assertIn("failed", result["security_alert"]["notifications"]["email"])
        self.assertEqual(result["auth_result"], "UNAUTHORIZED")

    def test_security_alert_recipient_env_fallback(self):
        connection = webapp.get_db()
        connection.execute("UPDATE profiles SET email = '' WHERE user_id = ?", (self.user_id,))
        connection.commit()
        connection.close()

        report = {
            "verdict": "LIVE PERSON",
            "face_match": {"detected": True, "matched": False},
        }
        with (
            webapp.app.test_request_context("/analyze"),
            patch.dict(os.environ, {"SECURITY_ALERT_RECIPIENT": "mobile@example.com"}),
            patch.object(webapp, "send_email_security_alert", return_value="sent") as send_email,
            patch.object(webapp, "send_voice_security_alert", return_value="call initiated"),
        ):
            webapp.session["user_id"] = self.user_id
            result = webapp.add_security_alert(report)

        self.assertTrue(result["security_alert"]["email_sent"])
        self.assertEqual(send_email.call_args.args[0], "mobile@example.com")

    def test_spoof_alert_sends_even_if_account_has_not_enrolled_a_face(self):
        connection = webapp.get_db()
        connection.execute(
            "DELETE FROM registered_faces WHERE user_id = ?", (self.user_id,)
        )
        connection.commit()
        connection.close()

        report = {"verdict": "SPOOF DETECTED", "face_match": {"matched": False}}
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            with (
                patch.object(webapp, "send_email_security_alert", return_value="sent") as send_email,
                patch.object(webapp, "send_voice_security_alert", return_value="call initiated") as send_call,
            ):
                result = webapp.add_security_alert(report)

        self.assertEqual(result["security_alert"]["type"], "spoof_detected")
        send_email.assert_called_once()
        send_call.assert_called_once()

    def test_matching_live_face_does_not_send_alert(self):
        report = {
            "verdict": "LIVE PERSON",
            "face_match": {"detected": True, "matched": True},
        }
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            with patch.object(webapp, "send_email_security_alert") as send_email:
                result = webapp.add_security_alert(report)

        self.assertNotIn("security_alert", result)
        send_email.assert_not_called()

    def test_live_verdict_without_a_detected_face_does_not_send_alert(self):
        report = {
            "verdict": "LIVE PERSON",
            "face_match": {"detected": False, "matched": False},
        }
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            with patch.object(webapp, "send_email_security_alert") as send_email:
                result = webapp.add_security_alert(report)

        self.assertNotIn("security_alert", result)
        send_email.assert_not_called()

    def test_profile_saves_and_normalizes_alert_contacts(self):
        webapp.app.config["TESTING"] = True
        client = webapp.app.test_client()
        with client.session_transaction() as browser_session:
            browser_session["user_id"] = self.user_id
            browser_session["_csrf_token"] = "test-token"

        profile_page = client.get("/profile")
        self.assertEqual(profile_page.status_code, 200)
        self.assertIn(b'name="email"', profile_page.data)
        self.assertIn(b'name="phone"', profile_page.data)

        response = client.post(
            "/profile",
            data={
                "_csrf_token": "test-token",
                "email": "Maadesh@example.com",
                "phone": "+91 (98765) 43210",
            },
        )
        self.assertEqual(response.status_code, 302)
        connection = webapp.get_db()
        profile = connection.execute(
            "SELECT email, phone FROM profiles WHERE user_id = ?", (self.user_id,)
        ).fetchone()
        connection.close()
        self.assertEqual(profile["email"], "maadesh@example.com")
        self.assertEqual(profile["phone"], "+919876543210")

    def test_legacy_profile_and_face_tables_are_migrated(self):
        legacy_path = os.path.join(self.temp_dir.name, "legacy.sqlite3")
        connection = sqlite3.connect(legacy_path)
        connection.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL
            );
            CREATE TABLE profiles (
                user_id INTEGER PRIMARY KEY REFERENCES users(id),
                account_holder TEXT NOT NULL DEFAULT '',
                bank_name TEXT NOT NULL DEFAULT '',
                account_last4 TEXT NOT NULL DEFAULT '',
                ifsc TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE registered_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                feature_vector BLOB NOT NULL
            );
            """
        )
        connection.close()
        webapp.DATABASE_PATH = legacy_path
        webapp.initialize_database()
        connection = webapp.get_db()
        profile_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(profiles)")
        }
        face_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(registered_faces)")
        }
        index = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
            ("idx_registered_faces_user",),
        ).fetchone()
        connection.close()
        self.assertTrue({"email", "phone"}.issubset(profile_columns))
        self.assertIn("user_id", face_columns)
        self.assertIsNotNone(index)

    def test_face_enrollment_upsert_supports_the_partial_user_index(self):
        class FakeDetector:
            def setInputSize(self, _size):
                pass

            def detect(self, _frame):
                return None, [object()]

        class FakeRecognizer:
            def alignCrop(self, _frame, _face):
                return np.zeros((1, 1, 3), dtype=np.uint8)

            def feature(self, _aligned):
                return np.array([[0.1, 0.2]], dtype=np.float32)

        client = webapp.app.test_client()
        with client.session_transaction() as browser_session:
            browser_session["user_id"] = self.user_id
            browser_session["_csrf_token"] = "test-token"

        image = "data:image/jpeg;base64,ZmFrZQ=="
        with (
            patch.object(webapp.engine, "yunet", FakeDetector()),
            patch.object(webapp.engine, "sface", FakeRecognizer()),
            patch.object(
                webapp.cv2,
                "imdecode",
                return_value=np.zeros((10, 10, 3), dtype=np.uint8),
            ),
            patch.object(webapp.cv2, "imwrite", return_value=True),
        ):
            response = client.post(
                "/enroll_face",
                json={"image": image},
                headers={"X-CSRF-Token": "test-token"},
            )

        self.assertEqual(response.status_code, 200, response.get_json())
        connection = webapp.get_db()
        enrolled = connection.execute(
            "SELECT COUNT(*) FROM registered_faces WHERE user_id = ?", (self.user_id,)
        ).fetchone()[0]
        unassigned = connection.execute(
            "SELECT COUNT(*) FROM registered_faces WHERE user_id IS NULL"
        ).fetchone()[0]
        connection.close()
        self.assertEqual(enrolled, 1)
        self.assertEqual(unassigned, 1)

    def test_enroll_face_returns_json_on_auth_or_csrf_error(self):
        webapp.app.config["TESTING"] = True
        client = webapp.app.test_client()

        unauth_resp = client.post("/enroll_face", json={"image": "data:image/jpeg;base64,ZmFrZQ=="})
        self.assertEqual(unauth_resp.status_code, 400)
        self.assertIn("error", unauth_resp.get_json())

        with client.session_transaction() as browser_session:
            browser_session["_csrf_token"] = "test-token"
        no_login_resp = client.post(
            "/enroll_face",
            json={"image": "data:image/jpeg;base64,ZmFrZQ=="},
            headers={"X-CSRF-Token": "test-token"},
        )
        self.assertEqual(no_login_resp.status_code, 401)
        self.assertIn("error", no_login_resp.get_json())

    def test_complete_payment_requires_server_verified_session(self):
        webapp.app.config["TESTING"] = True
        client = webapp.app.test_client()
        with client.session_transaction() as browser_session:
            browser_session["user_id"] = self.user_id
            browser_session["_csrf_token"] = "test-token"

        blocked = client.post(
            "/complete_payment",
            json={"receiver": "Rubiga", "amount": "500.00"},
            headers={"X-CSRF-Token": "test-token"},
        )
        self.assertEqual(blocked.status_code, 403)

        # Re-test via Flask request context
        with webapp.app.test_request_context(
            "/complete_payment",
            method="POST",
            json={"receiver": "Rubiga", "amount": "501.00"},
        ):
            webapp.session["user_id"] = self.user_id
            webapp._record_auth_outcome(
                self.user_id,
                {
                    "auth_result": "SUCCESS",
                    "verdict": "LIVE PERSON",
                    "liveness_label": "LIVE / BONAFIDE",
                    "identity_label": "SUCCESS",
                    "confidence": "92.0%",
                    "face_match": {
                        "detected": True,
                        "matched": True,
                        "name": "Maadesh Rubiga",
                        "similarity": "94.0%",
                    },
                },
                receiver="Rubiga",
                amount="500.00",
                mode="payment",
            )
            mismatch, mismatch_status = webapp.complete_payment()
            self.assertEqual(mismatch_status, 403)

        with webapp.app.test_request_context(
            "/complete_payment",
            method="POST",
            json={"receiver": "Rubiga", "amount": "500.00"},
        ):
            webapp.session["user_id"] = self.user_id
            webapp._record_auth_outcome(
                self.user_id,
                {
                    "auth_result": "SUCCESS",
                    "verdict": "LIVE PERSON",
                    "face_match": {"detected": True, "matched": True, "name": "Owner"},
                },
                receiver="Rubiga",
                amount="500.00",
                mode="payment",
            )
            res = webapp.complete_payment()
            ok_resp, status_code = res if isinstance(res, tuple) else (res, res.status_code)
            self.assertEqual(status_code, 200)
            self.assertEqual(ok_resp.get_json()["status"], "success")

    def test_server_never_authorizes_failed_or_non_payment_authentication(self):
        failed_reports = [
            {
                "auth_result": "SUCCESS",
                "verdict": "SPOOF DETECTED",
                "face_match": {"detected": True, "matched": True},
            },
            {
                "auth_result": "SUCCESS",
                "verdict": "LIVE PERSON",
                "face_match": {"detected": False, "matched": True},
            },
        ]
        with webapp.app.test_request_context("/analyze"):
            webapp.session["user_id"] = self.user_id
            for report in failed_reports:
                webapp._record_auth_outcome(self.user_id, report)
                self.assertNotIn("authorized_payment", webapp.session)

            genuine_report = {
                "auth_result": "SUCCESS",
                "verdict": "LIVE PERSON",
                "face_match": {"detected": True, "matched": True, "name": "Owner"},
            }
            webapp._record_auth_outcome(self.user_id, genuine_report, mode="video")
            self.assertNotIn("authorized_payment", webapp.session)

    def test_new_payment_analysis_clears_previous_authorization_before_validation(self):
        webapp.app.config["TESTING"] = True
        client = webapp.app.test_client()
        with client.session_transaction() as browser_session:
            browser_session["user_id"] = self.user_id
            browser_session["_csrf_token"] = "test-token"
            browser_session["authorized_payment"] = {
                "user_id": self.user_id,
                "receiver": "Old Receiver",
                "amount": "1.00",
                "authorized_at": 9999999999,
            }

        response = client.post(
            "/analyze",
            json={
                "frames": [],
                "mode": "payment",
                "auth_attempt_id": "82ca305c-7815-49a7-976a-5251cfc03678",
            },
            headers={"X-CSRF-Token": "test-token"},
        )
        self.assertEqual(response.status_code, 400)
        with client.session_transaction() as browser_session:
            self.assertNotIn("authorized_payment", browser_session)


class LivenessQualityTests(unittest.TestCase):
    def test_low_quality_report_does_not_claim_spoof_without_strong_signal(self):
        verdict, confidence, quality_warning = _classify_liveness(
            avg_blur=np.float64(16.72),
            avg_fft=0.2196,
            avg_s1=0.1429,
            avg_s2=0.1903,
        )
        self.assertEqual(verdict, "UNCERTAIN")
        self.assertEqual(confidence, 0.0)
        self.assertTrue(quality_warning)
        self.assertIs(type(quality_warning), bool)
        json.dumps({"quality_warning": quality_warning})


    def test_low_quality_report_does_not_claim_spoof_when_only_stage1_is_low(self):
        verdict, confidence, quality_warning = _classify_liveness(
            avg_blur=11.15,
            avg_fft=0.2272,
            avg_s1=0.0003,
            avg_s2=0.1402,
        )
        self.assertEqual(verdict, "UNCERTAIN")
        self.assertEqual(confidence, 0.0)
        self.assertTrue(quality_warning)

    def test_low_quality_report_does_not_override_strong_live_s2_score(self):
        verdict, confidence, quality_warning = _classify_liveness(
            avg_blur=27.20,
            avg_fft=0.2347,
            avg_s1=0.0,
            avg_s2=0.9194,
        )
        self.assertEqual(verdict, "LIVE PERSON")
        self.assertGreater(confidence, 50.0)
        self.assertTrue(quality_warning)

    def test_low_quality_report_still_flags_a_strong_screen_signal(self):
        verdict, _confidence, quality_warning = _classify_liveness(
            avg_blur=16.72,
            avg_fft=0.40,
            avg_s1=0.1429,
            avg_s2=0.1903,
        )
        self.assertEqual(verdict, "SPOOF DETECTED")
        self.assertTrue(quality_warning)

    def test_latest_low_quality_report_is_inconclusive_not_a_spoof_alert(self):
        verdict, confidence, quality_warning = _classify_liveness(
            avg_blur=18.42,
            avg_fft=0.2302,
            avg_s1=0.0,
            avg_s2=0.0167,
        )
        self.assertEqual(verdict, "UNCERTAIN")
        self.assertEqual(confidence, 0.0)
        self.assertTrue(quality_warning)

    def test_stage3_rejects_static_photo_even_when_s2_is_high(self):
        verdict, confidence, _ = _classify_liveness(
            avg_blur=180.0,
            avg_fft=0.28,
            avg_s1=0.0,
            avg_s2=0.95,
            avg_fft_peak=9.0,
            temporal={"frames_analyzed": 8, "roi_diff": 2.1, "landmark_std": 0.004},
        )
        self.assertEqual(verdict, "SPOOF DETECTED")
        self.assertGreater(confidence, 50.0)

    def test_screen_moire_peak_flags_replay_spoof(self):
        verdict, confidence, _ = _classify_liveness(
            avg_blur=90.0,
            avg_fft=0.24,
            avg_s1=0.0,
            avg_s2=0.01,
            avg_fft_peak=35.0,
            temporal={"frames_analyzed": 6, "roi_diff": 20.0, "landmark_std": 0.03},
        )
        self.assertEqual(verdict, "SPOOF DETECTED")
        self.assertGreater(confidence, 70.0)

    def test_live_webcam_with_temporal_motion_and_clean_fft_passes(self):
        verdict, confidence, _ = _classify_liveness(
            avg_blur=120.0,
            avg_fft=0.28,
            avg_s1=0.0,
            avg_s2=0.68,
            avg_fft_peak=11.0,
            temporal={"frames_analyzed": 8, "roi_diff": 16.5, "landmark_std": 0.022},
        )
        self.assertEqual(verdict, "LIVE PERSON")
        self.assertGreater(confidence, 65.0)

    def test_voice_alert_uses_twilio_calls_api_without_external_request_in_test(self):
        response = MagicMock()
        response.status = 201
        response.__enter__.return_value = response

        with (
            patch.dict(
                os.environ,
                {
                    "TWILIO_ACCOUNT_SID": "ACtest",
                    "TWILIO_AUTH_TOKEN": "test-token",
                    "TWILIO_FROM_NUMBER": "+15005550006",
                },
            ),
            patch.object(webapp.urllib.request, "urlopen", return_value=response) as urlopen,
        ):
            status = webapp.send_voice_security_alert(
                "+917695977578",
                "Security alert for Maadesh & Rubiga.",
            )

        request = urlopen.call_args.args[0]
        payload = dict(urllib.parse.parse_qsl(request.data.decode("utf-8")))
        self.assertEqual(status, "call initiated")
        self.assertTrue(request.full_url.endswith("/Calls.json"))
        self.assertIn("To=%2B917695977578", request.data.decode("utf-8"))
        self.assertIn("Maadesh &amp; Rubiga", payload["Twiml"])

    def test_load_env_file_and_alert_channel_status(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = os.path.join(tmp_dir, ".env")
            with open(env_path, "w", encoding="utf-8") as f:
                f.write(
                    "# comment\n"
                    "SMTP_HOST=smtp.gmail.com\n"
                    'SMTP_FROM="alerts@example.com"\n'
                    "TWILIO_ACCOUNT_SID=AC123\n"
                    "TWILIO_AUTH_TOKEN=tok\n"
                    "TWILIO_FROM_NUMBER=+15005550006\n"
                )
            with patch.dict(os.environ, {}, clear=True):
                webapp.load_env_file(env_path)
                status = webapp.get_alert_channel_status()
                self.assertTrue(status["email_configured"])
                self.assertTrue(status["call_configured"])

    def test_gmail_smtp_uses_app_password_and_sends_clear_alert_content(self):
        server = MagicMock()
        server.__enter__.return_value = server
        with (
            patch.dict(
                os.environ,
                {
                    "SMTP_HOST": "smtp.gmail.com",
                    "SMTP_PORT": "587",
                    "SMTP_USERNAME": "alerts@gmail.com",
                    "SMTP_PASSWORD": "test-app-password",
                    "SMTP_FROM": "alerts@gmail.com",
                    "SMTP_USE_SSL": "false",
                },
            ),
            patch.object(webapp.smtplib, "SMTP", return_value=server) as smtp,
        ):
            status = webapp.send_email_security_alert(
                "owner@gmail.com",
                "SECURITY ALERT: Unauthorized Face Detected",
                "Identity mismatch. Payment Status: BLOCKED.",
            )

        self.assertEqual(status, "sent")
        smtp.assert_called_once_with("smtp.gmail.com", 587, timeout=10)
        server.starttls.assert_called_once()
        server.login.assert_called_once_with("alerts@gmail.com", "test-app-password")
        message = server.send_message.call_args.args[0]
        self.assertEqual(message["To"], "owner@gmail.com")
        self.assertIn("SECURITY ALERT", message["Subject"])
        self.assertIn("Payment Status: BLOCKED.", message.get_content())


class RegisteredFaceDatabaseTests(unittest.TestCase):
    def test_registered_faces_load_from_configured_database_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = os.path.join(temp_dir, "users.sqlite3")
            feature = np.array([0.1, 0.2], dtype=np.float32)
            connection = sqlite3.connect(database_path)
            connection.execute(
                """CREATE TABLE registered_faces (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    image_filename TEXT NOT NULL,
                    feature_vector BLOB NOT NULL,
                    user_id INTEGER
                )"""
            )
            connection.executemany(
                """INSERT INTO registered_faces
                   (id, name, image_filename, feature_vector, user_id)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (1, "Owner", "owner.jpg", feature.tobytes(), 7),
                    (2, "Other account", "other.jpg", feature.tobytes(), 8),
                    (3, "Unassigned", "legacy.jpg", feature.tobytes(), None),
                ],
            )
            connection.commit()
            connection.close()

            engine = AnalysisEngine.__new__(AnalysisEngine)
            engine.database_path = database_path
            faces = engine.load_registered_faces(user_id=7)

        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0]["name"], "Owner")
        self.assertEqual(faces[0]["image_filename"], "owner.jpg")
        np.testing.assert_array_equal(faces[0]["feature"], feature.reshape(1, -1))


if __name__ == "__main__":
    unittest.main()
