from datetime import datetime
from functools import wraps
import hmac
import logging
from logging.handlers import RotatingFileHandler
import re
import secrets
import sqlite3
import time
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_from_directory, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
import os
import cv2
import numpy as np
import base64
import tempfile
import smtplib
import uuid
import urllib.error
import urllib.parse
import urllib.request
from email.message import EmailMessage
from email.utils import parseaddr
from xml.sax.saxutils import escape
from analysis_engine import AnalysisEngine

# Define base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)


def load_env_file(env_path):
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


load_env_file(os.path.join(BASE_DIR, ".env"))
load_env_file(os.path.join(PARENT_DIR, ".env"))

# Allowed video extensions
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
ALLOWED_ENROLL_ANGLES = {'front', 'left', 'right'}

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.jinja_env.auto_reload = True
app.config.update(
    SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
DATABASE_PATH = os.path.join(PARENT_DIR, "instance", "users.sqlite3")
os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)


def configure_audit_logging():
    log_path = os.path.join(os.path.dirname(DATABASE_PATH), "security_audit.log")
    logger = logging.getLogger("upi_security_audit")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


audit_logger = configure_audit_logging()


def get_db():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    connection = get_db()
    try:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS profiles (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                account_holder TEXT NOT NULL DEFAULT '',
                bank_name TEXT NOT NULL DEFAULT '',
                account_last4 TEXT NOT NULL DEFAULT '',
                ifsc TEXT NOT NULL DEFAULT '',
                email TEXT NOT NULL DEFAULT '',
                phone TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS registered_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                feature_vector BLOB NOT NULL,
                user_id INTEGER REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS registered_face_angles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                angle TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                feature_vector BLOB NOT NULL,
                UNIQUE(user_id, angle)
            );
            CREATE TABLE IF NOT EXISTS auth_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                receiver TEXT NOT NULL DEFAULT '',
                amount TEXT NOT NULL DEFAULT '',
                identity_status TEXT NOT NULL,
                liveness_status TEXT NOT NULL,
                liveness_confidence TEXT NOT NULL,
                auth_result TEXT NOT NULL,
                alert_status TEXT NOT NULL DEFAULT 'none'
            );
            CREATE TABLE IF NOT EXISTS security_alert_attempts (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                attempt_id TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, attempt_id)
            );
        """)
        face_columns = {row[1] for row in connection.execute("PRAGMA table_info(registered_faces)")}
        if "user_id" not in face_columns:
            connection.execute("ALTER TABLE registered_faces ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE")
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_registered_faces_user "
            "ON registered_faces(user_id) WHERE user_id IS NOT NULL"
        )
        profile_columns = {row[1] for row in connection.execute("PRAGMA table_info(profiles)")}
        if "email" not in profile_columns:
            connection.execute("ALTER TABLE profiles ADD COLUMN email TEXT NOT NULL DEFAULT ''")
        if "phone" not in profile_columns:
            connection.execute("ALTER TABLE profiles ADD COLUMN phone TEXT NOT NULL DEFAULT ''")
        connection.commit()
    finally:
        connection.close()


initialize_database()


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            if (
                request.path.startswith("/analyze")
                or request.path.startswith("/reports/")
                or request.path in {"/enroll_face", "/complete_payment", "/test_alert_email", "/auth_logs"}
            ):
                return jsonify({"error": "Please sign in to continue."}), 401
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped_view


@app.context_processor
def inject_template_helpers():
    def csrf_token():
        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_urlsafe(32)
        return session["_csrf_token"]
    return {"csrf_token": csrf_token}


@app.before_request
def protect_state_changes():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        submitted_token = request.form.get("_csrf_token") or request.headers.get("X-CSRF-Token", "")
        session_token = session.get("_csrf_token", "")
        if not session_token or not hmac.compare_digest(submitted_token, session_token):
            if (
                request.path.startswith("/analyze")
                or request.path in {"/enroll_face", "/complete_payment", "/test_alert_email"}
            ):
                return jsonify({"error": "Invalid request token. Reload the page and try again."}), 400
            abort(400, description="Invalid request token. Reload the page and try again.")


# Initialize Analysis Engine
engine = AnalysisEngine(PARENT_DIR, database_path=DATABASE_PATH)


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": "File too large. Maximum size is 100MB."}), 413


def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


def extract_frames_from_video(video_path, num_frames=60):
    """Extract evenly spaced frames from a video file."""
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        step = 1
        num_frames = total_frames
    else:
        step = total_frames // num_frames

    for idx in [i * step for i in range(num_frames)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            base64_frame = base64.b64encode(buffer).decode('utf-8')
            frames.append(f"data:image/jpeg;base64,{base64_frame}")

    cap.release()
    return frames


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("index"))
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        full_name = request.form.get("full_name", "").strip()
        password = request.form.get("password", "")

        if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
            flash("Username must be 3–32 characters: letters, numbers, dot, underscore or hyphen.")
        elif not full_name or len(full_name) > 80:
            flash("Enter your name (up to 80 characters).")
        elif len(password) < 10 or len(password) > 128:
            flash("Password must be between 10 and 128 characters.")
        else:
            connection = get_db()
            try:
                cursor = connection.execute(
                    "INSERT INTO users (username, full_name, password_hash) VALUES (?, ?, ?)",
                    (username, full_name, generate_password_hash(password)),
                )
                connection.execute("INSERT INTO profiles (user_id) VALUES (?)", (cursor.lastrowid,))
                connection.commit()
            except sqlite3.IntegrityError:
                connection.rollback()
                flash("That username is already taken.")
            else:
                session.clear()
                session["user_id"] = cursor.lastrowid
                session["username"] = username
                return redirect(url_for("index"))
            finally:
                connection.close()
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("index"))
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        connection = get_db()
        try:
            user = connection.execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        finally:
            connection.close()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("index"))
        flash("Username or password is incorrect.")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))


def _get_smtp_settings():
    username = os.environ.get("SMTP_USERNAME", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "")
    host = os.environ.get("SMTP_HOST", "").strip() or ("smtp.gmail.com" if username and password else "")
    sender = os.environ.get("SMTP_FROM", "").strip() or username
    return host, sender, username, password


def get_alert_channel_status():
    smtp_host, smtp_from, smtp_user, smtp_pass = _get_smtp_settings()
    email_ready = bool(smtp_host and smtp_from and (bool(smtp_user) == bool(smtp_pass)))

    twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    twilio_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
    twilio_from = os.environ.get("TWILIO_FROM_NUMBER", "").strip()
    call_ready = bool(twilio_sid and twilio_token and twilio_from)

    default_recipient = os.environ.get("SECURITY_ALERT_RECIPIENT", "").strip().lower()

    return {
        "email_configured": email_ready,
        "call_configured": call_ready,
        "default_recipient": default_recipient,
    }


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "POST":
        account_holder = request.form.get("account_holder", "").strip()
        bank_name = request.form.get("bank_name", "").strip()
        account_last4 = request.form.get("account_last4", "").strip()
        ifsc = request.form.get("ifsc", "").strip().upper()
        email = request.form.get("email", "").strip().lower()
        phone = re.sub(r"[()\s-]", "", request.form.get("phone", "").strip())
        has_bank_info = any((account_holder, bank_name, account_last4, ifsc))

        if has_bank_info and not all((account_holder, bank_name, account_last4, ifsc)):
            flash("Fill in all bank fields, or leave all of them blank.")
        elif len(account_holder) > 80 or len(bank_name) > 80:
            flash("Account holder and bank name must be 80 characters or fewer.")
        elif has_bank_info and not re.fullmatch(r"[0-9]{4}", account_last4):
            flash("For your safety, enter only the last four account digits.")
        elif has_bank_info and not re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", ifsc):
            flash("Enter a valid 11-character IFSC code.")
        elif email and (
            len(email) > 254
            or parseaddr(email)[1] != email
            or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email)
        ):
            flash("Enter a valid email address.")
        elif phone and not re.fullmatch(r"\+[1-9][0-9]{7,14}", phone):
            flash("Enter a valid phone number in international format, such as +919876543210.")
        else:
            connection = get_db()
            try:
                connection.execute(
                    """UPDATE profiles SET account_holder = ?, bank_name = ?,
                       account_last4 = ?, ifsc = ?, email = ?, phone = ?
                       WHERE user_id = ?""",
                    (account_holder, bank_name, account_last4, ifsc, email, phone, session["user_id"]),
                )
                connection.commit()
            finally:
                connection.close()
            flash("Profile saved.")
            return redirect(url_for("profile"))

    connection = get_db()
    try:
        user = connection.execute(
            "SELECT username, full_name FROM users WHERE id = ?", (session["user_id"],)
        ).fetchone()
        bank = connection.execute(
            """SELECT account_holder, bank_name, account_last4, ifsc, email, phone
               FROM profiles WHERE user_id = ?""",
            (session["user_id"],),
        ).fetchone()
        enrolled_angles = [
            row["angle"]
            for row in connection.execute(
                "SELECT angle FROM registered_face_angles WHERE user_id = ?",
                (session["user_id"],),
            ).fetchall()
        ]
        primary_face = connection.execute(
            "SELECT image_filename FROM registered_faces WHERE user_id = ?",
            (session["user_id"],),
        ).fetchone()
    finally:
        connection.close()
    return render_template(
        "profile.html",
        user=user,
        bank=bank,
        alert_config=get_alert_channel_status(),
        enrolled_angles=enrolled_angles,
        primary_face=primary_face,
    )


@app.route('/')
@login_required
def index():
    connection = get_db()
    try:
        enrolled_face = connection.execute(
            "SELECT id, name, image_filename FROM registered_faces WHERE user_id = ?",
            (session["user_id"],),
        ).fetchone()
        recent_logs = [
            dict(row)
            for row in connection.execute(
                """SELECT created_at, receiver, amount, identity_status,
                          liveness_status, liveness_confidence, auth_result, alert_status
                   FROM auth_logs WHERE user_id = ?
                   ORDER BY id DESC LIMIT 8""",
                (session["user_id"],),
            ).fetchall()
        ]
    finally:
        connection.close()
    return render_template(
        'index.html',
        username=session["username"],
        enrolled_face=dict(enrolled_face) if enrolled_face else None,
        alert_config=get_alert_channel_status(),
        recent_logs=recent_logs,
    )


@app.route('/auth_logs', methods=['GET'])
@login_required
def get_auth_logs():
    connection = get_db()
    try:
        rows = [
            dict(row)
            for row in connection.execute(
                """SELECT created_at, receiver, amount, identity_status,
                          liveness_status, liveness_confidence, auth_result, alert_status
                   FROM auth_logs WHERE user_id = ?
                   ORDER BY id DESC LIMIT 10""",
                (session["user_id"],),
            ).fetchall()
        ]
    finally:
        connection.close()
    return jsonify({"logs": rows})


def send_email_security_alert(recipient, subject, body):
    host, sender, username, password = _get_smtp_settings()
    if not host or not sender:
        return "not configured (set SMTP_HOST and SMTP_FROM)"
    if bool(username) != bool(password):
        return "not configured (set both SMTP_USERNAME and SMTP_PASSWORD)"

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = recipient
    message.set_content(body)

    port = int(os.environ.get("SMTP_PORT", "587"))
    timeout = 10
    use_ssl = os.environ.get("SMTP_USE_SSL", "").lower() in {"1", "true", "yes"}
    smtp_class = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP
    with smtp_class(host, port, timeout=timeout) as server:
        if not use_ssl:
            server.starttls()
        if username:
            server.login(username, password)
        server.send_message(message)
    return "sent"


def send_voice_security_alert(recipient, body):
    account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
    sender = os.environ.get("TWILIO_FROM_NUMBER", "").strip()
    if not account_sid or not auth_token or not sender:
        return "not configured (set Twilio account SID, auth token, and voice-enabled from number)"

    endpoint = (
        "https://api.twilio.com/2010-04-01/Accounts/"
        f"{urllib.parse.quote(account_sid, safe='')}/Calls.json"
    )
    twiml = f'<Response><Say language="en-IN">{escape(body)}</Say></Response>'
    payload = urllib.parse.urlencode(
        {"To": recipient, "From": sender, "Twiml": twiml}
    ).encode("utf-8")
    credentials = base64.b64encode(f"{account_sid}:{auth_token}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Authorization": f"Basic {credentials}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"Voice provider returned HTTP {response.status}")
    return "call initiated"


def _build_security_email(holder_name, is_spoof, is_matched, detection_time):
    subject = "SECURITY ALERT – Unauthorized Face Authentication Attempt Detected"
    if not is_matched:
        alert_type = "Unauthorized Person Detected"
        identity_status = "FAILED"
        liveness_status = "Spoof Signals Detected" if is_spoof else "Captured Face Detected"
        security_status = "Unauthorized Access Attempt"
        summary_line = "An unknown person attempted to authenticate a payment using your account."
    else:
        alert_type = "Spoof Attack Detected on Account Owner Identity"
        identity_status = "MATCHED (Liveness Failed)"
        liveness_status = "SPOOF / Presentation Attack Detected"
        security_status = "Suspicious Spoofing Attempt"
        summary_line = (
            "A spoofed face presentation (photo or recorded video) resembling your "
            "registered face was used to attempt a payment."
        )

    body = (
        "Dear Account Holder,\n\n"
        "A suspicious face authentication attempt has been detected in your UPI payment application.\n\n"
        "Security Details:\n"
        f"- Alert Type: {alert_type}\n"
        f"- Account Holder: {holder_name}\n"
        f"- Identity Verification: {identity_status}\n"
        f"- Liveness Status: {liveness_status}\n"
        "- Payment Status: BLOCKED\n"
        f"- Date and Time: {detection_time}\n"
        f"- Security Status: {security_status}\n\n"
        f"{summary_line}\n\n"
        "For your security, the payment authentication has been blocked.\n\n"
        "Please check your account and take appropriate security precautions.\n\n"
        "Regards,\n"
        "UPI Face Authentication Security System\n"
    )
    return subject, body


def _claim_security_alert_attempt(user_id, attempt_id, alert_type):
    connection = get_db()
    try:
        cursor = connection.execute(
            """INSERT OR IGNORE INTO security_alert_attempts
               (user_id, attempt_id, alert_type, created_at)
               VALUES (?, ?, ?, ?)""",
            (user_id, attempt_id, alert_type, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        connection.commit()
        return cursor.rowcount == 1
    finally:
        connection.close()


def add_security_alert(report, send_notifications=True, attempt_id=None):
    if not report:
        return report
    verdict = str(report.get("verdict", "")).upper()
    face_match = report.get("face_match") or {}
    is_spoof = verdict.startswith("SPOOF")
    is_matched = bool(face_match.get("matched", False))
    is_live_mismatch = (
        verdict.startswith("LIVE")
        and face_match.get("detected", False)
        and not is_matched
    )
    is_unmatched_attempt = not is_matched and face_match.get("detected", False)
    if not (is_spoof or is_live_mismatch or is_unmatched_attempt):
        return report

    connection = get_db()
    try:
        profile = connection.execute(
            """SELECT p.account_holder, p.email, p.phone, u.full_name
               FROM profiles p JOIN users u ON u.id = p.user_id
               WHERE p.user_id = ?""",
            (session["user_id"],),
        ).fetchone()
    finally:
        connection.close()

    if not profile:
        return report

    holder_name = profile["account_holder"] or profile["full_name"]
    alert_type = "spoof_detected" if is_spoof else "account_mismatch"
    attempt_id = str(attempt_id or uuid.uuid4())
    alert_message = (
        f"Security alert for {holder_name}: suspicious face activity "
        + (
            "(unauthorized person) was detected during account verification. Payment was blocked."
            if not is_matched
            else "was detected during account verification. Payment was blocked."
        )
    )

    delivery = {}
    if not send_notifications:
        delivery["email"] = "not sent (live preview mode)"
        delivery["call"] = "not initiated (live preview mode)"
    elif not _claim_security_alert_attempt(session["user_id"], attempt_id, alert_type):
        delivery["email"] = "suppressed (duplicate authentication attempt)"
        delivery["call"] = "suppressed (duplicate authentication attempt)"
    else:
        recipient_email = (profile["email"] or "").strip() or os.environ.get("SECURITY_ALERT_RECIPIENT", "").strip()
        detection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        subject, body = _build_security_email(holder_name, is_spoof, is_matched, detection_time)

        if recipient_email:
            try:
                delivery["email"] = send_email_security_alert(recipient_email, subject, body)
            except (OSError, smtplib.SMTPException, ValueError, RuntimeError) as error:
                app.logger.exception("Failed to send security alert email")
                delivery["email"] = f"failed (check server logs: {type(error).__name__})"
        else:
            delivery["email"] = "not sent (configure your email in Profile or SECURITY_ALERT_RECIPIENT)"

        if profile["phone"]:
            try:
                delivery["call"] = send_voice_security_alert(profile["phone"], alert_message)
            except (OSError, urllib.error.URLError, ValueError, RuntimeError) as error:
                app.logger.exception("Failed to initiate security alert call")
                delivery["call"] = f"failed (check server logs: {type(error).__name__})"
        else:
            delivery["call"] = "not initiated (add a phone number in your profile)"

    audit_logger.warning(
        "SECURITY_ALERT user_id=%s type=%s email_status=%s call_status=%s",
        session.get("user_id"),
        alert_type,
        delivery.get("email"),
        delivery.get("call"),
    )

    report["security_alert"] = {
        "type": alert_type,
        "account_holder": holder_name,
        "message": alert_message,
        "email_sent": delivery.get("email") == "sent",
        "notifications": delivery,
    }
    return report


def _record_auth_outcome(user_id, report, receiver="", amount="", mode="payment"):
    """Update server-side payment authorization and persist audit log."""
    auth_result = report.get("auth_result", "BLOCKED")
    liveness_status = report.get("liveness_label", report.get("verdict", "UNVERIFIED"))
    identity_status = report.get("identity_label", "UNAUTHORIZED")
    confidence = report.get("confidence", "0.0%")
    face_match = report.get("face_match") or {}
    security_alert = report.get("security_alert") or {}
    email_status = (security_alert.get("notifications") or {}).get("email", "none")

    if mode != "live":
        if (
            mode == "payment"
            and auth_result == "SUCCESS"
            and str(report.get("verdict", "")).upper() == "LIVE PERSON"
            and face_match.get("detected")
            and face_match.get("matched")
        ):
            session["authorized_payment"] = {
                "user_id": user_id,
                "receiver": str(receiver or ""),
                "amount": str(amount or ""),
                "owner_name": face_match.get("name", ""),
                "similarity": face_match.get("similarity", ""),
                "confidence": confidence,
                "authorized_at": time.time(),
            }
        else:
            session.pop("authorized_payment", None)

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        connection = get_db()
        try:
            connection.execute(
                """INSERT INTO auth_logs
                   (user_id, created_at, receiver, amount, identity_status,
                    liveness_status, liveness_confidence, auth_result, alert_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id,
                    created_at,
                    str(receiver or "")[:80],
                    str(amount or "")[:24],
                    identity_status,
                    liveness_status,
                    confidence,
                    auth_result,
                    email_status,
                ),
            )
            connection.commit()
        finally:
            connection.close()

        audit_logger.info(
            "AUTH_ATTEMPT user_id=%s receiver=%r amount=%r identity=%s liveness=%s conf=%s result=%s alert=%s",
            user_id,
            receiver,
            amount,
            identity_status,
            liveness_status,
            confidence,
            auth_result,
            email_status,
        )


@app.route('/test_alert_email', methods=['POST'])
@login_required
def test_alert_email():
    connection = get_db()
    try:
        profile = connection.execute(
            """SELECT p.account_holder, p.email, u.full_name
               FROM profiles p JOIN users u ON u.id = p.user_id
               WHERE p.user_id = ?""",
            (session["user_id"],),
        ).fetchone()
    finally:
        connection.close()

    recipient_email = (
        (profile["email"] if profile else "").strip()
        or os.environ.get("SECURITY_ALERT_RECIPIENT", "").strip()
    )
    if not recipient_email:
        return jsonify({"error": "No recipient email configured. Save an email in your profile or set SECURITY_ALERT_RECIPIENT."}), 400

    holder_name = (profile["account_holder"] or profile["full_name"]) if profile else session.get("username", "Account Owner")
    subject, body = _build_security_email(
        holder_name,
        is_spoof=False,
        is_matched=False,
        detection_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    try:
        status = send_email_security_alert(recipient_email, f"[TEST] {subject}", body)
    except (OSError, smtplib.SMTPException, ValueError, RuntimeError) as error:
        app.logger.exception("Failed to send test alert email")
        return jsonify({"error": f"Failed to send test email: {type(error).__name__}: {error}"}), 500

    if status != "sent":
        return jsonify({"error": f"Email {status}"}), 400
    audit_logger.info("TEST_EMAIL_SENT user_id=%s recipient=%s", session["user_id"], recipient_email)
    return jsonify({
        "status": "success",
        "message": (
            f"Gmail SMTP accepted the test alert for {recipient_email}. "
            "Inbox and phone notification delivery are not confirmed."
        ),
    })


@app.route('/enroll_face', methods=['POST'])
@login_required
def enroll_face():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image", "")
    angle = str(data.get("angle", "front")).strip().lower()
    if angle not in ALLOWED_ENROLL_ANGLES:
        angle = "front"
    if "," not in image_data:
        return jsonify({"error": "No face image received."}), 400
    try:
        encoded = image_data.split(",", 1)[1]
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode captured image")
        if engine.yunet is None or engine.sface is None:
            return jsonify({"error": "Face enrollment models are unavailable."}), 503

        height, width = frame.shape[:2]
        engine.yunet.setInputSize((width, height))
        _, faces = engine.yunet.detect(frame)
        if faces is None or len(faces) == 0:
            return jsonify({"error": "No face detected. Look directly at the camera and retry."}), 422

        face = faces[0] if len(faces) == 1 else max(faces, key=lambda f: float(f[2] * f[3]))
        aligned = engine.sface.alignCrop(frame, face)
        feature = engine.sface.feature(aligned)

        connection = get_db()
        try:
            user = connection.execute(
                "SELECT username, full_name FROM users WHERE id = ?",
                (session["user_id"],),
            ).fetchone()
            if user is None:
                return jsonify({"error": "Account not found."}), 404

            image_dir = os.path.join(BASE_DIR, "static", "registered_faces")
            os.makedirs(image_dir, exist_ok=True)
            angle_filename = f"person_{session['user_id']}_{angle}.jpg"
            cv2.imwrite(os.path.join(image_dir, angle_filename), frame)

            connection.execute(
                """INSERT INTO registered_face_angles (user_id, angle, image_filename, feature_vector)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(user_id, angle) DO UPDATE SET
                   image_filename = excluded.image_filename,
                   feature_vector = excluded.feature_vector""",
                (session["user_id"], angle, angle_filename, feature.tobytes()),
            )

            # Always keep primary registered_faces row populated (front updates it, or first enrollment creates it)
            has_primary = connection.execute(
                "SELECT 1 FROM registered_faces WHERE user_id = ?", (session["user_id"],)
            ).fetchone()
            if angle == "front" or not has_primary:
                primary_filename = f"person_{session['user_id']}.jpg"
                cv2.imwrite(os.path.join(image_dir, primary_filename), frame)
                connection.execute(
                    """INSERT INTO registered_faces (name, image_filename, feature_vector, user_id)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(user_id) WHERE user_id IS NOT NULL DO UPDATE SET
                       name = excluded.name,
                       image_filename = excluded.image_filename,
                       feature_vector = excluded.feature_vector""",
                    (user["full_name"], primary_filename, feature.tobytes(), session["user_id"]),
                )
            connection.commit()
        finally:
            connection.close()
        return jsonify({
            "status": "success",
            "angle": angle,
            "message": f"Your {angle} face angle is now enrolled for this account.",
        })
    except Exception as error:
        return jsonify({"error": f"Face enrollment failed: {str(error)}"}), 500


@app.route('/analyze_video', methods=['POST'])
@login_required
def analyze_video():
    """Analyze an uploaded video file for spoof detection."""
    try:
        if 'video' not in request.files:
            return jsonify({"error": "No video file in request"}), 400
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({"error": "No video file selected"}), 400
        if not allowed_video_file(video_file.filename):
            return jsonify({"error": f"Invalid file type. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"}), 400

        import uuid
        tmp_filename = f"video_upload_{uuid.uuid4().hex}.mp4"
        tmp_path = os.path.join(tempfile.gettempdir(), tmp_filename)
        video_file.save(tmp_path)

        try:
            frames = extract_frames_from_video(tmp_path, num_frames=60)
            if not frames:
                return jsonify({"error": "Could not extract frames from video"}), 400
            report = engine.analyze_batch(frames, user_id=session["user_id"])
            report = add_security_alert(report, send_notifications=True)
            _record_auth_outcome(session["user_id"], report, mode="video")
            return jsonify({"status": "success", "report": report})
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    except Exception as e:
        print(f"Error during video analysis: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    try:
        data = request.json or {}
        frames = data.get('frames', [])
        receiver = data.get('receiver', '')
        amount = data.get('amount', '')
        mode = data.get('mode', 'payment')
        attempt_id = data.get("auth_attempt_id")
        if mode == "payment":
            session.pop("authorized_payment", None)
            try:
                attempt_id = str(uuid.UUID(str(attempt_id)))
            except (ValueError, TypeError, AttributeError):
                return jsonify({"error": "A valid authentication attempt ID is required."}), 400

        if not frames:
            return jsonify({"error": "No frames received"}), 400

        report = engine.analyze_batch(frames, user_id=session["user_id"])
        send_notifications = mode != "live"
        report = add_security_alert(
            report,
            send_notifications=send_notifications,
            attempt_id=attempt_id if mode == "payment" else None,
        )
        _record_auth_outcome(session["user_id"], report, receiver=receiver, amount=amount, mode=mode)

        return jsonify({"status": "success", "report": report})

    except Exception as e:
        print(f"Error during analysis: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/complete_payment', methods=['POST'])
@login_required
def complete_payment():
    data = request.get_json(silent=True) or {}
    receiver = str(data.get("receiver", "")).strip()
    amount = str(data.get("amount", "")).strip()
    auth = session.get("authorized_payment")

    if not auth or auth.get("user_id") != session["user_id"]:
        audit_logger.warning("PAYMENT_BLOCKED user_id=%s reason=missing_verification", session["user_id"])
        return jsonify({"error": "Payment blocked: complete face identity and liveness verification first."}), 403

    if (time.time() - auth.get("authorized_at", 0)) > 300:
        session.pop("authorized_payment", None)
        return jsonify({"error": "Face verification expired. Please re-verify your face."}), 403

    if auth.get("receiver") != receiver:
        return jsonify({"error": "Receiver mismatch with verified payment session."}), 403
    if auth.get("amount") != amount:
        return jsonify({"error": "Amount mismatch with verified payment session."}), 403

    reference_id = f"UPI-{int(time.time() * 1000)}"
    audit_logger.info(
        "PAYMENT_COMPLETED user_id=%s owner=%r receiver=%r amount=%r ref=%s",
        session["user_id"],
        auth.get("owner_name"),
        receiver or auth.get("receiver"),
        amount or auth.get("amount"),
        reference_id,
    )
    session.pop("authorized_payment", None)
    return jsonify({
        "status": "success",
        "reference_id": reference_id,
        "owner_name": auth.get("owner_name"),
        "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route('/reports/<path:filename>')
@login_required
def serve_report(filename):
    return send_from_directory(os.path.join(BASE_DIR, "processed_reports"), filename)


if __name__ == '__main__':
    print("Starting Web Server...")
    print("Go to http://127.0.0.1:5000 in your browser.")
    app.run(host='127.0.0.1', port=5000, debug=False)
