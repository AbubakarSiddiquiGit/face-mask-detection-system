from flask import Flask, render_template, request, redirect, url_for, session, Response, flash, jsonify
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import os
from functools import wraps
import io
import csv
import cv2
import base64
import numpy as np
from detection import detect_masks_in_frame, process_image_from_bytes
from database import init_db

# --- Automatic Database Initialization ---
# Always run init_db; it uses IF NOT EXISTS and is safe to call multiple times.
print("Ensuring database, config, and default admin exist...")
init_db()
print("Database ready.")

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)


# --- Database Helper Functions ---
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn


def get_config():
    """Load configuration key/value pairs into a dict."""
    conn = get_db_connection()
    rows = conn.execute('SELECT key, value FROM config').fetchall()
    conn.close()
    config = {row['key']: row['value'] for row in rows}
    config.setdefault('camera_index', '0')
    config.setdefault('detection_threshold', '0.5')
    return config


# --- Decorators for authentication ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('user_role') not in ['Admin', 'Super Admin']:
            flash("You do not have permission to access this page.", "danger")
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated_function


# --- Authentication Routes ---
@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ?', (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            if user['active']:
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['user_role'] = user['role']
                return redirect(url_for('dashboard'))
            else:
                flash(
                    "Your account is inactive. Please contact an administrator.",
                    "warning"
                )
        else:
            flash("Invalid username or password.", "danger")

    return render_template('login.html', mode='login')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')

        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (username, password, role, active) '
                'VALUES (?, ?, ?, ?)',
                (username, hashed_password, 'Operator', False)
            )
            conn.commit()
            flash(
                "Registration successful! Your account must be activated by an administrator.",
                "success"
            )
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Username already exists.", "danger")
        finally:
            conn.close()

    return render_template('login.html', mode='register')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# --- Main Application Routes ---
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')


@app.route('/image-detection', methods=['GET', 'POST'])
@login_required
def image_detection():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file:
            image_bytes = file.read()
            frame = process_image_from_bytes(image_bytes)

            config_values = get_config()
            threshold = float(config_values.get('detection_threshold', '0.5'))
            results, processed_frame = detect_masks_in_frame(frame, threshold=threshold)

            # Log the detection event
            no_mask_count = sum(1 for r in results if r['label'] == 'No Mask')
            conn = get_db_connection()
            conn.execute(
                'INSERT INTO logs (mode, total_faces, no_mask_faces) VALUES (?, ?, ?)',
                ('Image', len(results), no_mask_count)
            )
            conn.commit()
            conn.close()

            # Encode processed image to display on the page
            _, buffer = cv2.imencode('.jpg', processed_frame)
            img_str = base64.b64encode(buffer).decode('utf-8')
            img_data = f"data:image/jpeg;base64,{img_str}"

            return render_template(
                'image_detection.html',
                results=results,
                image_data=img_data
            )

    return render_template('image_detection.html')


@app.route('/live-detection')
@login_required
def live_detection():
    return render_template('live_detection.html')


@app.route('/process_frame', methods=['POST'])
@login_required
def process_frame():
    data = request.get_json()
    img_data = base64.b64decode(data['image'].split(',')[1])
    np_arr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    config_values = get_config()
    threshold = float(config_values.get('detection_threshold', '0.5'))
    results, _ = detect_masks_in_frame(frame, threshold=threshold)

    # Log if faces are detected
    if results:
        no_mask_count = sum(1 for r in results if r['label'] == 'No Mask')
        conn = get_db_connection()
        conn.execute(
            'INSERT INTO logs (mode, total_faces, no_mask_faces) VALUES (?, ?, ?)',
            ('Live', len(results), no_mask_count)
        )
        conn.commit()
        conn.close()

    return jsonify(results)


# --- Admin Routes ---
@app.route('/logs')
@login_required
@admin_required
def logs():
    conn = get_db_connection()
    logs_data = conn.execute(
        'SELECT * FROM logs ORDER BY timestamp DESC'
    ).fetchall()
    conn.close()
    return render_template('logs.html', logs=logs_data)


@app.route('/export_logs')
@login_required
@admin_required
def export_logs():
    conn = get_db_connection()
    logs_data = conn.execute(
        'SELECT * FROM logs ORDER BY timestamp DESC'
    ).fetchall()
    conn.close()

    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['ID', 'Timestamp', 'Mode', 'Total Faces', 'No Mask Faces'])
    for row in logs_data:
        cw.writerow(
            [row['id'], row['timestamp'], row['mode'],
             row['total_faces'], row['no_mask_faces']]
        )

    output = Response(si.getvalue(), mimetype='text/csv')
    output.headers["Content-Disposition"] = "attachment; filename=detection_logs.csv"
    return output


@app.route('/users')
@login_required
@admin_required
def users():
    conn = get_db_connection()
    users_data = conn.execute('SELECT * FROM users').fetchall()
    conn.close()
    return render_template('users.html', users=users_data)


@app.route('/users/add', methods=['POST'])
@login_required
@admin_required
def add_user():
    username = request.form['username']
    password = request.form['password']
    role = request.form['role']
    active = 'active' in request.form
    hashed_password = generate_password_hash(password, method='pbkdf2:sha256')

    conn = get_db_connection()
    try:
        conn.execute(
            'INSERT INTO users (username, password, role, active) '
            'VALUES (?, ?, ?, ?)',
            (username, hashed_password, role, active)
        )
        conn.commit()
        flash('User added successfully.', 'success')
    except sqlite3.IntegrityError:
        flash('Username already exists.', 'danger')
    finally:
        conn.close()
    return redirect(url_for('users'))


@app.route('/users/edit/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def edit_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT role FROM users WHERE id = ?', (user_id,)).fetchone()
    if user and user['role'] == 'Super Admin':
        flash('Super Admin account cannot be modified.', 'danger')
        conn.close()
        return redirect(url_for('users'))

    role = request.form['role']
    active = 'active' in request.form

    conn.execute(
        'UPDATE users SET role = ?, active = ? WHERE id = ?',
        (role, active, user_id)
    )
    conn.commit()
    conn.close()
    flash('User updated successfully.', 'success')
    return redirect(url_for('users'))


@app.route('/users/delete/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def delete_user(user_id):
    if user_id == session.get('user_id'):
        flash('You cannot delete your own account.', 'danger')
        return redirect(url_for('users'))
    conn = get_db_connection()
    user = conn.execute('SELECT role FROM users WHERE id = ?', (user_id,)).fetchone()
    if user and user['role'] == 'Super Admin':
        flash('Super Admin account cannot be deleted.', 'danger')
        conn.close()
        return redirect(url_for('users'))

    conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
    conn.commit()
    conn.close()
    flash('User deleted successfully.', 'success')
    return redirect(url_for('users'))


@app.route('/config', methods=['GET', 'POST'])
@login_required
@admin_required
def config():
    conn = get_db_connection()

    if request.method == 'POST':
        action = request.form.get('action', 'save')

        if action == 'reset':
            conn.execute(
                "REPLACE INTO config (key, value) VALUES (?, ?)",
                ('camera_index', '0')
            )
            conn.execute(
                "REPLACE INTO config (key, value) VALUES (?, ?)",
                ('detection_threshold', '0.5')
            )
            conn.commit()
            flash("Configuration reset to default values.", "info")
        else:
            camera_index = request.form.get('camera_index', '0').strip()
            threshold = request.form.get('detection_threshold', '0.5').strip()

            try:
                cam_idx_int = int(camera_index)
                thr_float = float(threshold)
                if not (0.0 < thr_float < 1.0):
                    raise ValueError("Threshold out of range.")
            except ValueError:
                flash(
                    "Invalid configuration. Camera index must be an integer and "
                    "threshold must be a number between 0 and 1.",
                    "danger"
                )
            else:
                conn.execute(
                    "REPLACE INTO config (key, value) VALUES (?, ?)",
                    ('camera_index', str(cam_idx_int))
                )
                conn.execute(
                    "REPLACE INTO config (key, value) VALUES (?, ?)",
                    ('detection_threshold', str(thr_float))
                )
                conn.commit()
                flash("Configuration saved successfully.", "success")

    # Load current config for display
    rows = conn.execute('SELECT key, value FROM config').fetchall()
    conn.close()
    config_values = {row['key']: row['value'] for row in rows}
    camera_index = config_values.get('camera_index', '0')
    detection_threshold = config_values.get('detection_threshold', '0.5')

    return render_template(
        'config.html',
        camera_index=camera_index,
        detection_threshold=detection_threshold
    )


if __name__ == '__main__':
    app.run(debug=True)
