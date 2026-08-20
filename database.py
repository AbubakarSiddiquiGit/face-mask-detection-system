import sqlite3
from werkzeug.security import generate_password_hash


def init_db():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()

    # --- Users table ---
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        password TEXT NOT NULL,
        role TEXT NOT NULL,
        active BOOLEAN NOT NULL
    )
    ''')

    # --- Logs table ---
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        mode TEXT NOT NULL,
        total_faces INTEGER NOT NULL,
        no_mask_faces INTEGER NOT NULL
    )
    ''')

    # --- Config table (for System Configuration) ---
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS config (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    ''')

    # Default config values (if missing)
    cursor.execute("SELECT value FROM config WHERE key = 'camera_index'")
    if cursor.fetchone() is None:
        cursor.execute(
            "INSERT INTO config (key, value) VALUES ('camera_index', '0')"
        )

    cursor.execute("SELECT value FROM config WHERE key = 'detection_threshold'")
    if cursor.fetchone() is None:
        cursor.execute(
            "INSERT INTO config (key, value) VALUES ('detection_threshold', '0.5')"
        )

    # Default admin user
    cursor.execute("SELECT * FROM users WHERE username = ?", ('admin',))
    if cursor.fetchone() is None:
        hashed_password = generate_password_hash('password', method='pbkdf2:sha256')
        cursor.execute('''
        INSERT INTO users (username, password, role, active)
        VALUES (?, ?, ?, ?)
        ''', ('admin', hashed_password, 'Super Admin', True))
        print("Default admin user created with username 'admin' and password 'password'.")

    conn.commit()
    conn.close()


if __name__ == '__main__':
    init_db()
    print("Database initialized successfully.")
