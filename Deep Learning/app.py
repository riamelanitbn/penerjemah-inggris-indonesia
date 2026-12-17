"""Aplikasi web penerjemah English -> Indonesia."""
import os
import threading
import webbrowser

from flask import Flask, jsonify, render_template, request

from model import Penerjemah

FOLDER = os.path.dirname(os.path.abspath(__file__))
PATH_MODEL = os.path.join(FOLDER, "model.pt")

if not os.path.exists(PATH_MODEL):
    raise SystemExit("model.pt belum ada. Jalankan dulu: python train.py")

app = Flask(__name__)
penerjemah = Penerjemah(PATH_MODEL)
penerjemah_bebas = None  # dimuat saat pertama kali dipakai
kunci = threading.Lock()


def ambil_bebas():
    global penerjemah_bebas
    with kunci:
        if penerjemah_bebas is None:
            from bebas import PenerjemahBebas
            penerjemah_bebas = PenerjemahBebas()
    return penerjemah_bebas


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/terjemah", methods=["POST"])
def terjemah():
    data = request.get_json(silent=True) or {}
    teks = data.get("teks", "")
    try:
        model = ambil_bebas() if data.get("mode") == "bebas" else penerjemah
        # Setiap baris diterjemahkan sebagai satu kalimat
        hasil = "\n".join(model.terjemahkan(b) for b in teks.splitlines())
    except Exception as e:
        print("Error:", e)
        return jsonify(error="Mode gagal dimuat. Lihat terminal."), 500
    return jsonify(hasil=hasil)


if __name__ == "__main__":
    PORT = 8080
    alamat = f"http://127.0.0.1:{PORT}"
    print("Buka di browser:", alamat)
    threading.Timer(1, webbrowser.open, [alamat]).start()
    app.run(port=PORT, debug=False)