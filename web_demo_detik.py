# Web demo lokal klasifikasi judul berita Detik.
#
# Script ini dijalankan di dalam container spark-master agar dapat mengakses
# Spark standalone, HDFS, numpy, dan model yang sudah tersimpan.
# Port 8000 container diteruskan ke Windows melalui tcp_proxy.py.

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession


MODEL_PATH = "hdfs://namenode:8020/proyek_akhir_berita/model_detik_nb"
LABELS = ["finance", "food", "health", "hot", "inet", "news", "oto", "sport", "travel"]
HOST = "0.0.0.0"
PORT = 8000

spark = None
model = None
prediction_lock = threading.Lock()

HTML = """<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Klasifikasi Berita Indonesia</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f4f6f8;
      --card: #ffffff;
      --text: #17202a;
      --muted: #5d6d7e;
      --accent: #146c94;
      --accent-dark: #0d4f6d;
      --border: #d9e2ec;
      --soft: #eaf4f8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    main {
      width: min(920px, calc(100% - 32px));
      margin: 40px auto;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 28px;
      box-shadow: 0 12px 32px rgba(23, 32, 42, 0.08);
    }
    h1 { margin: 0 0 8px; font-size: clamp(28px, 5vw, 42px); }
    .subtitle { margin: 0 0 24px; color: var(--muted); line-height: 1.55; }
    label { display: block; margin-bottom: 8px; font-weight: 700; }
    textarea {
      width: 100%;
      min-height: 96px;
      resize: vertical;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      font: inherit;
      line-height: 1.45;
    }
    textarea:focus {
      outline: 3px solid rgba(20, 108, 148, 0.18);
      border-color: var(--accent);
    }
    .examples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 14px 0 20px;
    }
    .example {
      border: 1px solid var(--border);
      background: var(--soft);
      color: var(--accent-dark);
      border-radius: 999px;
      padding: 8px 12px;
      cursor: pointer;
      font: inherit;
      font-size: 14px;
    }
    .example:hover { border-color: var(--accent); }
    #submit {
      width: 100%;
      border: 0;
      border-radius: 12px;
      padding: 14px 18px;
      background: var(--accent);
      color: white;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }
    #submit:hover:not(:disabled) { background: var(--accent-dark); }
    #submit:disabled { opacity: 0.65; cursor: wait; }
    #status { min-height: 24px; margin: 14px 0 0; color: var(--muted); }
    #result {
      display: none;
      margin-top: 24px;
      border-top: 1px solid var(--border);
      padding-top: 22px;
    }
    .prediction-label { color: var(--muted); margin: 0 0 4px; }
    #prediction {
      margin: 0 0 20px;
      color: var(--accent-dark);
      font-size: 38px;
      text-transform: capitalize;
    }
    .bar-row {
      display: grid;
      grid-template-columns: 90px 1fr 90px;
      align-items: center;
      gap: 12px;
      margin: 12px 0;
    }
    .bar-name { font-weight: 700; text-transform: capitalize; }
    .bar-track {
      height: 16px;
      overflow: hidden;
      border-radius: 999px;
      background: #e5ebf0;
    }
    .bar-fill {
      height: 100%;
      width: 0;
      border-radius: inherit;
      background: var(--accent);
      transition: width 350ms ease;
    }
    .bar-value { text-align: right; color: var(--muted); }
    .stats {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-top: 24px;
    }
    .stat {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      background: #fbfcfd;
    }
    .stat strong { display: block; font-size: 22px; margin-bottom: 4px; }
    .stat span { color: var(--muted); font-size: 14px; line-height: 1.4; }
    .note { color: var(--muted); line-height: 1.55; margin: 20px 0 0; }
    @media (max-width: 680px) {
      main { margin: 20px auto; }
      .card { padding: 20px; }
      .stats { grid-template-columns: repeat(2, 1fr); }
      .bar-row { grid-template-columns: 72px 1fr 78px; }
    }
  </style>
</head>
<body>
  <main>
    <section class="card">
      <h1>Klasifikasi Berita Indonesia</h1>
      <p class="subtitle">
        Demo Spark MLlib Multinomial Naive Bayes untuk mengklasifikasikan judul
        berita Detik ke dalam sembilan kategori.
      </p>

      <label for="headline">Judul berita</label>
      <textarea id="headline" placeholder="Contoh: Timnas Indonesia menang melawan Thailand"></textarea>

      <div class="examples" aria-label="Contoh judul">
        <button class="example" type="button">Timnas Indonesia menang melawan Thailand</button>
        <button class="example" type="button">Harga saham bank naik setelah laporan keuangan dirilis</button>
        <button class="example" type="button">Motor listrik baru bisa menempuh jarak seratus kilometer sekali cas</button>
        <button class="example" type="button">Resep ayam goreng rumahan yang gurih dan renyah</button>
      </div>

      <button id="submit" type="button">Klasifikasikan</button>
      <p id="status" role="status"></p>

      <section id="result" aria-live="polite">
        <p class="prediction-label">Prediksi kategori</p>
        <h2 id="prediction"></h2>
        <div id="bars"></div>
      </section>

      <div class="stats">
        <div class="stat"><strong>90.850</strong><span>judul berita Detik</span></div>
        <div class="stat"><strong>9</strong><span>kategori berita</span></div>
        <div class="stat"><strong>79,56%</strong><span>accuracy data test</span></div>
        <div class="stat"><strong>79,62%</strong><span>weighted F1-score</span></div>
      </div>

      <p class="note">
        Persentase pada hasil adalah probabilitas menurut model, bukan jaminan
        bahwa prediksi selalu benar.
      </p>
    </section>
  </main>

  <script>
    const headline = document.getElementById('headline');
    const submit = document.getElementById('submit');
    const status = document.getElementById('status');
    const result = document.getElementById('result');
    const prediction = document.getElementById('prediction');
    const bars = document.getElementById('bars');

    document.querySelectorAll('.example').forEach((button) => {
      button.addEventListener('click', () => {
        headline.value = button.textContent.trim();
        headline.focus();
      });
    });

    function formatProbability(value) {
      const percent = value * 100;
      if (percent >= 99.995) return '>99,99%';
      if (percent <= 0.005) return '<0,01%';
      return percent.toFixed(2).replace('.', ',') + '%';
    }

    async function classify() {
      const title = headline.value.trim();
      if (!title) {
        status.textContent = 'Masukkan judul berita terlebih dahulu.';
        headline.focus();
        return;
      }

      submit.disabled = true;
      submit.textContent = 'Mengklasifikasikan...';
      status.textContent = 'Model Spark MLlib sedang memproses judul.';
      result.style.display = 'none';

      try {
        const response = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ judul: title })
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || 'Prediksi gagal diproses.');
        }

        prediction.textContent = data.prediksi;
        bars.innerHTML = '';
        data.top3.forEach((item) => {
          const row = document.createElement('div');
          row.className = 'bar-row';

          const name = document.createElement('div');
          name.className = 'bar-name';
          name.textContent = item.label;

          const track = document.createElement('div');
          track.className = 'bar-track';
          const fill = document.createElement('div');
          fill.className = 'bar-fill';
          fill.style.width = Math.max(item.probabilitas * 100, 0.5) + '%';
          track.appendChild(fill);

          const value = document.createElement('div');
          value.className = 'bar-value';
          value.textContent = formatProbability(item.probabilitas);

          row.append(name, track, value);
          bars.appendChild(row);
        });

        result.style.display = 'block';
        status.textContent = 'Klasifikasi selesai.';
      } catch (error) {
        status.textContent = error.message;
      } finally {
        submit.disabled = false;
        submit.textContent = 'Klasifikasikan';
      }
    }

    submit.addEventListener('click', classify);
    headline.addEventListener('keydown', (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        classify();
      }
    });
  </script>
</body>
</html>
"""


def bersihkan_judul(judul):
    judul = judul.lower()
    judul = re.sub(r"[^a-z0-9\s]", " ", judul)
    return re.sub(r"\s+", " ", judul).strip()


def prediksi_judul(judul):
    judul_bersih = bersihkan_judul(judul)
    if not judul_bersih:
        raise ValueError("Judul tidak mengandung kata yang dapat diproses.")

    # Pipeline hasil training juga memuat StringIndexer untuk kolom category.
    # Nilai category dummy hanya memenuhi kebutuhan pipeline; prediksi berasal
    # dari title_clean.
    data = spark.createDataFrame([(judul_bersih, "news")], ["title_clean", "category"])

    with prediction_lock:
        hasil = model.transform(data).select("prediksi", "probability").first()

    probabilitas = list(hasil["probability"])
    tiga_teratas = sorted(
        zip(LABELS, probabilitas),
        key=lambda item: item[1],
        reverse=True,
    )[:3]

    return {
        "judul_bersih": judul_bersih,
        "prediksi": hasil["prediksi"],
        "top3": [
            {"label": label, "probabilitas": float(nilai)}
            for label, nilai in tiga_teratas
        ],
    }


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.kirim_json({"status": "ok"})
            return

        if self.path != "/":
            self.kirim_json({"error": "Halaman tidak ditemukan."}, status=404)
            return

        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict":
            self.kirim_json({"error": "Endpoint tidak ditemukan."}, status=404)
            return

        try:
            panjang = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(panjang).decode("utf-8"))
            judul = str(payload.get("judul", "")).strip()
            if not judul:
                raise ValueError("Judul berita tidak boleh kosong.")
            if len(judul) > 500:
                raise ValueError("Judul berita maksimal 500 karakter.")

            self.kirim_json(prediksi_judul(judul))
        except (ValueError, json.JSONDecodeError) as error:
            self.kirim_json({"error": str(error)}, status=400)
        except Exception as error:
            self.kirim_json(
                {"error": "Prediksi gagal: {}".format(error)},
                status=500,
            )

    def kirim_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        print("{} - {}".format(self.address_string(), format % args), flush=True)


def main():
    global spark, model

    spark = SparkSession.builder.appName("DetikNews-WebDemoNaiveBayes").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    model = PipelineModel.load(MODEL_PATH)

    server = ThreadingHTTPServer((HOST, PORT), DemoHandler)
    print("WEB_DEMO_READY http://localhost:{}".format(PORT), flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Web demo dihentikan.", flush=True)
    finally:
        server.server_close()
        spark.stop()


if __name__ == "__main__":
    main()
