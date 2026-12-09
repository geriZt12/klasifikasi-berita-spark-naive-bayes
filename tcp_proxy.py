# Proxy TCP sederhana untuk meneruskan localhost:8000 di Windows
# ke web demo yang berjalan di dalam container spark-master:8000.

import socket
import threading


LISTEN_HOST = "0.0.0.0"
LISTEN_PORT = 8000
TARGET_HOST = "spark-master"
TARGET_PORT = 8000


def teruskan(sumber, tujuan):
    try:
        while True:
            data = sumber.recv(65536)
            if not data:
                break
            tujuan.sendall(data)
    except OSError:
        pass
    finally:
        for koneksi in (sumber, tujuan):
            try:
                koneksi.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            koneksi.close()


def tangani_klien(klien):
    try:
        target = socket.create_connection((TARGET_HOST, TARGET_PORT), timeout=10)
    except OSError as error:
        print("Gagal terhubung ke web demo: {}".format(error), flush=True)
        klien.close()
        return

    threading.Thread(target=teruskan, args=(klien, target), daemon=True).start()
    threading.Thread(target=teruskan, args=(target, klien), daemon=True).start()


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((LISTEN_HOST, LISTEN_PORT))
    server.listen(50)
    print(
        "Proxy siap: localhost:{} -> {}:{}".format(
            LISTEN_PORT, TARGET_HOST, TARGET_PORT
        ),
        flush=True,
    )

    while True:
        klien, _ = server.accept()
        threading.Thread(target=tangani_klien, args=(klien,), daemon=True).start()


if __name__ == "__main__":
    main()
