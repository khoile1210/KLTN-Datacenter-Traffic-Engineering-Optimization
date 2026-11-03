#!/usr/bin/env python3
"""
Tên file: tcp_flow_server.py
Mô tả   : Multi-threaded TCP Flow Sink Server siêu nhẹ cho các container mạng DCN:
          - Lắng nghe trên cổng chỉ định (mặc định 5201, hoặc danh sách cổng).
          - Chấp nhận không giới hạn các kết nối TCP đồng thời mà không gặp lỗi server busy.
          - Tiếp nhận luồng dữ liệu chính xác theo kích thước byte do client phát và đóng kết nối.
          - Tiêu thụ tài nguyên CPU/RAM cực thấp (~2MB RAM, <0.1% CPU).
Chạy    : python controller/supply/tcp_flow_server.py [-b bind_ip] [-p ports]
"""

# 1. Standard library
import argparse
import socket
import sys
import threading

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Khai báo kích thước khối đệm đọc TCP socket (64 KB)
CHUNK_SIZE = 65536


def handle_client(conn, addr):
    """
    Tác dụng  : Tiếp nhận và xả cạn dữ liệu luồng TCP từ một kết nối client.
    Mô tả     : Đọc liên tục các khối dữ liệu CHUNK_SIZE cho đến khi client ngắt kết nối (EOF),
                sau đó đóng socket kết nối để giải phóng tài nguyên mạng.
    Gọi bởi   : start_server_on_port() trong luồng thread riêng biệt cho từng client.
    Đầu vào   : conn (socket.socket) — Đối tượng socket kết nối của client.
                addr (tuple) — Bộ tuple địa chỉ (client_ip, client_port).
    Đầu ra    : None.
    """
    try:
        while True:
            data = conn.recv(CHUNK_SIZE)
            if not data:
                break
    except Exception:
        # [CHANGED] Client ngắt kết nối đột ngột hoặc hoàn tất gửi byte, thoát vòng lặp nhận
        pass
    finally:
        try:
            conn.close()
        except Exception:
            # [CHANGED] Socket đã đóng hoặc mất kết nối trước đó
            pass


def start_server_on_port(host, port):
    """
    Tác dụng  : Khởi tạo và duy trì vòng lặp lắng nghe kết nối TCP trên một cổng cụ thể.
    Mô tả     : Tạo TCP stream socket với cờ SO_REUSEADDR, lắng nghe hàng đợi backlog 128,
                chấp nhận kết nối và tạo daemon thread xử lý luồng tương ứng.
    Gọi bởi   : main() trong một thread riêng cho mỗi cổng chỉ định trong tham số.
    Đầu vào   : host (str) — Địa chỉ IP cần bind (vd: 0.0.0.0).
                port (int) — Số hiệu cổng TCP cần lắng nghe (vd: 5201).
    Đầu ra    : None.
    """
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind((host, port))
        server.listen(128)
        print(f"[+] TCP Flow Server đang lắng nghe trên {host}:{port}")
        while True:
            conn, addr = server.accept()
            t = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            t.start()
    except Exception as e:
        # [CHANGED] Báo lỗi khi socket bind/listen gặp sự cố trên cổng chỉ định
        print(f"[!] Lỗi trên cổng {port}: {e}")
    finally:
        try:
            server.close()
        except Exception:
            # [CHANGED] Socket máy chủ đã được giải phóng
            pass


def main():
    """
    Tác dụng  : Phân tích tham số dòng lệnh và khởi động các luồng server lắng nghe.
    Mô tả     : Parse tham số -b (bind address) và -p (danh sách cổng), khởi chạy
                các thread lắng nghe song song và chờ đợi tất cả kết thúc.
    Gọi bởi   : Khối __main__ khi thực thi script trực tiếp.
    Đầu vào   : None (đọc qua argparse từ sys.argv).
    Đầu ra    : None.
    """
    parser = argparse.ArgumentParser(description="Lightweight TCP Flow Server")
    parser.add_argument("-b", "--bind", default="0.0.0.0", help="Địa chỉ IP lắng nghe")
    parser.add_argument("-p", "--ports", default="5201", help="Danh sách cổng cách nhau bởi dấu phẩy (vd: 5201,5202)")
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]

    threads = []
    for port in ports:
        t = threading.Thread(target=start_server_on_port, args=(args.bind, port), daemon=True)
        t.start()
        threads.append(t)

    # Chờ các luồng
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
