#!/usr/bin/env python3
"""
Tên file: dcn_flow_engine.py
Mô tả   : Công cụ sinh và tiếp nhận luồng TCP chính xác cấp độ byte:
          - Chế độ --server: TCP + UDP Sink Server đa luồng nhận luồng.
          - Chế độ --client: Tạo kết nối TCP/UDP, gửi chính xác N bytes.
          - Khắc phục lỗi phân mảnh 128KB và 327B của iperf3 chuẩn.
Chạy    : python controller/dcn_flow_engine.py --server -p 5201,5202
          python controller/dcn_flow_engine.py --client -d 10.0.0.2 -p 5201 -b 65536
"""

# ==============================================================================
# 1. Standard library
# ==============================================================================
import argparse
import os
import socket
import sys
import threading
import time

# Đảm bảo UTF-8 cho luồng xuất chuẩn
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==============================================================================
# 2. Third-party
# ==============================================================================
# (Không sử dụng thư viện bên ngoài)

# ==============================================================================
# 3. Project-local
# ==============================================================================
# (Không sử dụng module nội bộ)

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Chuẩn hóa khối cấu hình và hằng số tập trung ở đầu file
CHUNK_SIZE = 16384  # 16 KB chunks truyền nhận TCP
UDP_CHUNK_SIZE = 1400  # Kích thước payload UDP tương thích MTU chuẩn
DEFAULT_PORTS = "5201,5202,5203,5204"
DEFAULT_FLOW_BYTES = 1024
TCP_CONNECT_TIMEOUT_SEC = 5.0
TCP_TRANSFER_TIMEOUT_SEC = 15.0
TCP_ACK_TIMEOUT_SEC = 2.0
UDP_SOCKET_TIMEOUT_SEC = 5.0
UDP_INTER_BURST_DELAY_SEC = 0.002  # 2ms nghỉ sau gói đầu cho Ryu FlowMod
TCP_LISTEN_BACKLOG = 256
UDP_BUFFER_SIZE = 65535
TCP_FASTOPEN_OPT = getattr(socket, "TCP_FASTOPEN", 23)
TCP_FASTOPEN_CONNECT_OPT = getattr(socket, "TCP_FASTOPEN_CONNECT", 30)


def validate_symmetric_tfo_benchmark(baseline_tfo: bool, candidate_tfo: bool) -> bool:
    """TTS #12b: Cấm tuyệt đối so sánh A/B lệch TFO (ECMP no-TFO vs SDN-AI + TFO)."""
    if bool(baseline_tfo) != bool(candidate_tfo):
        raise ValueError(
            f"Asymmetric TFO benchmark forbidden: baseline_tfo={baseline_tfo} != candidate_tfo={candidate_tfo}. "
            "Both ECMP baseline and SDN-AI must share identical TFO settings."
        )
    return True


def _is_tfo_enabled_default() -> bool:
    env_v = os.environ.get("SDN_TCP_FASTOPEN")
    if env_v is not None:
        return str(env_v).strip().lower() in ("1", "true", "yes", "on")
    return False


def _enable_tfo_socket(sock: socket.socket, is_server: bool = False) -> bool:
    """Bật TCP Fast Open an toàn trên socket (trả False và fallback êm trên OS không hỗ trợ)."""
    try:
        if is_server:
            sock.setsockopt(socket.IPPROTO_TCP, TCP_FASTOPEN_OPT, TCP_LISTEN_BACKLOG)
        else:
            sock.setsockopt(socket.IPPROTO_TCP, TCP_FASTOPEN_CONNECT_OPT, 1)
        return True
    except OSError:
        return False


def run_server(ports_str, enable_tfo=None):
    """
    Tác dụng  : Khởi chạy Flow Sink Server đa luồng (TCP và UDP), hỗ trợ opt-in TCP Fast Open (#12b).
    """
    use_tfo = _is_tfo_enabled_default() if enable_tfo is None else bool(enable_tfo)
    ports = [int(p.strip()) for p in ports_str.split(",") if p.strip()]

    def serve_port(p):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if use_tfo:
            _enable_tfo_socket(srv, is_server=True)
        srv.bind(("0.0.0.0", p))
        srv.listen(TCP_LISTEN_BACKLOG)

        while True:
            try:
                conn, _ = srv.accept()
                threading.Thread(target=handle_incoming, args=(conn,), daemon=True).start()
            except Exception:
                # [CHANGED] Thoát vòng lặp chấp nhận kết nối khi socket server bị đóng
                break

    def handle_incoming(conn):
        """
        Tác dụng  : Tiếp nhận hoặc truyền phát dữ liệu qua socket TCP (hỗ trợ Push và Pull).
        Mô tả     : Đọc phần đầu của luồng để phát hiện giao thức PULL (Server xả dữ liệu)
                    hoặc PUSH thông thường (Server hứng dữ liệu và gửi 1-byte ACK).
        Gọi bởi   : serve_port() cho mỗi kết nối client mới.
        Đầu vào   : conn (socket.socket) — Socket kết nối từ client.
        Đầu ra    : None.
        """
        try:
            first_chunk = conn.recv(CHUNK_SIZE)
            if not first_chunk:
                return

            if first_chunk.startswith(b"PULL:"):
                # Chế độ CLIENT-PULL: Client gửi yêu cầu kích thước, Server xả dữ liệu ngược lại
                line, _, _ = first_chunk.partition(b"\n")
                try:
                    requested_bytes = int(line.split(b":")[1].strip())
                except Exception:
                    requested_bytes = 0

                if requested_bytes > 0:
                    dummy_chunk = b"Y" * min(CHUNK_SIZE, requested_bytes)
                    rem = requested_bytes
                    while rem > 0:
                        send_size = min(len(dummy_chunk), rem)
                        conn.sendall(dummy_chunk[:send_size])
                        rem -= send_size
                try:
                    conn.shutdown(socket.SHUT_WR)
                except Exception:
                    pass
            else:
                # Chế độ CLIENT-PUSH thông thường: Client đẩy data sang, Server hứng
                total_rcv = len(first_chunk)
                while True:
                    data = conn.recv(CHUNK_SIZE)
                    if not data:
                        break
                    total_rcv += len(data)
                # Gửi 1-byte ACK xác nhận đã nhận trọn vẹn luồng trước khi đóng
                try:
                    conn.sendall(b"K")
                except Exception:
                    # [CHANGED] Bỏ qua lỗi gửi byte ACK nếu client đã đóng socket trước
                    pass
        except Exception:
            # [CHANGED] Bỏ qua lỗi stream dữ liệu socket bị gián đoạn giữa chừng
            pass
        finally:
            try:
                conn.close()
            except Exception:
                # [CHANGED] Bỏ qua lỗi giải phóng socket nếu socket đã đóng trước đó
                pass

    def serve_udp_port(p):
        """
        Tác dụng  : Mở socket UDP nhận datagram trên cổng p.
        Mô tả     : Lắng nghe liên tục trên cổng p và xả buffer dữ liệu nhận.
        Gọi bởi   : run_server().
        Đầu vào   : p (int) — Cổng UDP cần lắng nghe.
        Đầu ra    : None.
        """
        try:
            udp_srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            udp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            udp_srv.bind(("0.0.0.0", p))
            while True:
                try:
                    data, _ = udp_srv.recvfrom(UDP_BUFFER_SIZE)
                except Exception:
                    # [CHANGED] Thoát vòng lặp nhận UDP khi socket bị đóng
                    break
        except Exception:
            # [CHANGED] Bỏ qua lỗi bind UDP port để không làm hỏng các cổng khác
            pass

    threads = []
    for p in ports:
        t_tcp = threading.Thread(target=serve_port, args=(p,), daemon=True)
        t_tcp.start()
        threads.append(t_tcp)

        t_udp = threading.Thread(target=serve_udp_port, args=(p,), daemon=True)
        t_udp.start()
        threads.append(t_udp)

    print(f"[+] DCN Flow Server (TCP + UDP) đã khởi động trên các cổng {ports}")
    for t in threads:
        t.join()


def run_client_tcp(dst_ip, dst_port, total_bytes, bind_ip=None, mode="push", enable_tfo=None):
    """
    Tác dụng  : Kết nối TCP và thực thi truyền tải chính xác số byte yêu cầu (hỗ trợ Push, Pull và opt-in TFO #12b).
    """
    total_bytes = int(total_bytes)
    if total_bytes <= 0:
        return

    use_tfo = _is_tfo_enabled_default() if enable_tfo is None else bool(enable_tfo)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if use_tfo:
        _enable_tfo_socket(s, is_server=False)

    if bind_ip:
        try:
            s.bind((bind_ip, 0))
        except Exception:
            # [CHANGED] Bỏ qua lỗi bind IP nguồn để OS dùng routing table mặc định
            pass

    try:
        s.settimeout(TCP_CONNECT_TIMEOUT_SEC)
        s.connect((dst_ip, int(dst_port)))
        s.settimeout(TCP_TRANSFER_TIMEOUT_SEC)

        if str(mode).lower() == "pull":
            # [CHANGED] Cố định độ dài bản tin yêu cầu PULL đúng 16 bytes (PULL:0000000000\n)
            # cho mọi quy mô luồng từ 1B đến 9GB để triệt tiêu 100% rò rỉ nhãn (Zero Target Leakage)
            # trên đặc trưng sbytes/smeansz ở cửa sổ bắt sớm Sub-10ms, đồng thời không gọi
            # shutdown(SHUT_WR) sớm nhằm tránh sinh gói FIN thứ 4 làm kích hoạt nhầm has_payload trước khi Server trả dữ liệu.
            req_msg = f"PULL:{int(total_bytes):010d}\n".encode("utf-8")
            s.sendall(req_msg)
            # Hứng toàn bộ dữ liệu server xả về
            total_rcv = 0
            while True:
                data = s.recv(CHUNK_SIZE)
                if not data:
                    break
                total_rcv += len(data)
        else:
            # Chế độ PUSH thông thường: Client bơm dữ liệu sang Server
            dummy_chunk = b"X" * min(CHUNK_SIZE, total_bytes)
            rem = total_bytes

            while rem > 0:
                send_size = min(len(dummy_chunk), rem)
                s.sendall(dummy_chunk[:send_size])
                rem -= send_size

            # Thông báo đóng chiều gửi để server gửi ACK
            s.shutdown(socket.SHUT_WR)

            # Đợi ACK xác nhận
            try:
                s.settimeout(TCP_ACK_TIMEOUT_SEC)
                s.recv(1)
            except Exception:
                # [CHANGED] Bỏ qua lỗi timeout chờ ACK nếu server không gửi phản hồi
                pass
    except Exception:
        # [CHANGED] Bỏ qua lỗi kết nối socket hoặc gián đoạn truyền TCP phía client
        pass
    finally:
        try:
            s.close()
        except Exception:
            # [CHANGED] Bỏ qua lỗi đóng socket client TCP nếu socket đã được đóng
            pass


def run_client_udp(dst_ip, dst_port, total_bytes, bind_ip=None):
    """
    Tác dụng  : Gửi dữ liệu UDP với chính xác số byte yêu cầu tới server.
    Mô tả     : Chia nhỏ dữ liệu thành datagram <= 1400 bytes, chèn nhịp
                nghỉ vi mô sau gói đầu để OVS và Ryu kịp nạp FlowMod.
    Gọi bởi   : run_client().
    Đầu vào   : dst_ip (str) — Địa chỉ IP đích.
                dst_port (int) — Cổng UDP đích.
                total_bytes (int) — Tổng số byte cần gửi.
                bind_ip (str/None) — IP nguồn cần bind (nếu có).
    Đầu ra    : None.
    """
    total_bytes = int(total_bytes)
    if total_bytes <= 0:
        return

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if bind_ip:
        try:
            s.bind((bind_ip, 0))
        except Exception:
            # [CHANGED] Bỏ qua lỗi bind IP nguồn UDP để fallback theo OS routing
            pass

    try:
        s.settimeout(UDP_SOCKET_TIMEOUT_SEC)
        rem = total_bytes
        chunk = b"U" * min(UDP_CHUNK_SIZE, rem)
        first_packet = True
        while rem > 0:
            send_size = min(len(chunk), rem)
            s.sendto(chunk[:send_size], (dst_ip, int(dst_port)))
            rem -= send_size
            if first_packet and rem > 0:
                first_packet = False
                # Nhịp nghỉ vi mô 2ms sau gói UDP đầu tiên để Ryu kịp cài FlowMod Priority 150
                # xuống OVS Ingress Switch trước khi các gói UDP tiếp theo đi tới
                time.sleep(UDP_INTER_BURST_DELAY_SEC)
    except Exception:
        # [CHANGED] Bỏ qua lỗi truyền gói UDP (socket error hoặc host unreachable)
        pass
    finally:
        try:
            s.close()
        except Exception:
            # [CHANGED] Bỏ qua lỗi đóng socket client UDP nếu socket đã đóng
            pass


def run_client_tcp_paced(dst_ip, dst_port, rate_mbps=6.0, duration_sec=18.0, bind_ip=None, enable_tfo=None):
    """
    Tác dụng  : Gửi luồng TCP dài có điều tốc (Token-Bucket Pacing) theo đúng chuẩn vật lý DCN.
    Mô tả     : Gửi ngay burst khởi tạo IW10 (16 KB, RFC 6928) ở mili-giây 0 để vượt Adaptive Gate sớm,
                sau đó bơm từng chunk nhỏ 4 KB (nhịp ~5-6 ms < 8 ms của Beat 1/Beat 2 LightGBM 13f),
                dừng chính xác theo đồng hồ duration_sec và đóng TCP FIN chuẩn xác.
    Gọi bởi   : main() khi có cờ --bg-stream.
    """
    rate_mbps = max(float(rate_mbps), 0.1)
    duration_sec = max(float(duration_sec), 0.1)
    bytes_per_sec = (rate_mbps * 1e6) / 8.0
    iw10_bytes = 16384
    pace_chunk_size = 4096

    use_tfo = _is_tfo_enabled_default() if enable_tfo is None else bool(enable_tfo)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if use_tfo:
        _enable_tfo_socket(s, is_server=False)
    if bind_ip:
        try:
            s.bind((bind_ip, 0))
        except Exception:
            pass

    try:
        s.settimeout(TCP_CONNECT_TIMEOUT_SEC)
        s.connect((dst_ip, int(dst_port)))
        s.settimeout(10.0)

        t_start = time.monotonic()
        t_end = t_start + duration_sec

        # 1. Burst khởi tạo IW10 (16 KB, không bắt đầu bằng b"PULL:")
        iw_payload = b"B" * iw10_bytes
        s.sendall(iw_payload)
        bytes_sent = iw10_bytes

        # 2. Vòng lặp Token-Bucket Pacing chunk 4 KB dừng chính xác theo đồng hồ
        chunk = b"B" * pace_chunk_size
        while True:
            now = time.monotonic()
            if now >= t_end:
                break
            expected_t = t_start + (bytes_sent / bytes_per_sec)
            if expected_t > now:
                sleep_s = min(expected_t - now, t_end - now)
                if sleep_s > 0.0005:
                    time.sleep(sleep_s)
                if time.monotonic() >= t_end:
                    break
            s.sendall(chunk)
            bytes_sent += pace_chunk_size

        # 3. Đóng TCP FIN sạch và chờ 1-byte ACK để OVS ghi nhận FLOW_REMOVED chuẩn xác
        s.shutdown(socket.SHUT_WR)
        try:
            s.settimeout(TCP_ACK_TIMEOUT_SEC)
            s.recv(1)
        except Exception:
            pass
    except Exception:
        pass
    finally:
        try:
            s.close()
        except Exception:
            pass


def run_client(dst_ip, dst_port, total_bytes, bind_ip=None, proto="tcp", mode="push"):
    """
    Tác dụng  : Điều phối gửi luồng client theo giao thức TCP hoặc UDP (hỗ trợ Push và Pull).
    Mô tả     : Kiểm tra giao thức proto để ủy quyền cho hàm chuyên biệt.
    Gọi bởi   : main() khi cờ --client được chỉ định.
    Đầu vào   : dst_ip (str) — Địa chỉ IP máy đích.
                dst_port (int) — Cổng dịch vụ máy đích.
                total_bytes (int) — Dung lượng byte cần truyền.
                bind_ip (str/None) — Địa chỉ IP giao diện nguồn.
                proto (str) — Giao thức ("tcp" hoặc "udp").
                mode (str) — Chế độ truyền ("push" hoặc "pull").
    Đầu ra    : None.
    """
    if str(proto).lower() == "udp":
        run_client_udp(dst_ip, dst_port, total_bytes, bind_ip=bind_ip)
    else:
        run_client_tcp(dst_ip, dst_port, total_bytes, bind_ip=bind_ip, mode=mode)


def main():
    """
    Tác dụng  : Điểm nhập chính thực thi Flow Engine từ giao diện dòng lệnh.
    Mô tả     : Phân tích cờ dòng lệnh và kích hoạt chế độ Server hoặc Client.
    Gọi bởi   : Entrypoint `if __name__ == "__main__":`.
    Đầu vào   : Không có (đọc trực tiếp sys.argv).
    Đầu ra    : None.
    """
    parser = argparse.ArgumentParser(description="DCN Precise Byte Flow Engine")
    parser.add_argument("--server", action="store_true", help="Chạy chế độ Server")
    parser.add_argument("--client", action="store_true", help="Chạy chế độ Client")
    parser.add_argument("-p", "--ports", default=DEFAULT_PORTS, help="Cổng server")
    parser.add_argument("-d", "--dest", default=None, help="Địa chỉ IP đích")
    parser.add_argument("-b", "--bytes", type=int, default=DEFAULT_FLOW_BYTES, help="Kích thước luồng cần truyền (Bytes)")
    parser.add_argument("-B", "--bind", default=None, help="Địa chỉ IP nguồn bind")
    parser.add_argument("--proto", choices=["tcp", "udp"], default="tcp", help="Giao thức truyền (tcp hoặc udp)")
    parser.add_argument("--mode", choices=["push", "pull"], default="push", help="Chế độ truyền luồng: push (mặc định) hoặc pull")
    parser.add_argument("--bg-stream", action="store_true", help="Chế độ luồng TCP dài điều tốc Token-Bucket (IW10 16KB + 4KB pacing)")
    parser.add_argument("--rate-mbps", type=float, default=6.0, help="Tốc độ mục tiêu (Mbps) cho --bg-stream")
    parser.add_argument("--duration", type=float, default=18.0, help="Thời lượng chạy (giây) cho --bg-stream")

    args = parser.parse_args()

    if args.server:
        run_server(args.ports)
    elif args.bg_stream:
        if not args.dest:
            print("[!] Thiếu tham số --dest cho --bg-stream!")
            sys.exit(1)
        port = int(args.ports.split(",")[0])
        run_client_tcp_paced(
            args.dest,
            port,
            rate_mbps=args.rate_mbps,
            duration_sec=args.duration,
            bind_ip=args.bind,
        )
    elif args.client:
        if not args.dest:
            print("[!] Thiếu tham số --dest cho client!")
            sys.exit(1)
        port = int(args.ports.split(",")[0])
        run_client(args.dest, port, args.bytes, bind_ip=args.bind, proto=args.proto, mode=args.mode)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
