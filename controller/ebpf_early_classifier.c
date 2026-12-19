/*
 * ebpf_early_classifier.c - TTS #10 In-Kernel Dual-Scale 13f Early Flow Extractor
 *
 * Kiến trúc tc-bpf clsact (gắn đồng thời ingress + egress CHỈ trên 32 cổng host-facing
 * a1..a8-eth* và c1/c2-eth1 trong Root Namespace — hoàn toàn độc lập với HTB/NetEm/RED 5:0):
 *   - Đếm chính xác 2 chiều fwd/bwd với khóa (dpid, canonical_biflow_5tuple) (0 đếm đúp).
 *   - Mặc định cửa sổ Dual-Scale eBPF = 10ms + 10ms = 20ms (cấu hình động qua ebpf_config_map)
 *     nhằm khớp trung vị phân phối tích lũy của LightGBM 13f mà không cần retrain (#10A).
 *   - Đẩy sự kiện gọn 40B (EVT_WAKE, EVT_BURST_CEILING, EVT_GATE_HIT) qua BPF_MAP_TYPE_RINGBUF
 *     (kernel >= 5.8). 0 PacketIn Tap lên Ryu, 0 MODIFY_STRICT cho Mice!
 *
 * Biên dịch mẫu trên Linux:
 *   clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -c controller/ebpf_early_classifier.c \
 *         -o controller/ebpf_early_classifier.o
 */

#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <linux/in.h>
#include <linux/tcp.h>
#include <linux/udp.h>
#include <linux/pkt_cls.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_endian.h>

#define EVT_WAKE          1
#define EVT_BURST_CEILING 2
#define EVT_GATE_HIT      3

#define STATE_DORMANT     0
#define STATE_AWAKENED    1
#define STATE_CANDIDATE   2
#define STATE_STEERED     3
#define STATE_MICE_DONE   4
#define STATE_BURST_SENT  5

#define DEFAULT_BEAT1_NS         10000000ULL  /* 10.0 ms (chốt chống Feature Drift #10A) */
#define DEFAULT_BEAT2_NS         10000000ULL  /* +10.0 ms (tổng cửa sổ = 20.0 ms) */
#define DEFAULT_BURST_BYTES      65536ULL
#define DEFAULT_BURST_PKTS       64ULL
#define DEFAULT_HANDSHAKE_SINGLE 140ULL
#define DEFAULT_PULL_WIRE_BYTES  230ULL
#define DEFAULT_GATE_BYTES       32768ULL

struct vlan_hdr_t {
    __be16 h_vlan_TCI;
    __be16 h_vlan_encapsulated_proto;
};

struct ebpf_config_t {
    __u64 beat1_ns;
    __u64 beat2_ns;
    __u64 burst_bytes_ceiling;
    __u64 burst_pkts_ceiling;
    __u32 handshake_single_dir_bytes;
    __u32 pull_request_wire_bytes;
    __u32 default_gate_bytes;
    __u32 pad;
};

struct ebpf_biflow_key_t {
    __u32 dpid;
    __u32 ip_lo;
    __u32 ip_hi;
    __u16 port_lo;
    __u16 port_hi;
    __u8  proto;
    __u8  pad[3];
};

struct ebpf_early_biflow_t {
    __u32 init_src_ip;
    __u32 init_dst_ip;
    __u16 init_src_port;
    __u16 init_dst_port;
    __u8  proto;
    __u8  fin_rst_seen;
    __u8  b1_frozen;
    __u8  state;
    __u64 t_birth_ns;
    __u64 t_syn_ns;
    __u64 t_syn_ack_ns;
    __u64 t_wake_ns;
    __u64 t_b1_end_ns;
    __u64 t_last_ns;
    __u64 b1_sbytes;
    __u64 b1_dbytes;
    __u32 b1_spkts;
    __u32 b1_dpkts;
    __u32 b1_non_mss;
    __u32 gate_bytes;
    __u32 init_ifindex;
    __u32 pad_if;
    __u64 tot_sbytes;
    __u64 tot_dbytes;
    __u32 tot_spkts;
    __u32 tot_dpkts;
};

struct ebpf_ring_event_t {
    struct ebpf_biflow_key_t key;
    __u64 event_ts_ns;
    __u64 wake_ts_ns;
    __u8  event_type;
    __u8  pad[7];
};

/* BPF Maps (pinning = LIBBPF_PIN_BY_NAME để mọi cổng ingress/egress dùng CHUNG 1 bộ map!) */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __uint(pinning, LIBBPF_PIN_BY_NAME);
    __type(key, __u32);
    __type(value, struct ebpf_config_t);
} ebpf_config_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 256);
    __uint(pinning, LIBBPF_PIN_BY_NAME);
    __type(key, __u32);   /* ifindex */
    __type(value, __u32); /* dpid */
} ifindex_to_dpid_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 65536);
    __uint(pinning, LIBBPF_PIN_BY_NAME);
    __type(key, struct ebpf_biflow_key_t);
    __type(value, struct ebpf_early_biflow_t);
} early_biflow_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 1 << 20); /* 1 MB zero-copy ring buffer */
    __uint(pinning, LIBBPF_PIN_BY_NAME);
} early_flow_ringbuf SEC(".maps");

static __always_inline void emit_ring_event(
    const struct ebpf_biflow_key_t *k,
    __u64 now_ns,
    __u64 wake_ns,
    __u8 evt_type
) {
    struct ebpf_ring_event_t *ev = bpf_ringbuf_reserve(&early_flow_ringbuf, sizeof(*ev), 0);
    if (!ev)
        return;
    ev->key = *k;
    ev->event_ts_ns = now_ns;
    ev->wake_ts_ns = wake_ns;
    ev->event_type = evt_type;
    bpf_ringbuf_submit(ev, 0);
}

static __always_inline int process_tc_packet(struct __sk_buff *skb, int is_ingress) {
    /* Carbon P1-1: Kéo đủ tối thiểu 62B header vào linear buffer cho paged/non-linear skb trên veth/OVS */
    if (skb->len >= 62 && (void *)(long)skb->data + 62 > (void *)(long)skb->data_end) {
        if (bpf_skb_pull_data(skb, 62) < 0)
            return TC_ACT_OK;
    }
    void *data = (void *)(long)skb->data;
    void *data_end = (void *)(long)skb->data_end;
    __u64 now_ns = bpf_ktime_get_ns();
    __u32 ifidx = skb->ifindex;

    __u32 *dpid_ptr = bpf_map_lookup_elem(&ifindex_to_dpid_map, &ifidx);
    if (!dpid_ptr || *dpid_ptr == 0)
        return TC_ACT_OK;
    __u32 dpid = *dpid_ptr;

    struct ethhdr *eth = data;
    if ((void *)(eth + 1) > data_end)
        return TC_ACT_OK;

    __u16 h_proto = eth->h_proto;
    void *nh = (void *)(eth + 1);
    __u32 vlan_bytes = 0;

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        if (h_proto == bpf_htons(ETH_P_8021Q) || h_proto == bpf_htons(ETH_P_8021AD)) {
            struct vlan_hdr_t *vh = nh;
            if ((void *)(vh + 1) > data_end)
                return TC_ACT_OK;
            h_proto = vh->h_vlan_encapsulated_proto;
            nh = (void *)(vh + 1);
            vlan_bytes += 4;
        }
    }

    if (h_proto != bpf_htons(ETH_P_IP))
        return TC_ACT_OK;

    struct iphdr *ip = nh;
    if ((void *)(ip + 1) > data_end)
        return TC_ACT_OK;
    if (ip->ihl < 5)
        return TC_ACT_OK;
    /* Carbon P1-1: Bỏ qua mảnh IPv4 non-first fragment (frag_off != 0) tránh đọc sai cổng L4 */
    if ((ip->frag_off & bpf_htons(0x1FFF)) != 0)
        return TC_ACT_OK;

    __u8 proto = ip->protocol;
    if (proto != IPPROTO_TCP && proto != IPPROTO_UDP)
        return TC_ACT_OK;

    __u32 s_ip = bpf_ntohl(ip->saddr);
    __u32 d_ip = bpf_ntohl(ip->daddr);
    __u16 s_pt = 0, d_pt = 0;
    __u8 tcp_syn = 0, tcp_ack = 0, tcp_fin_rst = 0;

    void *l4 = (void *)ip + ((__u32)ip->ihl * 4);
    if (proto == IPPROTO_TCP) {
        struct tcphdr *tcp = l4;
        if ((void *)(tcp + 1) > data_end)
            return TC_ACT_OK;
        s_pt = bpf_ntohs(tcp->source);
        d_pt = bpf_ntohs(tcp->dest);
        tcp_syn = tcp->syn ? 1 : 0;
        tcp_ack = tcp->ack ? 1 : 0;
        tcp_fin_rst = (tcp->fin || tcp->rst) ? 1 : 0;
    } else {
        struct udphdr *udp = l4;
        if ((void *)(udp + 1) > data_end)
            return TC_ACT_OK;
        s_pt = bpf_ntohs(udp->source);
        d_pt = bpf_ntohs(udp->dest);
    }

    if (s_pt == 0 || d_pt == 0)
        return TC_ACT_OK;

    /* Chuẩn hóa khóa Bi-Flow 2 chiều theo DPID */
    struct ebpf_biflow_key_t key = {};
    key.dpid = dpid;
    key.proto = proto;
    if (s_ip < d_ip || (s_ip == d_ip && s_pt <= d_pt)) {
        key.ip_lo = s_ip;   key.port_lo = s_pt;
        key.ip_hi = d_ip;   key.port_hi = d_pt;
    } else {
        key.ip_lo = d_ip;   key.port_lo = d_pt;
        key.ip_hi = s_ip;   key.port_hi = s_pt;
    }

    __u64 pkt_len = (__u64)skb->len;
    if (pkt_len > vlan_bytes)
        pkt_len -= vlan_bytes;

    __u32 cfg_k = 0;
    struct ebpf_config_t *cfg = bpf_map_lookup_elem(&ebpf_config_map, &cfg_k);
    __u64 beat1_ns = (cfg && cfg->beat1_ns > 0) ? cfg->beat1_ns : DEFAULT_BEAT1_NS;
    __u64 burst_b = (cfg && cfg->burst_bytes_ceiling > 0) ? cfg->burst_bytes_ceiling : DEFAULT_BURST_BYTES;
    __u64 burst_p = (cfg && cfg->burst_pkts_ceiling > 0) ? cfg->burst_pkts_ceiling : DEFAULT_BURST_PKTS;
    __u32 hs_single = (cfg && cfg->handshake_single_dir_bytes > 0) ? cfg->handshake_single_dir_bytes : DEFAULT_HANDSHAKE_SINGLE;
    __u32 pull_wire = (cfg && cfg->pull_request_wire_bytes > 0) ? cfg->pull_request_wire_bytes : DEFAULT_PULL_WIRE_BYTES;
    __u32 def_gate = (cfg && cfg->default_gate_bytes > 0) ? cfg->default_gate_bytes : DEFAULT_GATE_BYTES;

    struct ebpf_early_biflow_t *st = bpf_map_lookup_elem(&early_biflow_map, &key);
    if (!st) {
        /* Chỉ khởi tạo luồng mới tại tc ingress (Host -> Switch) chống trùng Intra-Rack */
        if (!is_ingress)
            return TC_ACT_OK;
        struct ebpf_early_biflow_t init_st = {};
        init_st.init_src_ip = s_ip;
        init_st.init_dst_ip = d_ip;
        init_st.init_src_port = s_pt;
        init_st.init_dst_port = d_pt;
        init_st.proto = proto;
        init_st.fin_rst_seen = tcp_fin_rst;
        init_st.t_birth_ns = now_ns;
        init_st.t_last_ns = now_ns;
        init_st.gate_bytes = def_gate;
        init_st.init_ifindex = ifidx;
        if (proto == IPPROTO_TCP && tcp_syn && !tcp_ack)
            init_st.t_syn_ns = now_ns;

        init_st.b1_sbytes = pkt_len;
        init_st.b1_spkts = 1;
        init_st.tot_sbytes = pkt_len;
        init_st.tot_spkts = 1;
        if (pkt_len > 100 && pkt_len < 1450)
            init_st.b1_non_mss = 1;

        if (proto == IPPROTO_UDP || pkt_len > hs_single) {
            init_st.state = STATE_AWAKENED;
            init_st.t_wake_ns = now_ns;
            init_st.t_b1_end_ns = now_ns;
        } else {
            init_st.state = STATE_DORMANT;
        }

        bpf_map_update_elem(&early_biflow_map, &key, &init_st, BPF_ANY);
        if (init_st.state == STATE_AWAKENED)
            emit_ring_event(&key, now_ns, now_ns, EVT_WAKE);
        return TC_ACT_OK;
    }

    /* Luồng đã xong (MICE_DONE hoặc STEERED) -> bỏ qua cực nhanh ~20 ns */
    if (st->state == STATE_MICE_DONE || st->state == STATE_STEERED)
        return TC_ACT_OK;

    /* Opus P0 #7: Chống đếm đúp Intra-Rack (h1_1 -> h1_2 cùng switch a1): chỉ đếm gói tại đúng cổng init_ifindex! */
    if (st->init_ifindex != 0 && ifidx != st->init_ifindex)
        return TC_ACT_OK;

    int is_fwd = (s_ip == st->init_src_ip && s_pt == st->init_src_port);
    st->t_last_ns = now_ns;
    if (tcp_fin_rst)
        st->fin_rst_seen = 1;
    if (proto == IPPROTO_TCP && !is_fwd && tcp_syn && tcp_ack && st->t_syn_ack_ns == 0)
        st->t_syn_ack_ns = now_ns;

    if (is_fwd) {
        __sync_fetch_and_add(&st->tot_sbytes, pkt_len);
        __sync_fetch_and_add(&st->tot_spkts, 1);
    } else {
        __sync_fetch_and_add(&st->tot_dbytes, pkt_len);
        __sync_fetch_and_add(&st->tot_dpkts, 1);
    }

    /* Kiểm tra đánh thức từ DORMANT -> AWAKENED khi xuất hiện gói payload đầu tiên */
    if (st->state == STATE_DORMANT) {
        __u64 tot_b = st->tot_sbytes + st->tot_dbytes;
        if (pkt_len > hs_single || tot_b > pull_wire || st->tot_sbytes > pull_wire || st->tot_dbytes > hs_single) {
            st->state = STATE_AWAKENED;
            st->t_wake_ns = now_ns;
            st->t_b1_end_ns = now_ns;
            st->b1_sbytes = st->tot_sbytes;
            st->b1_dbytes = st->tot_dbytes;
            st->b1_spkts = st->tot_spkts;
            st->b1_dpkts = st->tot_dpkts;
            if (pkt_len > 100 && pkt_len < 1450)
                st->b1_non_mss += 1;
            emit_ring_event(&key, now_ns, now_ns, EVT_WAKE);
        }
        return TC_ACT_OK;
    }

    /* Đang trong cửa sổ Beat 1 (<= beat1_ns = 10ms) */
    if (!st->b1_frozen) {
        if (st->t_wake_ns > 0 && (now_ns - st->t_wake_ns) <= beat1_ns) {
            if (is_fwd) {
                st->b1_sbytes += pkt_len;
                st->b1_spkts += 1;
            } else {
                st->b1_dbytes += pkt_len;
                st->b1_dpkts += 1;
            }
            if (pkt_len > 100 && pkt_len < 1450)
                st->b1_non_mss += 1;
            st->t_b1_end_ns = now_ns;
        } else {
            st->b1_frozen = 1;
        }
    }

    /* Trần bùng nổ (Burst Ceiling = 64KB / 64 pkts) -> đẩy sự kiện sớm ĐÚNG 1 LẦN */
    __u64 all_b = st->tot_sbytes + st->tot_dbytes;
    __u64 all_p = (__u64)st->tot_spkts + (__u64)st->tot_dpkts;
    if (st->state == STATE_AWAKENED && (all_b >= burst_b || all_p >= burst_p)) {
        st->b1_frozen = 1;
        st->state = STATE_BURST_SENT;
        emit_ring_event(&key, now_ns, st->t_wake_ns, EVT_BURST_CEILING);
    }

    /* Stage 2 Byte-Gate tức thì trong kernel (< 50 us, 0 polling!) */
    if (st->state == STATE_CANDIDATE && !st->fin_rst_seen && all_b >= (__u64)st->gate_bytes) {
        st->state = STATE_STEERED;
        emit_ring_event(&key, now_ns, st->t_wake_ns, EVT_GATE_HIT);
    }

    return TC_ACT_OK;
}

SEC("classifier/ingress")
int tc_early_ingress(struct __sk_buff *skb) {
    return process_tc_packet(skb, 1);
}

SEC("classifier/egress")
int tc_early_egress(struct __sk_buff *skb) {
    return process_tc_packet(skb, 0);
}

char _license[] SEC("license") = "GPL";
