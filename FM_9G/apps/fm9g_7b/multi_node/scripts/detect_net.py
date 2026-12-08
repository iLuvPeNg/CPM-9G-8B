#!/usr/bin/env python3
"""Pure-stdlib Linux NIC & InfiniBand HCA detector (works inside minimal containers without iproute2/net-tools)."""
import argparse
import array
import fcntl
import glob
import os
import socket
import struct


def list_ipv4_ifaces():
    """Return list of (iface_name, ipv4_str) via SIOCGIFCONF."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        max_bytes = 16384
        buf = array.array("B", b"\0" * max_bytes)
        outbytes = struct.unpack(
            "iL",
            fcntl.ioctl(
                s.fileno(),
                0x8912,  # SIOCGIFCONF
                struct.pack("iL", max_bytes, buf.buffer_info()[0]),
            ),
        )[0]
        raw = buf.tobytes()[:outbytes]
        ifaces = []
        # On 64-bit Linux struct ifreq is 40 bytes (16B name + 24B sockaddr)
        step = 40 if struct.calcsize("P") == 8 else 32
        for i in range(0, len(raw), step):
            name = raw[i : i + 16].split(b"\0", 1)[0].decode("utf-8", errors="ignore")
            ip = socket.inet_ntoa(raw[i + 20 : i + 24])
            if name:
                ifaces.append((name, ip))
        return ifaces
    finally:
        s.close()


def resolve_host_ip(host: str) -> str:
    if not host:
        return ""
    try:
        return socket.gethostbyname(host)
    except OSError:
        return host


def detect_iface(node_ip: str = "", master_addr: str = "") -> str:
    ifaces = list_ipv4_ifaces()
    # 1. Exact match against NODE_IP (from hosts.txt)
    if node_ip:
        target = resolve_host_ip(node_ip)
        for name, ip in ifaces:
            if ip == target:
                return name
    # 2. Match outgoing IP used to reach MASTER_ADDR
    if master_addr:
        try:
            target_master = resolve_host_ip(master_addr)
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((target_master, 80))
            out_ip = s.getsockname()[0]
            s.close()
            for name, ip in ifaces:
                if ip == out_ip:
                    return name
        except OSError:
            pass
    # 3. Default route interface from /proc/net/route
    try:
        with open("/proc/net/route", "r", encoding="utf-8") as f:
            for line in f.readlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "00000000":
                    return parts[0]
    except OSError:
        pass
    # 4. First non-loopback interface
    for name, ip in ifaces:
        if name != "lo" and not ip.startswith("127."):
            return name
    return ""


def detect_ib_hcas() -> str:
    active = []
    for hca_dir in sorted(glob.glob("/sys/class/infiniband/*")):
        if not os.path.isdir(hca_dir):
            continue
        hca = os.path.basename(hca_dir)
        for state_path in glob.glob(os.path.join(hca_dir, "ports", "*", "state")):
            try:
                if "ACTIVE" in open(state_path, "r", encoding="utf-8").read():
                    active.append(hca)
                    break
            except OSError:
                continue
    return ",".join(active)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["iface", "hca"], default="iface")
    p.add_argument("--ip", default="")
    p.add_argument("--master", default="")
    args = p.parse_args()
    if args.mode == "hca":
        print(detect_ib_hcas())
    else:
        print(detect_iface(args.ip, args.master))


if __name__ == "__main__":
    main()
