"""Windows stdio transport for this AutoDL SSH connection, paced on its physical WLAN."""
import ipaddress
import json
import msvcrt
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time


HOST, port_text = sys.argv[1:]
PORT = int(port_text)
WRITE_BYTES = 900
RATE = 80 * 1024


def wlan_target():
    # Query the physical adapter's own IPv4 DNS; keep system DNS and routing intact.
    script = r"""
    $ErrorActionPreference='Stop'
    $ifaces=Get-NetAdapter -Physical | Where-Object {$_.Status -eq 'Up' -and $_.InterfaceType -eq 71}
    $rows=foreach ($iface in $ifaces) {
        $cfg=Get-NetIPConfiguration -InterfaceIndex $iface.InterfaceIndex
        if (-not $cfg.IPv4DefaultGateway) { continue }
        $v4=@($cfg.IPv4Address | Where-Object {$_.IPAddress -notlike '169.254.*'})[0]
        if (-not $v4) { continue }
        $metric=(Get-NetIPInterface -InterfaceIndex $iface.InterfaceIndex -AddressFamily IPv4).InterfaceMetric
        $servers=(Get-DnsClientServerAddress -InterfaceIndex $iface.InterfaceIndex -AddressFamily IPv4).ServerAddresses
        foreach ($dns in $servers) {
            try {
                $ips=Resolve-DnsName -Name $env:SO101_RELAY_HOST -Type A -Server $dns -DnsOnly -NoHostsFile -QuickTimeout
                foreach ($answer in $ips) {
                    if ($answer.Type -eq 'A') {
                        [pscustomobject]@{index=$iface.InterfaceIndex;local=$v4.IPAddress;remote=$answer.IPAddress;metric=$metric}
                    }
                }
            } catch {continue}
        }
    }
    ConvertTo-Json -InputObject @($rows | Sort-Object metric) -Compress
    """
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
                            check=True, capture_output=True, timeout=22, env={**os.environ, "SO101_RELAY_HOST": HOST})
    for row in json.loads(result.stdout):
        remote = ipaddress.IPv4Address(row["remote"])
        if remote.is_global:
            return int(row["index"]), str(ipaddress.IPv4Address(row["local"])), str(remote)
    raise RuntimeError(f"No active physical WLAN with a usable IPv4 DNS answer for {HOST}")


def relay():
    for fd in (0, 1):
        msvcrt.setmode(fd, os.O_BINARY)
    index, local, remote = wlan_target()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as conn:
        # Windows IP_UNICAST_IF takes a DWORD interface index in network byte order.
        conn.setsockopt(socket.IPPROTO_IP, 31, struct.pack("!I", index))
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.bind((local, 0))
        conn.settimeout(10)
        conn.connect((remote, PORT))
        conn.settimeout(None)

        def upload():
            deadline = 0.0
            try:
                while data := os.read(0, 65536):
                    for pos in range(0, len(data), WRITE_BYTES):
                        part = data[pos:pos + WRITE_BYTES]
                        wait = deadline - time.perf_counter()
                        if wait > 0:
                            time.sleep(wait)
                        conn.sendall(part)
                        deadline = time.perf_counter() + len(part) / RATE
            except OSError:
                pass
            finally:
                try:
                    conn.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        threading.Thread(target=upload, daemon=True).start()
        while received := conn.recv(65536):
            remaining = memoryview(received)
            while remaining:
                remaining = remaining[os.write(1, remaining):]


if __name__ == "__main__":
    try:
        relay()
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        sys.exit(f"AutoDL WLAN transport: {exc}")
