#!/data/data/com.termux/files/usr/bin/python
"""Standalone Android/Termux client. Reads a downloaded PNG. No DuckSidian connection."""
import argparse
from ipaddress import IPv4Address
from pathlib import Path
import struct
import subprocess
import sys

from PIL import Image

# This fixed remote command only contacts the specified USB device.
# There are no variables from the image or shell commands supplied by the bot.
USB = r"""
set -e
test "$(cat /sys/class/usbmisc/lp0/device/../product)" = QL-570
test "$(cat /sys/class/usbmisc/lp0/device/../idVendor)" = 04f9
exec 3<>/dev/usb/lp0
read_reply() {
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        answer=$(timeout 3 dd bs=32 count=1 <&3 2>/dev/null | hexdump -v -e '1/1 "%02x"')
        if [ -n "$answer" ]; then echo "$answer"; return 0; fi
        sleep 0.2
    done
    return 1
}
printf '\033iS' >&3
sleep 1
read_reply
cat >&3
sleep 1
for n in 1 2 3 4 5 6 7 8; do
    read_reply || break
    case "$answer" in
      ????????????????????????????????????01*|????????????????????????????????????02*) break;;
    esac
done
exec 3>&-
"""


def raster(canvas) -> bytes:
    """One upright print, 300 dpi, 35 dot feed, end-of-job cut. No automatic retries."""
    if canvas.size != (663, 306):
        raise ValueError("Нужен макет 29 × 62 мм.")
    art = canvas.transpose(Image.Transpose.ROTATE_90)
    paper = Image.new("1", (720, art.height), 1)
    paper.paste(art, (720 - 6 - art.width, 0))
    data = paper.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
    data = bytes(x ^ 255 for x in data)
    header = bytes(200) + b"\x1b@\x1biz\xce\x0a\x1d\x00" + struct.pack("<I", art.height) + bytes(2)
    cut = b"\x1biM\x40\x1biA\x01\x1biK\x08\x1bid\x23\x00"
    rows = (b"g\x00\x5a" + data[i:i+90] for i in range(0, len(data), 90))
    return header + cut + b"".join(rows) + b"\x1a"


def prepare(path):
    with Image.open(path) as src:
        if src.format != "PNG" or src.size != (733, 343):
            raise ValueError("Нужен оригинал «PNG без сжатия» 733 × 343 из карточки этикетки.")
        area = src.crop((35, 18, 698, 324)).convert("L")
        return raster(area.point(lambda p: 255 if p >= 140 else 0, "1"))


def read_status(stream):
    p = bytes.fromhex(stream.readline().decode("ascii").strip())
    if len(p) != 32 or not p.startswith(bytes.fromhex("8020423432")):
        raise ValueError("Нет ответа QL-570. Проверь USB, питание и наличие /dev/usb/lp0 на NanoPi.")
    if p[8:10] != bytes(2) or p[18] == 2:
        raise ValueError("Принтер сообщил об ошибке. Проверь ленту и крышку.")
    return p


def exchange(stream, writer, data):
    state = read_status(stream)
    if state[10:12] != b"\x1d\x0a" or state[17] != 0:
        raise ValueError("Принтер ожидает другую ленту. Нужна сплошная 29 мм.")
    if state[18:20] != bytes(2):
        raise ValueError("Принтер занят.")
    writer.write(data)
    writer.close()
    for _ in range(8):
        if read_status(stream)[18] == 1:
            return
    raise ValueError("Нет подтверждения завершения.")


def main():
    parser = argparse.ArgumentParser(description="Печать одной этикетки с телефона на QL-570")
    parser.add_argument("png", type=Path)
    parser.add_argument("--host", type=IPv4Address, default="192.168.2.1")
    parser.add_argument("--dry-run", action="store_true", help="проверить файл без подключения к принтеру")
    args = parser.parse_args()
    data = prepare(args.png)
    print("QL-570 · 29 × 62 мм · 1 шт.")
    if args.dry_run:
        print(f"Макет проверен, {len(data)} байт. Без подключения и печати.")
        return
    print("Файл", repr(args.png.name), "· NanoPi", args.host)
    if input("Отправить одну наклейку? Введи 1 для печати или нажми Enter для отмены. ").strip() != "1":
        return
    cmd = ["ssh", "-T", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=8",
           "-o", "ServerAliveCountMax=2", "-o", "StrictHostKeyChecking=ask", "-o", "ForwardAgent=no",
           "-o", "ClearAllForwardings=yes", f"root@{args.host}", USB]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            exchange(proc.stdout, proc.stdin, data)
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
    print("Принтер подтвердил завершение.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyboardInterrupt) as exc:
        print(str(exc), "Повтора не будет. Проверь принтер перед следующей попыткой.", file=sys.stderr)
        sys.exit(1)
