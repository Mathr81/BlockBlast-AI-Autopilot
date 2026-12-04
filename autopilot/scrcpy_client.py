"""
scrcpy_client.py — Client scrcpy minimal (flux vidéo H.264 + injection tactile).

Remplace py-scrcpy-client, dont le serveur embarqué (v1.20) plante sur Android 14+
(SurfaceControl.createDisplay n'existe plus). Utilise le serveur officiel scrcpy
v4.1 (fichier `scrcpy-server` à côté de ce module, licence Apache 2.0) et garde la
même interface : start(), stop(), last_frame, resolution, device_name, control.touch().
"""
import os
import random
import struct
import threading
import time

import av
from adbutils import AdbError, Network

SERVER_VERSION = "4.1"  # doit correspondre EXACTEMENT au fichier scrcpy-server fourni
SERVER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scrcpy-server")
DEVICE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"

ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2
_TYPE_INJECT_TOUCH = 2
_POINTER_ID_FINGER = -2  # POINTER_ID_GENERIC_FINGER côté serveur


class Client:
    def __init__(self, device, max_fps=30, bitrate=8_000_000):
        self.device = device
        self.max_fps = max_fps
        self.bitrate = bitrate
        self.last_frame = None
        self.resolution = None
        self.device_name = None
        self.alive = False
        self.control = self  # compat : client.control.touch(...)
        self._video = self._ctrl = self._server = None
        self._lock = threading.Lock()

    def start(self, threaded=True):
        scid = random.randint(0, 0x7FFFFFFF)
        self.device.sync.push(SERVER_FILE, DEVICE_SERVER_PATH)
        cmd = (
            f"CLASSPATH={DEVICE_SERVER_PATH} app_process / com.genymobile.scrcpy.Server "
            f"{SERVER_VERSION} scid={scid:08x} log_level=info audio=false "
            f"tunnel_forward=true max_fps={self.max_fps} video_bit_rate={self.bitrate} "
            "send_frame_meta=false send_stream_meta=false clipboard_autosync=false"
        )
        self._server = self.device.shell(cmd, stream=True)

        socket_name = f"scrcpy_{scid:08x}"
        self._video = self._connect(socket_name)
        if self._video.recv(1) != b"\x00":
            raise ConnectionError("scrcpy-server : octet de synchronisation absent")
        self._ctrl = self._connect(socket_name)
        self.device_name = self._recv_exact(self._video, 64).split(b"\x00")[0].decode("utf-8", "replace")

        self.alive = True
        if threaded:
            threading.Thread(target=self._stream_loop, daemon=True).start()
        else:
            self._stream_loop()

    def _connect(self, socket_name):
        for _ in range(50):  # le serveur met ~0,5-1 s à ouvrir son socket
            try:
                return self.device.create_connection(Network.LOCAL_ABSTRACT, socket_name)
            except AdbError:
                time.sleep(0.1)
        raise ConnectionError(f"scrcpy-server injoignable :\n{self._server_log()}")

    def _server_log(self):
        try:
            self._server.conn.settimeout(1)
            return self._server.conn.recv(8192).decode("utf-8", "replace")
        except Exception:
            return "(pas de log serveur)"

    @staticmethod
    def _recv_exact(sock, n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Flux scrcpy coupé")
            buf += chunk
        return buf

    def _stream_loop(self):
        codec = av.CodecContext.create("h264", "r")
        while self.alive:
            try:
                data = self._video.recv(0x10000)
            except OSError:
                break
            if not data:
                break
            try:
                for packet in codec.parse(data):
                    for frame in codec.decode(packet):
                        self.resolution = (frame.width, frame.height)
                        self.last_frame = frame.to_ndarray(format="bgr24")
            except av.error.InvalidDataError:
                continue
        self.alive = False

    def touch(self, x, y, action=ACTION_DOWN):
        if self.resolution is None:
            return
        w, h = self.resolution
        pressure = 0 if action == ACTION_UP else 0xFFFF
        msg = struct.pack(">BBqiiHHHII", _TYPE_INJECT_TOUCH, action, _POINTER_ID_FINGER,
                          int(x), int(y), w, h, pressure, 0, 0)
        with self._lock:
            self._ctrl.send(msg)

    def stop(self):
        self.alive = False
        for s in (self._ctrl, self._video, self._server):
            try:
                if s is not None:
                    s.close()
            except Exception:
                pass
