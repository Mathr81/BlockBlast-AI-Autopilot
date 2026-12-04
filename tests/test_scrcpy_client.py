import struct

from autopilot.scrcpy_client import ACTION_DOWN, ACTION_UP, Client


class _FakeSocket:
    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(data)


def test_touch_message_matches_scrcpy_v4_protocol():
    c = Client(device=None)
    c._ctrl = _FakeSocket()
    c.resolution = (1084, 2412)
    c.control.touch(100, 2000, ACTION_DOWN)
    c.control.touch(100, 2000, ACTION_UP)
    down, up = c._ctrl.sent
    assert len(down) == 32  # taille fixe d'un INJECT_TOUCH_EVENT (app/src/control_msg.c)
    assert struct.unpack(">BBqiiHHHII", down) == (2, 0, -2, 100, 2000, 1084, 2412, 0xFFFF, 0, 0)
    assert struct.unpack(">BBqiiHHHII", up)[1] == 1 and struct.unpack(">BBqiiHHHII", up)[7] == 0
