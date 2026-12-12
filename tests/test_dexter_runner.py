"""CPU checks for the Dexter client. No checkpoint, Metal or live screen required."""

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts import dexter_chrome_bridge as bridge
from scripts import dexter_macos_test as runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.frombytes("RGB", (320, 256), bytes(range(256)) * 960)
        self.tok = Mock()
        self.tok.encode.return_value = SimpleNamespace(ids=[1, 2, 3])

    def test_patch_layout_matches_original_float_bytes(self):
        for size in ((192, 192), (288, 288), (320, 256)):
            pixels = np.asarray(self.image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
            norm = ((pixels / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
            gh, gw = size[1] // 16, size[0] // 16
            old = np.stack([norm, norm]).reshape(2, 3, gh // 2, 2, 16, gw // 2, 2, 16)
            patches, h, w = runner.image_patches(self.image, size)
            self.assertEqual((h, w), (gh, gw))
            self.assertEqual(patches.tobytes(), old.transpose(2, 5, 3, 6, 1, 0, 4, 7).tobytes())

    def test_snapshot_version_preserves_packets_and_invalidates_on_change(self):
        versioned, hashed = {}, {}
        fk = fvk = None
        for version, x, flags in [(1, 0.5, 3), (1, 0.5, 0), (1, 0.6, 2), (2, 0.6, 3)]:
            image = self.image if version == 1 else Image.new("RGB", self.image.size, "white")
            args = (self.tok, image, "Click", (x, 0.5))
            opts = dict(fovea_crop_px=128, fovea_render_px=192, n_states=8, use_delta=True,
                        last_sent_frame_key=fk, last_sent_fovea_key=fvk)
            ref = runner.build_packet(*args, hashed, **opts)
            result = runner.build_packet(*args, versioned, **opts, frame_version=version)
            self.assertEqual(result, ref)
            packet, fk, fvk = result
            self.assertEqual(struct.unpack_from("<I", packet, 4)[0], flags)

    def test_no_cache_client_always_sends_full_payload(self):
        proc = Mock()
        proc.stdout.readline.side_effect = [b"READY\n", b"{}", b"{}"]
        with patch.object(runner.subprocess, "Popen", return_value=proc):
            client = runner.DexterDaemonClient("test", "model", no_cache=True)
        cache = {}
        for _ in range(2):
            client.infer(self.tok, self.image, "test", (0.5, 0.5), cache, 128, 192, True, 8, frame_version=1)
        packets = [call.args[0] for call in proc.stdin.write.call_args_list[1::2]]
        self.assertEqual(packets[0][:4], b"DXFR")
        self.assertEqual(packets[0], packets[1])

    def test_hires_cannot_change_click_into_another_action(self):
        server = bridge.DexterBridgeServer.__new__(bridge.DexterBridgeServer)
        server.tok, server.client = self.tok, Mock()
        server.default_crop, server.default_render, server.default_n_states = 128, 192, 8
        server.default_confirm_crop, server.default_confirm_render = 128, 384
        server.default_click_gate, server.default_settle_px, server.default_min_click_prob = "hires", 16, 0.35
        def prediction(g):
            return (dict(pointer_xy=[0.5, 0.5], gesture=g, gesture_probs=[float(i == g) for i in range(7)]), 1, 1)
        for gesture in (1, 2, 3, 4, 5):
            server.client.infer.side_effect = [prediction(2), prediction(gesture)]
            session = bridge.SessionState(last_pil_img=self.image, last_frame_version=1)
            reply = server._run_step_sync(session, dict(prompt="Click", reuse_frame=True))
            self.assertEqual(reply["execute_gesture"], gesture == 2)
