"""
Push Opus Microphone — forward Opus a robot SDK already delivers, without decoding it.

For robots that hand you encoded audio from their own session (e.g. a
quadruped's WebRTC audio): call ``push_opus()`` for every packet with its
capture time. The packets reach the twin's WebRTC stream unchanged, and a pause
in the capture times becomes a timestamp gap the receiver conceals.
``RobotAudio`` stands in for the robot SDK here: it encodes a tone to Opus.

In a robot driver, compose ``MicrophoneMixin`` with your
``BaseDriver``/``BaseROS2Driver`` instead: it starts itself once the driver is
active. A robot SDK that delivers PCM uses ``MicrophoneSourceConfig.push(codec="pcm")``
and ``push_audio()``, which is encoded once.

Requirements:
    pip install 'cyberwave[microphone]'
    CYBERWAVE_API_KEY, CYBERWAVE_TWIN_UUID (a microphone twin)
"""

import threading
import time

import numpy as np

from cyberwave.driver import BaseMicrophoneDriver, MicrophoneSourceConfig
from cyberwave.sensor.audio_passthrough import OpusChunkEncoder


class RobotAudio:
    """Stand-in for a robot SDK: emits 20 ms Opus packets with their capture time."""

    def __init__(self, on_packet):
        self.on_packet, self.stop_event = on_packet, threading.Event()
        self.encoder = OpusChunkEncoder(channels=1)

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t = np.arange(960) / 48000
        n = 0
        while not self.stop_event.is_set():
            tone = (np.sin(2 * np.pi * 440 * (t + n * 0.02)) * 6000).astype(np.int16)
            for packet in self.encoder.encode(tone):
                self.on_packet(packet, time.time())
            n += 1
            time.sleep(0.02)

    def stop(self):
        self.stop_event.set()


class RobotMicrophone(BaseMicrophoneDriver):
    MICROPHONE_SOURCE = MicrophoneSourceConfig.push(mic_name="robot_mic", codec="opus")

    async def on_connect_to_device(self):
        # Hand every Opus packet from the robot SDK to Cyberwave, with its capture time.
        self.robot = RobotAudio(on_packet=lambda packet, captured_at: self.push_opus(packet, capture_time=captured_at))
        self.robot.start()

    async def on_shutdown(self):
        self.robot.stop()
        await super().on_shutdown()


RobotMicrophone.main()
