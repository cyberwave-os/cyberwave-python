"""
RTP Opus Microphone — forward an intercom's Opus stream to Cyberwave without decoding it.

Many IP intercoms, robots and tools send Opus over RTP. The microphone mixin
listens on a UDP port and hands every Opus packet to WebRTC as it is: nothing is
decoded or re-encoded. Taps (``self.microphones["intercom"].subscribe``) and the
Zenoh ``audio/intercom`` channel get PCM decoded only while someone listens.

Send a test stream from another terminal (GStreamer):

    gst-launch-1.0 audiotestsrc is-live=true wave=sine ! audioconvert ! audioresample \\
        ! opusenc ! rtpopuspay pt=111 ! udpsink host=127.0.0.1 port=5004

or with FFmpeg:

    ffmpeg -re -f lavfi -i sine=frequency=440 -c:a libopus -f rtp rtp://127.0.0.1:5004

G.711 senders (``codec="pcmu"`` / ``"pcma"``) work too: they are decoded and
encoded to Opus once, since the platform takes Opus only.

Requirements:
    pip install 'cyberwave[microphone]'
    CYBERWAVE_API_KEY, CYBERWAVE_TWIN_UUID (a microphone twin)
"""

from cyberwave.driver import BaseMicrophoneDriver, DeviceStatus, MicrophoneSourceConfig


class Intercom(BaseMicrophoneDriver):
    MICROPHONE_SOURCE = MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", mic_name="intercom")

    def on_microphone_status(self, mic: str, status: DeviceStatus, reason: str | None) -> None:
        print(f"{mic}: {status.value}" + (f" ({reason})" if reason else ""))


Intercom.main()
