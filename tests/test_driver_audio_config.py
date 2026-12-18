"""Microphone sources, speaker sinks and the speaker mixer: configuration and mixing, no PyAV.

The compatibility tests read twin metadata the way the ``generic-microphone``
and ``generic-speaker`` edge drivers do; when those drivers are next to this
SDK (the monorepo), their own parsers are loaded and compared directly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cyberwave.driver import (
    MicrophoneSourceConfig,
    SpeakerSinkConfig,
)
from cyberwave.driver.sensors.audio_sink import SpeakerConfigurationError
from cyberwave.driver.sensors.audio_source import (
    MicrophoneConfigurationError,
    build_audio_channel,
    zenoh_channel_segment,
)
from cyberwave.sensor.audio_mixing import PriorityMixer

_DRIVERS = Path(__file__).resolve().parents[3] / "cyberwave-edge-runtime/runtime-services/drivers/native/cyberwave"

_METADATA_KEYS = (
    "AUDIO_DEVICE",
    "ENABLE_AUDIO",
    "ENABLE_RECORDING",
    "AUTO_RECORDING_AUDIO",
    "AUDIO_CHANNEL",
    "AUDIO_SENSOR_ID",
    "AUDIO_MIC_NAME",
    "ASSET_KEY",
    "AUDIO_SAMPLE_RATE",
    "AUDIO_CHANNELS",
    "CHANNELS",
    "SERIAL_NUMBER",
    "SPEAKER_NAME",
    "AUDIO_SPEAKER_NAME",
    "ENABLE_SPEAKER",
    "AUTO_PLAY_ON_BOOT",
    "AUDIO_VOLUME",
    "AUDIO_BIT_DEPTH",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CYBERWAVE_TWIN_JSON_FILE", raising=False)
    for key in _METADATA_KEYS:
        monkeypatch.delenv(f"CYBERWAVE_METADATA_{key}", raising=False)


# ── MicrophoneSourceConfig ───────────────────────────────────────────────────


def test_rtp_opus_is_forwarded_and_other_codecs_are_encoded() -> None:
    opus = MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", mic_name="intercom")
    assert opus.forwarded and opus.codec == "opus" and opus.rtp_address == ("0.0.0.0", 5004)
    pcmu = MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", codec="pcmu")
    assert not pcmu.forwarded and pcmu.rate_hz == 8000
    l16 = MicrophoneSourceConfig.from_url("rtp://239.1.1.1:5004", codec="l16", rate_hz=16000)
    assert not l16.forwarded and l16.rate_hz == 16000
    assert MicrophoneSourceConfig.push(codec="opus").forwarded
    assert not MicrophoneSourceConfig.push(codec="pcm", rate_hz=16000).forwarded
    assert MicrophoneSourceConfig.from_url("rtsp://10.0.0.5/a", codec="opus").forwarded
    assert not MicrophoneSourceConfig.from_url("rtsp://10.0.0.5/a").forwarded
    assert not MicrophoneSourceConfig.device("hw:CARD=ReSpeaker").forwarded


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", codec="aac"), "codec="),
        (lambda: MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", codec="l16"), "rate_hz"),
        (lambda: MicrophoneSourceConfig.from_url("rtp://0.0.0.0:5004", codec="pcmu", rate_hz=16000), "8000"),
        (lambda: MicrophoneSourceConfig.from_url("rtp://0.0.0.0"), "port"),
        (lambda: MicrophoneSourceConfig.from_url("http://u:secret@cam/a"), "unsupported"),
        (lambda: MicrophoneSourceConfig.push(codec="aac"), "push codec"),
        (lambda: MicrophoneSourceConfig.zenoh(""), "UUID"),
    ],
)
def test_bad_microphone_configs_are_refused(call: Any, match: str) -> None:
    with pytest.raises(MicrophoneConfigurationError, match=match) as info:
        call()
    assert "secret" not in str(info.value)


def test_urls_are_redacted_in_descriptions() -> None:
    config = MicrophoneSourceConfig.from_url("rtsp://admin:hunter2@10.0.0.5/audio", mic_name="door")
    assert "hunter2" not in config.describe() and "***@" in config.describe()


def test_device_selectors() -> None:
    assert MicrophoneSourceConfig.device("default").input_device is None
    assert MicrophoneSourceConfig.device("2").input_device == 2
    assert MicrophoneSourceConfig.device("hw:CARD=ReSpeaker").input_device == "hw:CARD=ReSpeaker"


def test_channel_naming_matches_the_generic_driver() -> None:
    assert build_audio_channel("Mic Array #1") == "audio/mic_array_1"
    assert build_audio_channel("1st") == "audio/s_1st"
    assert build_audio_channel(None) == "audio/default"
    assert zenoh_channel_segment("!!!") == "sensor"


def test_metadata_configures_a_device_microphone(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "AUDIO_DEVICE": "3",
        "AUDIO_MIC_NAME": "mic_array",
        "AUDIO_SENSOR_ID": "Front Mic",
        "AUTO_RECORDING_AUDIO": "true",
        "AUDIO_SAMPLE_RATE": "16000",
        "CHANNELS": "2",
    }.items():
        monkeypatch.setenv(f"CYBERWAVE_METADATA_{key}", value)
    config = MicrophoneSourceConfig.from_env({})
    assert config.kind == "device" and config.input_device == 3
    assert config.mic_name == "mic_array"
    assert config.zenoh_channel == "audio/front_mic"
    assert config.rate_hz == 16000 and config.channels == 2
    # enable_recording unset follows auto_recording_audio, which asks to record.
    assert config.recording_commands and config.recording and config.webrtc


def test_metadata_falls_back_to_the_twin_json_sensor(monkeypatch: pytest.MonkeyPatch) -> None:
    twin = {"capabilities": {"sensors": [{"id": "mic", "type": "microphone", "parameters": {"audio_device": "ReSpeaker"}}]}}
    monkeypatch.setenv("CYBERWAVE_METADATA_ENABLE_AUDIO", "false")
    monkeypatch.setenv("CYBERWAVE_METADATA_AUDIO_CHANNEL", "audio/custom")
    config = MicrophoneSourceConfig.from_env(twin)
    assert config.input_device == "ReSpeaker"
    assert not config.webrtc and not config.recording
    assert config.zenoh_channel == "audio/custom"


def test_metadata_url_selects_a_network_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CYBERWAVE_METADATA_AUDIO_DEVICE", "rtp://0.0.0.0:5004")
    config = MicrophoneSourceConfig.from_env({})
    assert config.kind == "rtp" and config.forwarded


def test_an_http_bridge_device_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CYBERWAVE_METADATA_AUDIO_DEVICE", "http://host.docker.internal:8100")
    with pytest.raises(MicrophoneConfigurationError, match="generic-microphone"):
        MicrophoneSourceConfig.from_env({})


# ── Generic-driver compatibility ─────────────────────────────────────────────


def _load_generic(driver: str) -> types.ModuleType:
    src = _DRIVERS / driver / "src"
    if not (src / "audio_config.py").is_file():
        pytest.skip(f"{driver} is not next to this SDK (public SDK checkout)")
    name = f"_generic_{driver.replace('-', '_')}_audio_config"
    # The modules import their siblings by bare name.
    monkeypatch_path = str(src)
    sys.path.insert(0, monkeypatch_path)
    try:
        spec = importlib.util.spec_from_file_location(name, src / "audio_config.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # e.g. needs a newer Python than this run
            sys.modules.pop(name, None)
            pytest.skip(f"cannot load {driver}'s audio_config here: {exc}")
        return module
    finally:
        sys.path.remove(monkeypatch_path)


_MIC_CASES = [
    {},
    {"AUDIO_MIC_NAME": "mic_array", "AUDIO_SENSOR_ID": "Mic Array #2"},
    {"AUDIO_CHANNEL": "audio/explicit", "ENABLE_RECORDING": "false", "AUTO_RECORDING_AUDIO": "true"},
    {"ENABLE_AUDIO": "false", "ENABLE_RECORDING": "true"},
    {"AUDIO_DEVICE": "default", "AUTO_RECORDING_AUDIO": "1"},
    {"AUDIO_DEVICE": "4", "ENABLE_AUDIO": ""},
]


@pytest.mark.parametrize("metadata", _MIC_CASES)
def test_microphone_metadata_reads_like_the_generic_driver(
    metadata: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    generic = _load_generic("generic-microphone")
    twin_file = tmp_path / "twin.json"
    twin_file.write_text(json.dumps({"metadata": {}}))
    monkeypatch.setenv("CYBERWAVE_TWIN_JSON_FILE", str(twin_file))
    for key, value in metadata.items():
        monkeypatch.setenv(f"CYBERWAVE_METADATA_{key}", value)

    config = MicrophoneSourceConfig.from_env()

    env = lambda key: metadata.get(key)  # noqa: E731
    mic_name = (env("AUDIO_MIC_NAME") or generic.DEFAULT_MIC_NAME).strip() or generic.DEFAULT_MIC_NAME
    sensor_id = (env("AUDIO_SENSOR_ID") or "").strip() or mic_name
    channel = (env("AUDIO_CHANNEL") or "").strip() or generic.build_audio_channel(sensor_id)
    enable_audio = generic.parse_bool(env("ENABLE_AUDIO"), default=True)
    auto = generic.parse_bool(env("AUTO_RECORDING_AUDIO"), default=False)
    enable_recording = generic.resolve_enable_recording(env("ENABLE_RECORDING"), auto_recording_audio=auto)
    assert config.mic_name == mic_name
    assert config.zenoh_channel == channel
    assert config.webrtc == enable_audio
    assert config.recording_commands == enable_recording
    assert config.recording == (enable_audio and enable_recording and auto)
    assert config.input_device == generic.parse_audio_device_selector(generic.metadata_audio_device_env())


_SPEAKER_CASES = [
    {},
    {"SPEAKER_NAME": "front", "AUDIO_VOLUME": "1.7", "AUDIO_CHANNELS": "1"},
    {"AUDIO_SPEAKER_NAME": "rear", "ENABLE_SPEAKER": "false", "AUTO_PLAY_ON_BOOT": "true"},
    {"ENABLE_AUDIO": "true", "AUTO_PLAY_ON_BOOT": "true", "AUDIO_DEVICE": "2", "AUDIO_SAMPLE_RATE": "44100"},
    {"AUDIO_BIT_DEPTH": "24", "AUDIO_CHANNEL": "audio/mic"},
]


@pytest.mark.parametrize("metadata", _SPEAKER_CASES)
def test_speaker_metadata_reads_like_the_generic_driver(metadata: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    generic = _load_generic("generic-speaker")
    monkeypatch.setenv("CYBERWAVE_TWIN_UUID", "00000000-0000-0000-0000-0000000000aa")
    for key, value in metadata.items():
        monkeypatch.setenv(f"CYBERWAVE_METADATA_{key}", value)

    expected = generic.SpeakerConfig.from_env()
    config = SpeakerSinkConfig.from_env({})

    assert config.speaker_name == expected.speaker_name
    assert config.rate_hz == expected.sample_rate
    assert config.channels == expected.channels
    assert config.bit_depth == expected.bit_depth
    assert config.volume == pytest.approx(expected.volume)
    assert config.output_device == expected.device_selector


# ── SpeakerSinkConfig ────────────────────────────────────────────────────────


def test_speaker_sink_factories() -> None:
    rtp = SpeakerSinkConfig.to_url("rtp://10.0.0.7:5004", speaker_name="door")
    assert (rtp.codec, rtp.rate_hz, rtp.rtp_payload_type, rtp.rtp_address) == ("opus", 48000, 111, ("10.0.0.7", 5004))
    pcmu = SpeakerSinkConfig.to_url("rtp://10.0.0.7:5004", codec="pcmu")
    assert (pcmu.rate_hz, pcmu.rtp_payload_type) == (8000, 0)
    push = SpeakerSinkConfig.push(lambda chunk: None, codec="pcm", rate_hz=16000)
    assert push.kind == "push" and push.rate_hz == 16000
    with pytest.raises(SpeakerConfigurationError):
        SpeakerSinkConfig.to_url("rtp://10.0.0.7:5004", codec="pcmu", channels=2)
    with pytest.raises(SpeakerConfigurationError):
        SpeakerSinkConfig.to_url("udp://10.0.0.7:5004")
    with pytest.raises(SpeakerConfigurationError):
        SpeakerSinkConfig.push("not callable")  # type: ignore[arg-type]


# ── PriorityMixer ────────────────────────────────────────────────────────────


def _mixer(**kwargs: Any) -> PriorityMixer:
    return PriorityMixer(target_channels=1, frames_per_chunk=160, sample_rate=8000, **kwargs)


def _tone(value: int, samples: int = 160) -> np.ndarray:
    return np.full((samples, 1), value, dtype=np.int16)


def test_a_higher_priority_channel_ducks_the_others() -> None:
    mixer = _mixer(duck_gain=0.25)
    music = mixer.open_input("music", priority=0)
    voice = mixer.open_input("assistant", priority=10)
    music.push(_tone(1000, 320))
    voice.push(_tone(400))
    first = mixer.read()
    assert first is not None and int(first[0, 0]) == 400 + 250
    assert mixer.state.playing and mixer.state.channel == "assistant"
    # The voice is done: the music is back at full level.
    second = mixer.read()
    assert second is not None and int(second[0, 0]) == 1000
    assert mixer.state.channel == "music"
    assert mixer.read() is None and not mixer.state.playing


def test_clear_drops_what_has_not_played() -> None:
    mixer = _mixer()
    channel = mixer.open_input("assistant")
    channel.push(_tone(5, 160 * 10))
    assert channel.pending
    channel.clear()
    assert not channel.pending and mixer.read() is None


def test_writes_are_cut_into_chunks_and_a_tail_is_flushed() -> None:
    mixer = _mixer()
    channel = mixer.open_input("tts")
    channel.push(_tone(7, 250))  # one chunk plus 90 samples
    assert mixer.read() is not None
    channel._last_write -= 1.0  # nothing written for a while
    tail = mixer.read()
    assert tail is not None and tail.shape == (160, 1)
    assert int(tail[89, 0]) == 7 and int(tail[90, 0]) == 0


def test_state_reports_until_when_audio_plays() -> None:
    now = [100.0]
    states: list = []
    mixer = _mixer(clock=lambda: now[0], on_state=states.append, output_latency_s=0.05)
    inp = mixer.open_input("files")
    inp.push(_tone(1, 320))
    mixer.read()
    assert mixer.state.played_until_ts == pytest.approx(100.0 + 0.02 + 0.05)
    assert inp.played_until == mixer.state.played_until_ts
    assert states[-1].playing and states[-1].channel == "files"
    assert states[-1].as_dict() == {"playing": True, "channel": "files", "played_until_ts": pytest.approx(100.07)}


def test_streamer_inputs_are_named_channels() -> None:
    mixer = _mixer()
    key = object()
    mixer.name_input(key, "platform")
    push = mixer.add_input(key)
    push(_tone(3))
    assert [inp.name for inp in mixer.inputs] == ["platform"]
    mixer.read()
    assert mixer.state.channel == "platform"
    mixer.remove_input(key)
    assert mixer.inputs == []


def test_close_keeps_channels_shutdown_drops_them() -> None:
    mixer = _mixer()
    mixer.open_input("a").push(_tone(1))
    mixer.close()  # a playback device swapping its source
    assert mixer.read() is not None
    mixer.open_input("a").push(_tone(1))
    mixer.shutdown()
    assert mixer.read() is None and mixer.eof.is_set()
