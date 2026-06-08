from __future__ import annotations

import argparse
import json
import math
import sys
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


SILENCE_WARNING_DBFS = -80.0
MONITOR_INTERVAL_S = 0.25
ACQUISITION_CHUNK_S = 1.0
PLOT_MAX_POINTS = 6000


@dataclass
class AcquisitionConfig:
    duration: float
    segment_duration: float
    sample_rate: int
    channels: int
    output_dir: str
    gain: float
    highpass_hz: float
    simulate: bool
    input_device: int | str | None
    list_devices: bool
    backend: str
    monitor: bool


@dataclass
class FilterState:
    sos: np.ndarray | None
    zi: np.ndarray | None


class SignalMetrics:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.sample_count = 0
        self.sum_squares = 0.0
        self.peak = 0.0
        self.zero_crossings = 0
        self.last_sign: bool | None = None

    def update(self, audio: np.ndarray) -> None:
        if len(audio) == 0:
            return

        audio64 = audio.astype(np.float64, copy=False)
        self.sum_squares += float(np.sum(np.square(audio64)))
        self.peak = max(self.peak, float(np.max(np.abs(audio64))))

        signs = np.signbit(audio)
        if self.last_sign is not None:
            self.zero_crossings += int(signs[0] != self.last_sign)
        self.zero_crossings += int(np.count_nonzero(signs[1:] != signs[:-1]))
        self.last_sign = bool(signs[-1])
        self.sample_count += len(audio)

    def to_dict(self) -> dict[str, float]:
        if self.sample_count == 0:
            rms = 0.0
            dbfs = float("-inf")
            zero_cross_rate = 0.0
        else:
            rms = math.sqrt(self.sum_squares / self.sample_count)
            dbfs = float(20 * math.log10(rms)) if rms > 0 else float("-inf")
            zero_cross_rate = self.zero_crossings / self.sample_count

        crest_factor = self.peak / rms if rms > 0 else 0.0
        return {
            "duration_s": round(self.sample_count / self.sample_rate, 3),
            "rms": round(rms, 6),
            "peak": round(self.peak, 6),
            "dbfs": round(dbfs, 2),
            "crest_factor": round(crest_factor, 3),
            "zero_cross_rate": round(zero_cross_rate, 6),
        }


class WaveformEnvelope:
    def __init__(self, total_samples: int, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.bucket_size = max(1, math.ceil(total_samples / PLOT_MAX_POINTS))
        self.bucket_count = max(1, math.ceil(total_samples / self.bucket_size))
        self.minimums = np.full(self.bucket_count, np.inf, dtype=np.float32)
        self.maximums = np.full(self.bucket_count, -np.inf, dtype=np.float32)
        self.next_sample = 0

    def update(self, audio: np.ndarray) -> None:
        offset = 0
        audio_length = len(audio)

        while offset < audio_length:
            absolute_sample = self.next_sample + offset
            bucket_index = min(absolute_sample // self.bucket_size, self.bucket_count - 1)
            bucket_end = min((bucket_index + 1) * self.bucket_size, self.next_sample + audio_length)
            segment_length = bucket_end - absolute_sample
            segment = audio[offset : offset + segment_length]

            self.minimums[bucket_index] = min(self.minimums[bucket_index], float(np.min(segment)))
            self.maximums[bucket_index] = max(self.maximums[bucket_index], float(np.max(segment)))
            offset += segment_length

        self.next_sample += audio_length

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = np.isfinite(self.minimums)
        bucket_indexes = np.nonzero(valid)[0]
        times = (bucket_indexes * self.bucket_size + self.bucket_size / 2) / self.sample_rate
        return times, self.minimums[valid], self.maximums[valid]


def acquire_audio(config: AcquisitionConfig) -> np.ndarray:
    if config.simulate:
        print("Modo simulado ativo: nenhum microfone sera capturado.")
        return generate_simulated_audio(config)

    backend = resolve_backend(config.backend)
    if backend == "soundcard":
        return acquire_audio_soundcard(config)

    return acquire_audio_sounddevice(config)


def iter_audio_blocks(config: AcquisitionConfig):
    if config.simulate:
        print("Modo simulado ativo: nenhum microfone sera capturado.")
        yield from iter_simulated_blocks(config)
        return

    backend = resolve_backend(config.backend)
    if backend == "soundcard":
        yield from iter_soundcard_blocks(config)
    else:
        yield from iter_sounddevice_blocks(config)


def iter_sounddevice_blocks(config: AcquisitionConfig):
    sd = load_sounddevice()
    total_samples = seconds_to_samples(config.duration, config.sample_rate)
    chunk_samples = seconds_to_samples(ACQUISITION_CHUNK_S, config.sample_rate)
    device = parse_device_identifier(config.input_device)
    remaining = total_samples

    if device is None:
        print("Usando dispositivo de entrada padrao.")
    else:
        print(f"Usando dispositivo de entrada: {device}")
    print("Gravando audio ambiente...")

    with sd.InputStream(
        samplerate=config.sample_rate,
        channels=config.channels,
        dtype="float32",
        device=device,
    ) as stream:
        while remaining > 0:
            frame_count = min(chunk_samples, remaining)
            block, overflowed = stream.read(frame_count)
            if overflowed:
                print("Aviso: houve estouro no buffer de entrada.")
            remaining -= frame_count
            yield np.asarray(block, dtype=np.float32)


def iter_soundcard_blocks(config: AcquisitionConfig):
    sc = load_soundcard()
    total_samples = seconds_to_samples(config.duration, config.sample_rate)
    chunk_samples = seconds_to_samples(ACQUISITION_CHUNK_S, config.sample_rate)
    microphone = select_soundcard_microphone(sc, config.input_device)
    remaining = total_samples

    print(f"Usando backend PulseAudio/soundcard: {microphone.name}")
    print("Gravando audio ambiente...")
    with microphone.recorder(
        samplerate=config.sample_rate,
        channels=config.channels,
    ) as recorder:
        while remaining > 0:
            frame_count = min(chunk_samples, remaining)
            block = recorder.record(numframes=frame_count)
            remaining -= frame_count
            yield np.asarray(block, dtype=np.float32)


def iter_simulated_blocks(config: AcquisitionConfig):
    total_samples = seconds_to_samples(config.duration, config.sample_rate)
    chunk_samples = seconds_to_samples(ACQUISITION_CHUNK_S, config.sample_rate)
    rng = np.random.default_rng(7)
    generated = 0

    while generated < total_samples:
        frame_count = min(chunk_samples, total_samples - generated)
        audio = 0.05 * rng.normal(size=frame_count)
        yield audio.astype(np.float32).reshape(-1, 1)
        generated += frame_count


def monitor_audio(config: AcquisitionConfig) -> None:
    if config.simulate:
        raise RuntimeError("O medidor nao usa --simular. Remova essa opcao para testar o microfone.")

    backend = resolve_backend(config.backend)
    if backend == "soundcard":
        levels = monitor_audio_soundcard(config)
    else:
        levels = monitor_audio_sounddevice(config)

    if not levels or max(levels) < SILENCE_WARNING_DBFS:
        print(
            "Aviso: sinal praticamente mudo. Confira permissao de microfone no "
            "Windows e o dispositivo de entrada padrao."
        )


def monitor_audio_sounddevice(config: AcquisitionConfig) -> list[float]:
    sd = load_sounddevice()
    device = parse_device_identifier(config.input_device)
    frame_count = seconds_to_samples(MONITOR_INTERVAL_S, config.sample_rate)
    total_blocks = max(1, math.ceil(config.duration / MONITOR_INTERVAL_S))
    levels = []

    print("Monitorando nivel do microfone...")
    for _ in range(total_blocks):
        block = sd.rec(
            frame_count,
            samplerate=config.sample_rate,
            channels=config.channels,
            dtype="float32",
            device=device,
        )
        sd.wait()
        levels.append(print_level(block))
    return levels


def monitor_audio_soundcard(config: AcquisitionConfig) -> list[float]:
    sc = load_soundcard()
    microphone = select_soundcard_microphone(sc, config.input_device)
    frame_count = seconds_to_samples(MONITOR_INTERVAL_S, config.sample_rate)
    total_blocks = max(1, math.ceil(config.duration / MONITOR_INTERVAL_S))
    levels = []

    print(f"Monitorando nivel do microfone: {microphone.name}")
    with microphone.recorder(
        samplerate=config.sample_rate,
        channels=config.channels,
    ) as recorder:
        for _ in range(total_blocks):
            block = recorder.record(numframes=frame_count)
            levels.append(print_level(block))
    return levels


def print_level(audio: np.ndarray) -> float:
    mono_audio = to_mono(np.asarray(audio, dtype=np.float32))
    dbfs = calculate_dbfs(mono_audio)
    peak = float(np.max(np.abs(mono_audio))) if len(mono_audio) else 0.0
    filled = int(np.clip((dbfs + 90.0) / 60.0, 0.0, 1.0) * 30)
    bar = "#" * filled + "." * (30 - filled)
    print(f"{dbfs:7.2f} dBFS | pico {peak:.5f} | {bar}", flush=True)
    return dbfs


def acquire_audio_sounddevice(config: AcquisitionConfig) -> np.ndarray:
    sd = load_sounddevice()

    sample_count = seconds_to_samples(config.duration, config.sample_rate)
    device = parse_device_identifier(config.input_device)
    if device is None:
        print("Usando dispositivo de entrada padrao.")
    else:
        print(f"Usando dispositivo de entrada: {device}")
    print("Gravando audio ambiente...")
    recording = sd.rec(
        sample_count,
        samplerate=config.sample_rate,
        channels=config.channels,
        dtype="float32",
        device=device,
    )
    sd.wait()
    return np.asarray(recording, dtype=np.float32)


def acquire_audio_soundcard(config: AcquisitionConfig) -> np.ndarray:
    sc = load_soundcard()
    sample_count = seconds_to_samples(config.duration, config.sample_rate)
    microphone = select_soundcard_microphone(sc, config.input_device)

    print(f"Usando backend PulseAudio/soundcard: {microphone.name}")
    print("Gravando audio ambiente...")
    recording = microphone.record(
        numframes=sample_count,
        samplerate=config.sample_rate,
        channels=config.channels,
    )
    return np.asarray(recording, dtype=np.float32)


def generate_simulated_audio(config: AcquisitionConfig) -> np.ndarray:
    sample_count = seconds_to_samples(config.duration, config.sample_rate)
    rng = np.random.default_rng(7)
    noise = rng.normal(size=sample_count)

    sos = signal.butter(
        2,
        [120, min(5000, config.sample_rate / 2 - 1)],
        btype="bandpass",
        fs=config.sample_rate,
        output="sos",
    )
    ambient_noise = 0.06 * signal.sosfilt(sos, noise)
    bursts = np.zeros(sample_count)

    for start_s in (0.6, 1.7, 2.8):
        start = int(start_s * config.sample_rate)
        if start >= sample_count:
            break
        length = min(int(0.08 * config.sample_rate), sample_count - start)
        envelope = signal.windows.hann(length)
        bursts[start : start + length] += 0.22 * envelope * rng.normal(size=length)

    audio = ambient_noise + bursts
    return audio.astype(np.float32).reshape(-1, 1)


def load_sounddevice():
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "A biblioteca sounddevice nao esta instalada. "
            "Instale com 'pip install -r requirements.txt' ou use --simular."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "A biblioteca nativa PortAudio nao foi encontrada. "
            "No WSL/Debian, instale com 'sudo apt install libportaudio2'."
        ) from exc
    return sd


def load_soundcard():
    added_placeholder_arg = False
    if len(sys.argv) < 2:
        sys.argv.append("run")
        added_placeholder_arg = True

    try:
        import soundcard as sc
    except ImportError as exc:
        raise RuntimeError(
            "A biblioteca soundcard nao esta instalada. "
            "Instale com 'pip install -r requirements.txt'."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "Nao foi possivel conectar ao PulseAudio. "
            "No WSL, confira se o WSLg esta ativo e se /mnt/wslg/PulseServer existe."
        ) from exc
    finally:
        if added_placeholder_arg:
            sys.argv.pop()

    return sc


def resolve_backend(selected_backend: str) -> str:
    if selected_backend != "auto":
        return selected_backend

    try:
        if get_sounddevice_input_devices():
            return "sounddevice"
    except RuntimeError:
        pass

    try:
        sc = load_soundcard()
        if sc.all_microphones(include_loopback=False):
            return "soundcard"
    except RuntimeError:
        pass

    return "sounddevice"


def parse_device_identifier(device: int | str | None) -> int | str | None:
    if device is None:
        return None
    if isinstance(device, int):
        return device

    normalized = device.strip()
    if normalized.lstrip("-").isdigit():
        return int(normalized)
    return normalized


def get_sounddevice_input_devices() -> list[tuple[int, dict]]:
    sd = load_sounddevice()
    devices = sd.query_devices()
    return [
        (index, device)
        for index, device in enumerate(devices)
        if int(device["max_input_channels"]) > 0
    ]


def select_soundcard_microphone(sc, device: int | str | None):
    microphones = sc.all_microphones(include_loopback=False)
    parsed_device = parse_device_identifier(device)

    if not microphones:
        raise RuntimeError(
            "Nenhum microfone PulseAudio foi encontrado no WSL. "
            "Confira a permissao de microfone no Windows ou rode pelo Python do Windows."
        )

    if parsed_device is None:
        return sc.default_microphone()

    if isinstance(parsed_device, int):
        if parsed_device < 0 or parsed_device >= len(microphones):
            raise RuntimeError(
                f"Dispositivo PulseAudio {parsed_device} invalido. "
                "Use --listar-dispositivos para ver os indices."
            )
        return microphones[parsed_device]

    for microphone in microphones:
        if parsed_device.lower() in microphone.name.lower():
            return microphone

    raise RuntimeError(
        f"Microfone PulseAudio '{parsed_device}' nao encontrado. "
        "Use --listar-dispositivos para ver os nomes."
    )


def list_input_devices(config: AcquisitionConfig) -> None:
    found_any = False

    if config.backend in ("auto", "sounddevice"):
        try:
            sd = load_sounddevice()
            default_input = sd.default.device[0]
            devices = get_sounddevice_input_devices()
            if devices:
                found_any = True
                print("PortAudio/sounddevice:")
            for index, device in devices:
                marker = " [padrao]" if index == default_input else ""
                sample_rate = float(device["default_samplerate"])
                print(
                    f"{index}: {device['name']} | canais: "
                    f"{int(device['max_input_channels'])} | "
                    f"taxa padrao: {sample_rate:.0f} Hz{marker}"
                )
        except RuntimeError as exc:
            if config.backend == "sounddevice":
                raise
            print(f"PortAudio/sounddevice indisponivel: {exc}")

    if config.backend in ("auto", "soundcard"):
        try:
            sc = load_soundcard()
            microphones = sc.all_microphones(include_loopback=False)
            if microphones:
                found_any = True
                print("PulseAudio/soundcard:")
            for index, microphone in enumerate(microphones):
                print(f"{index}: {microphone.name}")
        except RuntimeError as exc:
            if config.backend == "soundcard":
                raise
            print(f"PulseAudio/soundcard indisponivel: {exc}")

    if not found_any:
        print("Nenhum dispositivo de entrada foi encontrado.")
        print(
            "No WSL, verifique a permissao de microfone do Windows ou "
            "execute o projeto pelo Python do Windows."
        )


def condition_signal(audio: np.ndarray, config: AcquisitionConfig) -> np.ndarray:
    mono_audio = to_mono(audio)
    gained_audio = mono_audio * config.gain

    if 0 < config.highpass_hz < config.sample_rate / 2:
        sos = signal.butter(
            4,
            config.highpass_hz,
            btype="highpass",
            fs=config.sample_rate,
            output="sos",
        )
        gained_audio = signal.sosfilt(sos, gained_audio)

    return np.clip(gained_audio, -1.0, 1.0).astype(np.float32)


def create_filter_state(config: AcquisitionConfig) -> FilterState:
    if 0 < config.highpass_hz < config.sample_rate / 2:
        sos = signal.butter(
            4,
            config.highpass_hz,
            btype="highpass",
            fs=config.sample_rate,
            output="sos",
        )
        zi = np.zeros((sos.shape[0], 2), dtype=np.float32)
        return FilterState(sos=sos, zi=zi)

    return FilterState(sos=None, zi=None)


def condition_signal_block(
    audio: np.ndarray,
    config: AcquisitionConfig,
    filter_state: FilterState,
) -> np.ndarray:
    mono_audio = to_mono(audio)
    conditioned_audio = mono_audio * config.gain

    if filter_state.sos is not None and filter_state.zi is not None:
        conditioned_audio, filter_state.zi = signal.sosfilt(
            filter_state.sos,
            conditioned_audio,
            zi=filter_state.zi,
        )

    return np.clip(conditioned_audio, -1.0, 1.0).astype(np.float32)


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32)
    return audio.mean(axis=1).astype(np.float32)


def save_wav(audio: np.ndarray, sample_rate: int, wav_path: Path) -> None:
    int_audio = (np.clip(audio, -1.0, 1.0) * np.iinfo(np.int16).max).astype(np.int16)
    wavfile.write(wav_path, sample_rate, int_audio)


def open_wav_writer(wav_path: Path, sample_rate: int):
    wav_writer = wave.open(str(wav_path), "wb")
    wav_writer.setnchannels(1)
    wav_writer.setsampwidth(2)
    wav_writer.setframerate(sample_rate)
    return wav_writer


def write_wav_frames(wav_writer, audio: np.ndarray) -> None:
    int_audio = (np.clip(audio, -1.0, 1.0) * np.iinfo(np.int16).max).astype(np.int16)
    wav_writer.writeframes(int_audio.tobytes())


def analyze_signal(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    dbfs = calculate_dbfs(audio)
    crest_factor = float(peak / rms) if rms > 0 else 0.0
    zero_crossings = np.where(np.diff(np.signbit(audio)))[0]
    zero_cross_rate = float(len(zero_crossings) / len(audio)) if len(audio) else 0.0

    return {
        "duration_s": round(len(audio) / sample_rate, 3),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "dbfs": round(dbfs, 2),
        "crest_factor": round(crest_factor, 3),
        "zero_cross_rate": round(zero_cross_rate, 6),
    }


def calculate_dbfs(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(audio))))
    return float(20 * math.log10(rms)) if rms > 0 else float("-inf")


def save_analysis_plot(audio: np.ndarray, sample_rate: int, image_path: Path) -> None:
    time = np.arange(len(audio)) / sample_rate

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)

    ax.plot(time, audio, linewidth=0.8)
    ax.set_title("Forma de onda")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    fig.savefig(image_path, dpi=140)
    plt.close(fig)


def save_waveform_plot(envelope: WaveformEnvelope, image_path: Path, title: str) -> None:
    times, minimums, maximums = envelope.as_arrays()

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    if len(times) > 0:
        ax.fill_between(times, minimums, maximums, alpha=0.35)
        ax.plot(times, (minimums + maximums) / 2, linewidth=0.7)

    ax.set_title(title)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    fig.savefig(image_path, dpi=140)
    plt.close(fig)


def run_segmented_acquisition(config: AcquisitionConfig, run_dir: Path) -> dict:
    total_samples = seconds_to_samples(config.duration, config.sample_rate)
    segment_samples = seconds_to_samples(config.segment_duration, config.sample_rate)
    if segment_samples <= 0:
        raise RuntimeError("A duracao do segmento deve ser maior que zero.")

    filter_state = create_filter_state(config)
    segments = []
    segment_index = 1
    samples_in_segment = 0
    segment_start_sample = 0
    segment_metrics = SignalMetrics(config.sample_rate)
    segment_envelope = WaveformEnvelope(min(segment_samples, total_samples), config.sample_rate)
    overall_metrics = SignalMetrics(config.sample_rate)
    wav_path = run_dir / f"audio_{segment_index:03d}.wav"
    image_path = run_dir / f"analise_{segment_index:03d}.png"
    wav_writer = open_wav_writer(wav_path, config.sample_rate)

    print(
        f"Captura total: {format_seconds(config.duration)} | "
        f"segmentos de {format_seconds(config.segment_duration)}"
    )

    interrupted = False

    try:
        for raw_block in iter_audio_blocks(config):
            conditioned_block = condition_signal_block(raw_block, config, filter_state)
            offset = 0

            while offset < len(conditioned_block):
                remaining_in_segment = segment_samples - samples_in_segment
                piece = conditioned_block[offset : offset + remaining_in_segment]

                write_wav_frames(wav_writer, piece)
                segment_metrics.update(piece)
                segment_envelope.update(piece)
                overall_metrics.update(piece)

                samples_in_segment += len(piece)
                offset += len(piece)

                if samples_in_segment >= segment_samples and overall_metrics.sample_count < total_samples:
                    wav_writer.close()
                    segment = finalize_segment(
                        config,
                        segment_index,
                        segment_start_sample,
                        segment_metrics,
                        segment_envelope,
                        wav_path,
                        image_path,
                    )
                    segments.append(segment)
                    print_segment_status(segment_index, wav_path, segment["metrics"]["dbfs"])

                    segment_index += 1
                    segment_start_sample = overall_metrics.sample_count
                    samples_in_segment = 0
                    remaining_total = total_samples - overall_metrics.sample_count
                    next_segment_samples = min(segment_samples, remaining_total)
                    segment_metrics = SignalMetrics(config.sample_rate)
                    segment_envelope = WaveformEnvelope(next_segment_samples, config.sample_rate)
                    wav_path = run_dir / f"audio_{segment_index:03d}.wav"
                    image_path = run_dir / f"analise_{segment_index:03d}.png"
                    wav_writer = open_wav_writer(wav_path, config.sample_rate)
    except KeyboardInterrupt:
        interrupted = True
        print("\nCaptura interrompida. Finalizando o segmento parcial...")
    finally:
        wav_writer.close()

    if samples_in_segment > 0:
        segment = finalize_segment(
            config,
            segment_index,
            segment_start_sample,
            segment_metrics,
            segment_envelope,
            wav_path,
            image_path,
        )
        segments.append(segment)
        print_segment_status(segment_index, wav_path, segment["metrics"]["dbfs"])

    return {
        "total": overall_metrics.to_dict(),
        "segment_count": len(segments),
        "interrupted": interrupted,
        "segments": segments,
    }


def finalize_segment(
    config: AcquisitionConfig,
    segment_index: int,
    start_sample: int,
    metrics: SignalMetrics,
    envelope: WaveformEnvelope,
    wav_path: Path,
    image_path: Path,
) -> dict:
    save_waveform_plot(
        envelope,
        image_path,
        f"Forma de onda - segmento {segment_index:03d}",
    )

    end_sample = start_sample + metrics.sample_count
    metrics_data = metrics.to_dict()
    return {
        "index": segment_index,
        "start_s": round(start_sample / config.sample_rate, 3),
        "end_s": round(end_sample / config.sample_rate, 3),
        "silent": metrics_data["dbfs"] < SILENCE_WARNING_DBFS,
        "metrics": metrics_data,
        "files": {
            "wav": str(wav_path),
            "analysis_image": str(image_path),
        },
    }


def print_segment_status(segment_index: int, wav_path: Path, dbfs: float) -> None:
    print(f"Segmento {segment_index:03d} salvo: {wav_path} | RMS {dbfs} dBFS")
    if dbfs < SILENCE_WARNING_DBFS:
        print(
            "Aviso: este segmento esta praticamente mudo. "
            "Confira a entrada de microfone antes de continuar uma captura longa."
        )


def format_seconds(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:g} h"
    if seconds >= 60:
        return f"{seconds / 60:g} min"
    return f"{seconds:g} s"


def seconds_to_samples(seconds: float, sample_rate: int) -> int:
    return max(1, int(round(seconds * sample_rate)))


def build_run_dir(output_dir: Path) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_dir / f"aquisicao_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, run_dir / "metadados.json"


def save_metadata(
    metadata_path: Path,
    config: AcquisitionConfig,
    acquisition_result: dict,
) -> None:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(config),
        "metrics": acquisition_result["total"],
        "segment_count": acquisition_result["segment_count"],
        "interrupted": acquisition_result["interrupted"],
        "segments": acquisition_result["segments"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def parse_args() -> AcquisitionConfig:
    parser = argparse.ArgumentParser(
        description="Sistema basico de aquisicao acustica ambiental."
    )
    parser.add_argument(
        "--duracao",
        type=float,
        default=3600.0,
        help="Duracao total em segundos. Padrao: 3600 (1 hora).",
    )
    parser.add_argument(
        "--horas",
        type=float,
        default=None,
        help="Duracao total em horas. Exemplo: --horas 8 gera 16 audios de 30 minutos.",
    )
    parser.add_argument(
        "--segmento-minutos",
        type=float,
        default=30.0,
        help="Duracao de cada arquivo WAV em minutos. Padrao: 30.",
    )
    parser.add_argument("--taxa", type=int, default=44100, help="Taxa de amostragem.")
    parser.add_argument("--canais", type=int, default=1, help="Quantidade de canais.")
    parser.add_argument("--saida", default="dados", help="Diretorio de saida.")
    parser.add_argument("--ganho", type=float, default=1.0, help="Ganho digital.")
    parser.add_argument(
        "--passa-altas",
        type=float,
        default=20.0,
        help="Frequencia do filtro passa-altas em Hz. Use 0 para desativar.",
    )
    parser.add_argument(
        "--simular",
        action="store_true",
        help="Gera ruido sintetico para testar sem microfone.",
    )
    parser.add_argument(
        "--dispositivo",
        default=None,
        help="Indice ou nome do dispositivo de entrada. Use --listar-dispositivos.",
    )
    parser.add_argument(
        "--listar-dispositivos",
        action="store_true",
        help="Lista microfones/entradas disponiveis e encerra.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "sounddevice", "soundcard"),
        default="auto",
        help="Backend de audio. No WSL, use auto ou soundcard.",
    )
    parser.add_argument(
        "--monitorar",
        action="store_true",
        help="Mostra o nivel do microfone em tempo real e nao salva arquivos.",
    )
    args = parser.parse_args()
    duration = args.horas * 3600 if args.horas is not None else args.duracao
    segment_duration = args.segmento_minutos * 60

    if duration <= 0:
        parser.error("--duracao/--horas deve ser maior que zero.")
    if segment_duration <= 0:
        parser.error("--segmento-minutos deve ser maior que zero.")
    if args.taxa <= 0:
        parser.error("--taxa deve ser maior que zero.")
    if args.canais <= 0:
        parser.error("--canais deve ser maior que zero.")
    if args.ganho <= 0:
        parser.error("--ganho deve ser maior que zero.")

    return AcquisitionConfig(
        duration=duration,
        segment_duration=segment_duration,
        sample_rate=args.taxa,
        channels=args.canais,
        output_dir=args.saida,
        gain=args.ganho,
        highpass_hz=args.passa_altas,
        simulate=args.simular,
        input_device=args.dispositivo,
        list_devices=args.listar_dispositivos,
        backend=args.backend,
        monitor=args.monitorar,
    )


def main() -> None:
    config = parse_args()
    if config.list_devices:
        list_input_devices(config)
        return
    if config.monitor:
        monitor_audio(config)
        return

    output_dir = Path(config.output_dir)
    run_dir, metadata_path = build_run_dir(output_dir)

    acquisition_result = run_segmented_acquisition(config, run_dir)
    save_metadata(metadata_path, config, acquisition_result)

    print("Aquisicao finalizada.")
    print(f"Pasta: {run_dir}")
    print(f"Metadados: {metadata_path}")
    print(f"Audios gerados: {acquisition_result['segment_count']}")
    print(f"Nivel RMS total: {acquisition_result['total']['dbfs']} dBFS")
    if acquisition_result["interrupted"]:
        print("Captura encerrada antes da duracao total configurada.")
    if acquisition_result["total"]["dbfs"] < SILENCE_WARNING_DBFS:
        print(
            "Aviso: o sinal gravado esta praticamente mudo. "
            "Confira a permissao de microfone no Windows e o dispositivo padrao."
        )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        sys.exit(1)
