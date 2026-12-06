"""在带 funasr 的解释器里执行一次歌词提取任务。

由 plugin.py 以 ``python transcriber.py --job job.json`` 启动，进度写进 job 里指定的
status.json，供插件页面轮询。

两种识别引擎：

- ``paraformer``（默认）：paraformer-zh + fsmn-vad + ct-punc，中文，逐句时间戳，
  速度快；
- ``sensevoice``：SenseVoiceSmall，中/英/日/韩/粤，对带伴奏、噪声的音频更稳，
  时间轴按 VAD 的停顿切分（不是逐字对齐）。

流程：

1. 用 ffmpeg 转 16 kHz 单声道 wav，可选“人声增强”（高通 + 降噪 + 音量归一化）；
2. 按引擎识别，得到 (start_ms, end_ms, text)；
3. 写出 lrc / txt / srt，先写 .tmp 再原子替换。

模型缓存在插件数据目录（由插件通过 MODELSCOPE_CACHE 传入），只下载一次。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- 多语言
#
# 后台进程独立运行，语言由 plugin.py 写进 job.json 的 lang 字段；
# 这里自己带一份三语字典，不依赖插件包里的其他模块。

LANGS = ("zh", "en", "ja")
_LANG = "zh"

_MSG: dict[str, dict[str, str]] = {
    "zh": {
        "stage.init": "初始化",
        "stage.started": "进程已启动",
        "stage.failed": "提取失败",
        "stage.decode": "正在转码为 16 kHz 单声道",
        "stage.decode_enhance": "正在转码为 16 kHz 单声道（含人声增强）",
        "stage.audio_ready": "音频 {seconds:.1f} 秒，准备识别（{device}）",
        "stage.load_paraformer": "加载 Paraformer 模型（{device}，首次运行会下载约 1 GB）",
        "stage.recognise_paraformer": "正在识别（Paraformer）",
        "stage.load_sensevoice": "加载 SenseVoice 模型（{device}，首次运行会下载约 0.3 GB）",
        "stage.recognise_sensevoice": "正在识别（SenseVoice，{segments} 段）",
        "stage.load_vad": "加载 VAD 模型（{device}）",
        "stage.vad_split": "正在按停顿切分音频",
        "stage.collect": "正在整理歌词",
        "stage.done": "完成",
        "err.audio_missing": "音频不存在",
        "err.bad_format": "不支持的音频格式：{suffix}",
        "err.ffmpeg_missing": "没有找到 ffmpeg，无法解码 mp3 / m4a 等格式。把 ffmpeg.exe 放到 XB-SVCB\\tools\\ffmpeg\\bin\\ 下，或先转成 wav 再试。",
        "err.transcode": "音频转码失败：{detail}",
        "err.device_unavailable": "设备选了 {target}，但当前 torch 用不了显卡（torch {torch}）。装对应版本的 torch，或把设备改成“自动/CPU”。",
        "err.device_mismatch": "设备选的是 {target}，但当前 torch 是 {vendor} 版，版本不匹配。",
        "msg.no_speech": "没有识别到语音，可能是纯音乐、伴奏或音量太低。",
    },
    "en": {
        "stage.init": "Initialising",
        "stage.started": "Process started",
        "stage.failed": "Extraction failed",
        "stage.decode": "Converting to 16 kHz mono",
        "stage.decode_enhance": "Converting to 16 kHz mono (with vocal enhancement)",
        "stage.audio_ready": "Audio {seconds:.1f}s, ready to recognise ({device})",
        "stage.load_paraformer": "Loading Paraformer model ({device}; ~1 GB download on first run)",
        "stage.recognise_paraformer": "Recognising (Paraformer)",
        "stage.load_sensevoice": "Loading SenseVoice model ({device}; ~0.3 GB download on first run)",
        "stage.recognise_sensevoice": "Recognising (SenseVoice, {segments} segments)",
        "stage.load_vad": "Loading VAD model ({device})",
        "stage.vad_split": "Splitting audio by pauses",
        "stage.collect": "Assembling lyrics",
        "stage.done": "Done",
        "err.audio_missing": "Audio file not found",
        "err.bad_format": "Unsupported audio format: {suffix}",
        "err.ffmpeg_missing": "ffmpeg not found, so mp3 / m4a cannot be decoded. Put ffmpeg.exe under XB-SVCB\\tools\\ffmpeg\\bin\\, or convert to wav first.",
        "err.transcode": "Audio conversion failed: {detail}",
        "err.device_unavailable": "Device set to {target}, but the current torch cannot use a GPU (torch {torch}). Install the matching torch build, or switch the device to Auto / CPU.",
        "err.device_mismatch": "Device set to {target}, but the current torch is the {vendor} build; versions do not match.",
        "msg.no_speech": "No speech recognised. The audio may be instrumental, or the volume may be too low.",
    },
    "ja": {
        "stage.init": "初期化中",
        "stage.started": "プロセスを開始しました",
        "stage.failed": "抽出に失敗しました",
        "stage.decode": "16 kHz モノラルに変換中",
        "stage.decode_enhance": "16 kHz モノラルに変換中（ボーカル強調あり）",
        "stage.audio_ready": "音声 {seconds:.1f} 秒、認識を開始します（{device}）",
        "stage.load_paraformer": "Paraformer モデルを読み込み中（{device}、初回は約 1 GB をダウンロード）",
        "stage.recognise_paraformer": "認識中（Paraformer）",
        "stage.load_sensevoice": "SenseVoice モデルを読み込み中（{device}、初回は約 0.3 GB をダウンロード）",
        "stage.recognise_sensevoice": "認識中（SenseVoice、{segments} セグメント）",
        "stage.load_vad": "VAD モデルを読み込み中（{device}）",
        "stage.vad_split": "無音区間で音声を分割中",
        "stage.collect": "歌詞を整句中",
        "stage.done": "完了",
        "err.audio_missing": "音声ファイルが見つかりません",
        "err.bad_format": "未対応の音声形式です：{suffix}",
        "err.ffmpeg_missing": "ffmpeg が見つからないため、mp3 / m4a をデコードできません。ffmpeg.exe を XB-SVCB\\tools\\ffmpeg\\bin\\ に置くか、先に wav に変換してください。",
        "err.transcode": "音声の変換に失敗しました：{detail}",
        "err.device_unavailable": "デバイスに {target} を指定しましたが、現在の torch では GPU を利用できません（torch {torch}）。対応する torch をインストールするか、デバイスを「自動／CPU」に変更してください。",
        "err.device_mismatch": "デバイスは {target} ですが、現在の torch は {vendor} 版のため一致しません。",
        "msg.no_speech": "音声を認識できませんでした。インストゥルメンタルの可能性、または音量が小さい可能性があります。",
    },
}


def _set_lang(value: Any) -> str:
    global _LANG
    lang = str(value or "").strip().lower()
    if lang not in LANGS:
        lang = "zh"
    _LANG = lang
    return lang


def _t(key: str, **kw: Any) -> str:
    lang = _LANG if _LANG in LANGS else "zh"
    table = _MSG.get(lang) or _MSG["zh"]
    text = table.get(key) or _MSG["zh"].get(key) or key
    if not kw:
        return text
    try:
        return text.format(**kw)
    except (KeyError, IndexError, ValueError):
        return text


# ---------------------------------------------------------------- 状态文件


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Status:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {}
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                self.data.update(existing)
        except (OSError, ValueError):
            pass
        self.data.update(
            {
                "state": "running",
                "percent": 0,
                "stage": _t("stage.init"),
                "started_at": self.data.get("started_at") or _now(),
            }
        )

    def update(self, **fields: Any) -> None:
        self.data.update(fields)
        self.data["updated_at"] = _now()
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.path)


# ---------------------------------------------------------------- 音频转码

_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff")

# 高通去低频轰隆、afftdn 降噪、loudnorm 把音量拉到 -16 LUFS。
_ENHANCE_FILTER = "highpass=f=60,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"


def _find_ffmpeg() -> str:
    env = os.environ.get("XB_SVCB_FFMPEG", "").strip()
    if env and Path(env).is_file():
        return env

    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    starts = [Path(sys.executable).resolve(), Path(__file__).resolve()]
    for start in starts:
        for parent in list(start.parents)[:5]:
            for candidate in (
                parent / "tools" / "ffmpeg" / "bin" / exe,
                parent / "ffmpeg" / "bin" / exe,
                parent / "bin" / exe,
            ):
                if candidate.is_file():
                    return str(candidate)
    return shutil.which("ffmpeg") or ""


def _to_wav(src: Path, dst: Path, enhance: bool) -> None:
    if src.suffix.lower() not in _AUDIO_EXTS:
        raise RuntimeError(_t("err.bad_format", suffix=src.suffix))

    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        if src.suffix.lower() == ".wav":
            shutil.copy2(src, dst)
            return
        raise RuntimeError(_t("err.ffmpeg_missing"))

    def command(with_filters: bool) -> list[str]:
        parts = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
        ]
        if with_filters:
            parts += ["-af", _ENHANCE_FILTER]
        parts += ["-f", "wav", str(dst)]
        return parts

    completed = subprocess.run(
        command(bool(enhance)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0 and enhance:
        # 某些精简版 ffmpeg 没有 afftdn，退回不做增强。
        completed = subprocess.run(
            command(False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    if completed.returncode != 0 or not dst.is_file():
        detail = (completed.stderr or completed.stdout or "").strip()[-400:]
        raise RuntimeError(_t("err.transcode", detail=detail or ('ffmpeg exit code ' + str(completed.returncode))))


def _wav_duration_ms(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate()
            return int(frames / rate * 1000) if rate else 0
    except (OSError, wave.Error):
        return 0


# ---------------------------------------------------------------- 识别引擎


def _resolve_device(mode: str, status: Status) -> str:
    """auto -> 有显卡就用；cpu 强制 CPU；nvidia/amd 要求对应版本的 torch。"""
    import torch

    mode = (mode or "auto").strip().lower()
    if mode == "cuda":
        mode = "nvidia"
    if mode == "cpu":
        status.update(device="cpu", vendor="")
        return "cpu"

    try:
        available = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - 驱动异常时按不可用处理
        available = False

    torch_version = getattr(torch, "version", None)
    hip = getattr(torch_version, "hip", None) if torch_version else None
    cuda = getattr(torch_version, "cuda", None) if torch_version else None
    vendor = "amd" if hip else ("nvidia" if cuda else "")

    if not available:
        if mode == "auto":
            status.update(device="cpu", vendor="")
            return "cpu"
        target = "NVIDIA（CUDA）" if mode == "nvidia" else "AMD（ROCm）"
        raise RuntimeError(
            _t(
                "err.device_unavailable",
                target=target,
                torch=str(getattr(torch, "__version__", "?")),
            )
        )

    if mode in ("nvidia", "amd") and vendor and vendor != mode:
        target = "NVIDIA" if mode == "nvidia" else "AMD"
        raise RuntimeError(_t("err.device_mismatch", target=target, vendor=vendor))

    name = ""
    try:
        name = str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        name = ""
    status.update(device="cuda", vendor=vendor, device_name=name)
    return "cuda:0"


def _load_paraformer(punctuate: bool, status: Status, device: str) -> Any:
    from funasr import AutoModel

    status.update(percent=8, stage=_t("stage.load_paraformer", device=device))
    kwargs: dict[str, Any] = {
        "model": "paraformer-zh",
        "vad_model": "fsmn-vad",
        "device": device,
        "disable_update": True,
        "disable_pbar": True,
        "log_level": "ERROR",
    }
    if punctuate:
        kwargs["punc_model"] = "ct-punc"
    return AutoModel(**kwargs)


def _generate_paraformer(model: Any, wav: Path, punctuate: bool, status: Status) -> Any:
    status.update(percent=25, stage=_t("stage.recognise_paraformer"))
    options: dict[str, Any] = {
        "input": str(wav),
        "batch_size_s": 300,
        "pred_timestamp": True,
    }
    if punctuate:
        options["sentence_timestamp"] = True

    try:
        return model.generate(**options)
    except TypeError:
        # 旧版 funasr 不认识 pred_timestamp / sentence_timestamp，退回最简调用。
        return model.generate(input=str(wav))


def _load_vad(device: str) -> Any:
    from funasr import AutoModel

    return AutoModel(
        model="fsmn-vad",
        device=device,
        disable_update=True,
        disable_pbar=True,
        log_level="ERROR",
    )


def _vad_segments(model: Any, wav: Path, duration_ms: int) -> list[tuple[int, int]]:
    try:
        result = model.generate(input=str(wav), max_single_segment_time=30000)
    except TypeError:
        result = model.generate(input=str(wav))

    segments: list[tuple[int, int]] = []
    if isinstance(result, list) and result and isinstance(result[0], dict):
        for item in result[0].get("value") or []:
            try:
                start, end = int(item[0]), int(item[1])
            except (TypeError, ValueError, IndexError):
                continue
            if end > start:
                segments.append((max(0, start), end))
    if not segments and duration_ms > 0:
        segments = [(0, duration_ms)]
    return segments


def _load_sensevoice(status: Status, device: str) -> Any:
    from funasr import AutoModel

    status.update(percent=22, stage=_t("stage.load_sensevoice", device=device))
    return AutoModel(
        model="iic/SenseVoiceSmall",
        device=device,
        disable_update=True,
        disable_pbar=True,
        log_level="ERROR",
    )


def _slice_wav(wav: Path, segments: list[tuple[int, int]], folder: Path) -> list[Path]:
    """按毫秒切出小段 wav，SenseVoice 需要一段一段喂。"""
    with wave.open(str(wav), "rb") as handle:
        params = handle.getparams()
        raw = handle.readframes(params.nframes)
    pause = params.framerate or 16000
    width = params.sampwidth or 2

    paths: list[Path] = []
    for index, (start, end) in enumerate(segments):
        begin = max(0, int(start * pause / 1000)) * width
        finish = min(len(raw), int(end * pause / 1000) * width)
        target = folder / f"seg-{index:04d}.wav"
        with wave.open(str(target), "wb") as out:
            out.setnchannels(params.nchannels)
            out.setsampwidth(width)
            out.setframerate(pause)
            out.writeframes(raw[begin:finish])
        paths.append(target)
    return paths


def _clean_tags(text: str) -> str:
    text = re.sub(r"<\|[^|]*\|>", "", text)
    return text.replace("❓", "").strip()


def _sensevoice_texts(model: Any, paths: list[Path], status: Status) -> list[str]:
    postprocess = None
    try:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        postprocess = rich_transcription_postprocess
    except Exception:  # noqa: BLE001 - 后处理只是锦上添花，缺了也能跑
        postprocess = None

    status.update(percent=30, stage=_t("stage.recognise_sensevoice", segments=len(paths)))
    result = model.generate(
        input=[str(path) for path in paths],
        language="auto",
        use_itn=True,
    )
    texts: list[str] = []
    for item in result or []:
        raw = str((item or {}).get("text") or "") if isinstance(item, dict) else ""
        try:
            text = postprocess(raw) if postprocess else raw
        except Exception:  # noqa: BLE001 - 后处理失败不该毁掉结果
            text = raw
        texts.append(_clean_tags(text))
    if len(texts) < len(paths):
        texts += [""] * (len(paths) - len(texts))
    return texts


_SPLIT_RE = re.compile(r"[^，。？！、,.;!?；：:]+[，。？！、,.;!?；：:]?")


def _split_segment(start: int, end: int, text: str) -> list[tuple[int, int, str]]:
    """VAD 一段里可能有多句：按标点切开，时间按字数比例摊。"""
    text = text.strip()
    if not text:
        return []
    parts = [part.strip() for part in _SPLIT_RE.findall(text) if part.strip()]
    if len(parts) <= 1:
        return [(start, end, text)]

    total = sum(len(part) for part in parts) or 1
    cursor = start
    segments: list[tuple[int, int, str]] = []
    for index, part in enumerate(parts):
        if index == len(parts) - 1:
            stop = end
        else:
            stop = cursor + max(1, int((end - start) * len(part) / total))
        segments.append((cursor, min(stop, end), part))
        cursor = stop
    return segments


# ---------------------------------------------------------------- 结果整理


def _as_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "".join(str(item) for item in value).strip()
    return str(value or "").strip()


def _segments(result: Any, duration_ms: int) -> list[tuple[int, int, str]]:
    if not isinstance(result, list) or not result:
        return []
    first = result[0]
    if not isinstance(first, dict):
        return []

    segments: list[tuple[int, int, str]] = []
    for item in first.get("sentence_info") or []:
        if not isinstance(item, dict):
            continue
        text = _as_text(item.get("text") or item.get("sentence"))
        if not text:
            continue
        start = int(item.get("start") or 0)
        end = int(item.get("end") or start)
        segments.append((max(0, start), max(start, end), text))
    if segments:
        return segments

    text = _as_text(first.get("text"))
    if not text:
        return []

    stamps = first.get("timestamp") or []
    chars = [char for char in text if not char.isspace()]
    if stamps and len(stamps) == len(chars):
        return _group_chars(chars, stamps)
    return [(0, max(duration_ms, 0), text)]


def _group_chars(chars: list[str], stamps: list[Any], limit: int = 24) -> list[tuple[int, int, str]]:
    """没有逐句时间戳时，按标点和长度把逐字结果切成行。"""
    segments: list[tuple[int, int, str]] = []
    buffer = ""
    start = 0
    end = 0
    for char, stamp in zip(chars, stamps):
        if not buffer:
            start = int(stamp[0]) if stamp else 0
        buffer += char
        end = int(stamp[1]) if stamp else end
        if len(buffer) >= limit or char in "，。？！、,.?!":
            segments.append((start, end, buffer))
            buffer = ""
    if buffer:
        segments.append((start, end, buffer))
    return segments


# ---------------------------------------------------------------- 输出


def _lrc_stamp(ms: int) -> str:
    ms = max(0, int(ms))
    minutes, remainder = divmod(ms, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f"[{minutes:02d}:{seconds:02d}.{millis // 10:02d}]"


def _srt_stamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours, remainder = divmod(ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)


def _write_outputs(
    folder: Path, stem: str, formats: list[str], segments: list[tuple[int, int, str]]
) -> list[str]:
    written: list[str] = []
    lines = [text for _, _, text in segments]

    if "txt" in formats:
        target = folder / f"{stem}.txt"
        _write_text(target, "\n".join(lines) + ("\n" if lines else ""))
        written.append(str(target))

    if "lrc" in formats:
        target = folder / f"{stem}.lrc"
        body = "\n".join(f"{_lrc_stamp(start)}{text}" for start, _, text in segments)
        _write_text(target, body + ("\n" if body else ""))
        written.append(str(target))

    if "srt" in formats:
        target = folder / f"{stem}.srt"
        blocks = []
        for index, (start, end, text) in enumerate(segments, start=1):
            blocks.append(f"{index}\n{_srt_stamp(start)} --> {_srt_stamp(end)}\n{text}\n")
        _write_text(target, "\n".join(blocks))
        written.append(str(target))

    return written


# ---------------------------------------------------------------- 主流程


def _recognise_paraformer(
    job: dict[str, Any], wav: Path, status: Status, device: str
) -> list[tuple[int, int, str]]:
    punctuate = bool(job.get("punctuate", True))
    model = _load_paraformer(punctuate, status, device)
    result = _generate_paraformer(model, wav, punctuate, status)
    return _segments(result, _wav_duration_ms(wav))


def _recognise_sensevoice(
    wav: Path, duration: int, status: Status, device: str
) -> list[tuple[int, int, str]]:
    status.update(percent=12, stage=_t("stage.load_vad", device=device))
    vad = _load_vad(device)
    status.update(percent=18, stage=_t("stage.vad_split"))
    bounds = _vad_segments(vad, wav, duration)

    model = _load_sensevoice(status, device)
    work_dir = status.path.parent
    pieces = _slice_wav(wav, bounds, work_dir)
    try:
        texts = _sensevoice_texts(model, pieces, status)
    finally:
        for piece in pieces:
            try:
                piece.unlink()
            except OSError:
                pass

    segments: list[tuple[int, int, str]] = []
    for (start, end), text in zip(bounds, texts):
        segments.extend(_split_segment(start, end, text))
    return segments


def run(job: dict[str, Any], status: Status) -> int:
    audio = Path(str(job.get("audio") or ""))
    if not audio.is_file():
        status.update(state="error", stage=_t("err.audio_missing"), message=str(audio), percent=0)
        return 2

    output_dir = Path(str(job.get("output_dir") or audio.parent))
    output_dir.mkdir(parents=True, exist_ok=True)

    formats = [str(item) for item in (job.get("formats") or ["lrc", "txt"])]
    engine = str(job.get("model") or "paraformer").strip().lower()
    enhance = bool(job.get("enhance", True))

    work_dir = status.path.parent
    wav = work_dir / "input16k.wav"

    status.update(percent=4, stage=_t("stage.decode_enhance" if enhance else "stage.decode"))
    _to_wav(audio, wav, enhance)
    duration = _wav_duration_ms(wav)
    device = _resolve_device(str(job.get("device") or "auto"), status)
    status.update(percent=12, stage=_t("stage.audio_ready", seconds=duration / 1000, device=device), model=engine)

    if engine == "sensevoice":
        segments = _recognise_sensevoice(wav, duration, status, device)
    else:
        segments = _recognise_paraformer(job, wav, status, device)

    status.update(percent=90, stage=_t("stage.collect"))
    outputs = _write_outputs(output_dir, audio.stem, formats, segments)

    preview = "\n".join(text for _, _, text in segments[:3])
    message = ""
    if not segments:
        message = _t("msg.no_speech")

    status.update(
        percent=100,
        state="done",
        stage=_t("stage.done"),
        finished_at=_now(),
        lines=len(segments),
        outputs=outputs,
        preview=preview,
        duration_ms=duration,
        model=engine,
        message=message,
    )

    try:
        wav.unlink()
    except OSError:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="XB-SVCB lyrics extraction (FunASR)")
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)

    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    _set_lang(job.get("lang"))
    status = Status(Path(job["status_path"]))

    status.update(pid=os.getpid(), state="running", percent=1, stage=_t("stage.started"))
    try:
        return run(job, status)
    except Exception as exc:  # noqa: BLE001 - 必须把失败写回状态文件
        traceback.print_exc()
        status.update(
            state="error",
            stage=_t("stage.failed"),
            message=f"{type(exc).__name__}: {exc}",
            finished_at=_now(),
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
