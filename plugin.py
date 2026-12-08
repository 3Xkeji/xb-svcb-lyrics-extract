"""从音频里提取歌词 · XB-SVCB 插件后端。

宿主 Worker 只提供标准库，`import funasr` / `import torch` 都会失败；所以真正的
识别交给一个独立进程：插件负责找到带 funasr 的解释器（默认是 XB-SVCB 自带的
``.venv-seedvc``），用它在后台运行同目录的 ``transcriber.py``，再通过数据目录里的
``status.json`` 汇报进度。

识别结果写在音频旁边：

- ``<歌名>.lrc``：带逐句时间轴，可直接拖进播放器或编辑器；
- ``<歌名>.txt``：纯歌词；
- ``<歌名>.srt``：字幕格式。

模型用 FunASR 的 paraformer-zh + fsmn-vad + ct-punc，首次运行会从 ModelScope
下载（约 1 GB），之后缓存在插件数据目录里，不再重复下载。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from xb_svcb_plugin import Plugin, PluginContext

PLUGIN_ID = "com.xbsvcb.lyrics-extract"
plugin = Plugin(PLUGIN_ID)

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff")
FORMAT_MAP = {
    "lrc+txt": ("lrc", "txt"),
    "lrc": ("lrc",),
    "txt": ("txt",),
    "srt": ("srt",),
    "all": ("lrc", "txt", "srt"),
}

_JOB_ID = re.compile(r"^\d{8}-\d{6}$")

# --------------------------------------------------------------------- 多语言

LANGS = ("zh", "en", "ja")


def _lang(values: dict[str, Any], ctx: PluginContext) -> str:
    """values.lang → ctx.config["lang"] → "zh"。"""
    lang = str((values or {}).get("lang") or "").strip().lower()
    if lang not in LANGS:
        lang = str(ctx.config.get("lang") or "zh").strip().lower()
    if lang not in LANGS:
        lang = "zh"
    ctx.config["lang"] = lang
    return lang


_MSG: dict[str, dict[str, str]] = {
    "zh": {
        # ---- ui：插件 / 页面 ----
        "plugin.name": "歌词提取",
        "plugin.description": "用 FunASR 从歌曲 / 人声音频里识别歌词，可选 Paraformer（带时间轴）或 SenseVoice（更准、多语言），输出 LRC、TXT 与 SRT；支持 NVIDIA / AMD 显卡加速。用法：①填音频 ②选模型、格式和设备 ③环境自检 ④开始提取。",
        "page.title": "歌词提取",
        "page.description": "用法：①填音频文件 ②选识别模型（Paraformer 时间轴准 / SenseVoice 更准）和计算设备（CPU / N 卡 / A 卡）③选输出格式 ④点环境自检 ⑤点开始提取 ⑥点查看进度。LRC / TXT / SRT 会写在音频旁边；首次运行会下载模型。",
        # ---- ui：字段 ----
        "field.audio.label": "音频文件",
        "field.audio.help": "支持 wav / mp3 / flac / m4a / aac / ogg / opus / wma；mp3 / m4a 依赖自带的 ffmpeg",
        "field.formats.label": "输出格式",
        "option.formats.lrc+txt.label": "LRC + TXT（推荐）",
        "option.formats.lrc.label": "只要 LRC（带时间轴）",
        "option.formats.txt.label": "只要 TXT（纯歌词）",
        "option.formats.srt.label": "只要 SRT（字幕）",
        "option.formats.all.label": "全部（LRC + TXT + SRT）",
        "field.model.label": "识别模型",
        "field.model.help": "识别总觉得错字多就换 SenseVoice；它按停顿给时间轴，不是逐字对齐",
        "option.model.paraformer.label": "Paraformer（中文，逐句时间轴，快）",
        "option.model.sensevoice.label": "SenseVoice（更准，中英日韩粤，按停顿分句）",
        "field.enhance.label": "人声增强（降噪 + 音量归一化）",
        "field.enhance.help": "带伴奏、噪声的音频建议打开；纯人声或录音很干净时可以关掉对比一下",
        "field.device.label": "计算设备",
        "field.device.help": "GPU 需要解释器里的 torch 是对应版本（CUDA 版或 ROCm 版）；现在装的是 +cpu 版会自动退回 CPU，点“环境自检”能看到情况",
        "option.device.auto.label": "自动（有显卡就用 GPU）",
        "option.device.cpu.label": "CPU",
        "option.device.nvidia.label": "NVIDIA 显卡（CUDA）",
        "option.device.amd.label": "AMD 显卡（ROCm）",
        "field.output_dir.label": "输出目录（可选）",
        "field.output_dir.placeholder": "留空 = 写在音频旁边",
        "field.output_dir.help": "目录不存在会自动创建",
        "field.punctuate.label": "自动断句（标点模型）",
        "field.punctuate.help": "只对 Paraformer 生效：一行一句、带标点；SenseVoice 自带标点，不读这个开关",
        "field.interpreter.label": "Python 解释器（可选）",
        "field.interpreter.placeholder": "留空自动检测",
        "field.interpreter.help": "必须能 import funasr 和 torch，默认用 G:\\XB-SVCB\\.venv-seedvc\\Scripts\\python.exe",
        "field.job_id.label": "任务 ID（可选）",
        "field.job_id.placeholder": "留空查看最近一次任务",
        "field.job_id.help": "格式如 20261205-140000",
        # ---- ui：动作 ----
        "action.probe.label": "环境自检",
        "action.start.label": "开始提取",
        "action.status.label": "查看进度",
        "action.cancel.label": "取消任务",
        # ---- ui：页面固定文案 ----
        "ui.strings.run": "运行",
        "ui.strings.busy": "处理中…",
        "ui.strings.result": "结果",
        "ui.strings.empty": "暂无输出。",
        "ui.strings.clear": "清空",
        "ui.strings.preview": "预览模式：宿主动作已禁用。",
        "ui.strings.loading": "加载中…",
        "ui.strings.loadFailed": "加载界面文案失败。",
        "ui.strings.offline": "XB-SVCB API 离线。",
        # ---- 任务状态 ----
        "state.queued": "排队中",
        "state.running": "运行中",
        "state.done": "已完成",
        "state.error": "失败",
        "state.cancelled": "已取消",
        # ---- 消息：环境探测 ----
        "probe.gpu": "显卡：NVIDIA {status}",
        "probe.gpu_found": "已检测到（nvidia-smi 可用）",
        "probe.gpu_missing": "没有检测到（nvidia-smi 不可用）",
        "probe.ok": "✅ {path}",
        "probe.detail": "    Python {python} / torch {torch} / funasr {funasr}",
        "probe.cuda_ok": "    ✅ torch 是 CUDA 版：设备选“NVIDIA GPU”会用显卡。",
        "probe.rocm_ok": "    ✅ torch 是 ROCm 版：设备选“AMD GPU”会用显卡。",
        "probe.cpu_only": "    ⚠ torch 是 CPU 版（{build}）：目前只能用 CPU。",
        "probe.nvidia_hint": "       N 卡：给这个解释器装 CUDA 版 torch（pip install torch --index-url https://download.pytorch.org/whl/cu121）",
        "probe.amd_hint": "       A 卡：装 ROCm 版 torch（pip install torch --index-url https://download.pytorch.org/whl/rocm6.2）",
        "probe.saved": "已保存为默认解释器。",
        "probe.fail": "❌ {path}\n    {error}",
        "probe.none": "没有找到带 funasr 的候选解释器。请填写 .venv-seedvc\\Scripts\\python.exe。",
        "probe.all_failed": "以上解释器都不可用（需要能 import funasr 和 torch）。",
        "probe.missing_file": "文件不存在",
        "probe.timeout": "探测超时（>{timeout:.0f}s）",
        "probe.spawn_failed": "无法启动：{exc}",
        "probe.exit_code": "退出码 {code}",
        "probe.no_output": "没有输出",
        "probe.bad_json": "输出不是 JSON",
        "probe.missing_pkgs": "缺少 {names}（这个解释器里没装）",
        # ---- 消息：挑选解释器 ----
        "pick.detail_vendor": "- {path}: torch 是 {vendor} 版，不是目标显卡版本",
        "pick.detail_fail": "- {path}: {error}",
        "pick.no_funasr": "没有找到带 funasr 的解释器",
        "pick.target_nvidia": "NVIDIA（CUDA）",
        "pick.target_amd": "AMD（ROCm）",
        "pick.vendor_missing": "没有找到带 {target} 版 torch 的解释器。要么给现有解释器装对应版本 torch，要么在“Python 解释器”里填一个装好的 python.exe，或者把设备改成“自动/CPU”。\n{detail}",
        "pick.none": "没有找到能用的识别环境（需要 funasr + torch）。XB-SVCB 自带的 G:\\XB-SVCB\\.venv-seedvc\\Scripts\\python.exe 一般就够用；也可以在“Python 解释器”里手动填一个装过 funasr 的 python.exe。\n{detail}",
        "vendor.unknown": "未知",
        # ---- 消息：开始提取 ----
        "start.audio_required": "请先填写音频文件路径，例如 G:\\music\\song.mp3。",
        "start.audio_missing": "音频文件不存在：{path}",
        "start.bad_format": "不支持的音频格式：{ext}（支持 {exts}）",
        "start.bad_output": "不支持的输出格式：{key}",
        "start.bad_model": "不支持的识别模型：{engine}",
        "start.bad_device": "不支持的计算设备：{device}",
        "start.busy": "任务 {job} 仍在运行，请等它结束或先取消。",
        "start.no_nvidia": "没有检测到 NVIDIA 显卡（找不到 nvidia-smi）。把“计算设备”改成“自动”或“CPU”。",
        "start.cuda_mismatch": "设备选了 NVIDIA GPU，但这个解释器里不是 CUDA 版 torch（{build}）。给它装 CUDA 版 torch，或把设备改成“自动/CPU”。",
        "start.rocm_mismatch": "设备选了 AMD 显卡，但这个解释器的 torch 不是 ROCm 版（{build}）。装 ROCm 版 torch（pip install torch --index-url https://download.pytorch.org/whl/rocm6.2），或把设备改成“自动/CPU”。",
        "start.transcriber_missing": "插件包缺少 transcriber.py，请重新安装插件。",
        "start.launch_failed": "无法启动识别进程：{exc}",
        "start.stage_queued": "已排队",
        "start.stage_running": "后台进程已启动",
        "start.done": "已开始提取歌词：{job}",
        "start.audio_line": "音频：{name}",
        "start.output_line": "输出：{path}",
        "start.formats_line": "格式：{formats}",
        "start.model_device_line": "模型：{model}，设备：{device}，人声增强：{enhance}",
        "start.interpreter_line": "解释器：{path}",
        "start.enhance_on": "开",
        "start.enhance_off": "关",
        "start.model_sensevoice": "SenseVoice（更准）",
        "start.model_paraformer": "Paraformer（快速）",
        "start.device_auto": "自动（有显卡就用 GPU）",
        "start.device_cpu": "CPU",
        "start.device_nvidia": "NVIDIA GPU（CUDA）",
        "start.device_amd": "AMD GPU（ROCm）",
        "start.note": "首次运行会下载识别模型（Paraformer 约 1 GB，SenseVoice 约 0.3 GB），之后走缓存。识别在独立进程中运行，关闭页面不会中断；点“查看进度”查询。",
        # ---- 消息：查看进度 ----
        "status.no_job": "还没有提取任务。填写音频路径后点“开始提取”。",
        "status.not_found": "找不到任务 {job}。",
        "status.no_status": "任务 {job} 还没有写入状态。",
        "status.header": "任务 {job}",
        "status.state_line": "状态：{state}  {percent}%",
        "status.stage_line": "阶段：{stage}",
        "status.model_line": "模型：{model}",
        "status.device_line": "设备：{device}",
        "status.device_name": "（{name}）",
        "status.dead": "⚠ 后台进程已不在运行，任务可能被系统或宿主终止；可以重新点“开始提取”。",
        "status.starting": "… 进程正在启动（首次加载 funasr + torch 需要十几秒）",
        "status.lines": "歌词行数：{n}",
        "status.outputs": "输出文件：",
        "status.preview": "预览：",
        "status.log": "日志（末尾）：",
        "status.job_format": "任务号格式不对：{text}（应形如 20261205-131500）",
        # ---- 消息：取消任务 ----
        "cancel.no_job": "没有可取消的任务。",
        "cancel.not_found": "找不到任务 {job}。",
        "cancel.finished": "任务 {job} 已经结束（{state}）。",
        "cancel.dead": "任务 {job} 的进程已不在运行，已标记为已取消。",
        "cancel.kill_failed": "结束进程失败：{exc}",
        "cancel.still_running": "结束进程失败（PID {pid} 仍在运行）{detail}",
        "cancel.stage": "已取消",
        "cancel.msg_dead": "进程已自行退出，标记为已取消。",
        "cancel.msg_user": "用户手动取消；已生成到一半的文件可以删掉重跑。",
        "cancel.done": "已结束任务 {job}（PID {pid}），状态标记为已取消。",
    },
    "en": {
        # ---- ui: plugin / page ----
        "plugin.name": "Lyrics Extraction",
        "plugin.description": "Use FunASR to recognize lyrics from songs / vocal audio, with either Paraformer (with timestamps) or SenseVoice (more accurate, multilingual), and export LRC, TXT, and SRT; supports NVIDIA / AMD GPU acceleration. How to use: ① enter the audio ② choose the model, formats, and device ③ check the environment ④ start extraction.",
        "page.title": "Lyrics Extraction",
        "page.description": "How to use: ① pick an audio file ② choose the recognition model (Paraformer gives accurate timestamps / SenseVoice is more accurate) and compute device (CPU / NVIDIA / AMD) ③ choose output formats ④ click “Check environment” ⑤ click “Start extraction” ⑥ click “View progress”. LRC / TXT / SRT are written next to the audio file; the first run downloads models.",
        # ---- ui: fields ----
        "field.audio.label": "Audio file",
        "field.audio.help": "Supports wav / mp3 / flac / m4a / aac / ogg / opus / wma; mp3 / m4a rely on the bundled ffmpeg",
        "field.formats.label": "Output formats",
        "option.formats.lrc+txt.label": "LRC + TXT (recommended)",
        "option.formats.lrc.label": "LRC only (with timestamps)",
        "option.formats.txt.label": "TXT only (plain lyrics)",
        "option.formats.srt.label": "SRT only (subtitles)",
        "option.formats.all.label": "All (LRC + TXT + SRT)",
        "field.model.label": "Recognition model",
        "field.model.help": "If the transcription has too many wrong words, switch to SenseVoice; it timestamps by pauses rather than word alignment",
        "option.model.paraformer.label": "Paraformer (Chinese, per-sentence timestamps, fast)",
        "option.model.sensevoice.label": "SenseVoice (more accurate, Chinese/English/Japanese/Korean/Cantonese, split by pauses)",
        "field.enhance.label": "Vocal enhancement (denoise + loudness normalization)",
        "field.enhance.help": "Recommended for audio with backing tracks or noise; turn it off to compare on clean vocals or recordings",
        "field.device.label": "Compute device",
        "field.device.help": "GPU requires the matching torch build in the interpreter (CUDA or ROCm); a +cpu build automatically falls back to CPU — click “Check environment” to see the details",
        "option.device.auto.label": "Auto (use GPU if available)",
        "option.device.cpu.label": "CPU",
        "option.device.nvidia.label": "NVIDIA GPU (CUDA)",
        "option.device.amd.label": "AMD GPU (ROCm)",
        "field.output_dir.label": "Output folder (optional)",
        "field.output_dir.placeholder": "Empty = write next to the audio file",
        "field.output_dir.help": "The folder is created automatically if it does not exist",
        "field.punctuate.label": "Auto punctuation (punctuation model)",
        "field.punctuate.help": "Only affects Paraformer: one line per sentence with punctuation; SenseVoice has its own punctuation and ignores this switch",
        "field.interpreter.label": "Python interpreter (optional)",
        "field.interpreter.placeholder": "Empty = auto-detect",
        "field.interpreter.help": "Must be able to import funasr and torch; defaults to G:\\XB-SVCB\\.venv-seedvc\\Scripts\\python.exe",
        "field.job_id.label": "Job ID (optional)",
        "field.job_id.placeholder": "Empty = show the latest job",
        "field.job_id.help": "Format: 20261205-140000",
        # ---- ui: actions ----
        "action.probe.label": "Check environment",
        "action.start.label": "Start extraction",
        "action.status.label": "View progress",
        "action.cancel.label": "Cancel job",
        # ---- ui: page strings ----
        "ui.strings.run": "Run",
        "ui.strings.busy": "Working…",
        "ui.strings.result": "Result",
        "ui.strings.empty": "No output yet.",
        "ui.strings.clear": "Clear",
        "ui.strings.preview": "Preview mode: host actions are disabled.",
        "ui.strings.loading": "Loading…",
        "ui.strings.loadFailed": "Failed to load UI strings.",
        "ui.strings.offline": "XB-SVCB API is offline.",
        # ---- job states ----
        "state.queued": "Queued",
        "state.running": "Running",
        "state.done": "Done",
        "state.error": "Failed",
        "state.cancelled": "Cancelled",
        # ---- messages: environment probe ----
        "probe.gpu": "GPU: NVIDIA {status}",
        "probe.gpu_found": "detected (nvidia-smi available)",
        "probe.gpu_missing": "not detected (nvidia-smi unavailable)",
        "probe.ok": "✅ {path}",
        "probe.detail": "    Python {python} / torch {torch} / funasr {funasr}",
        "probe.cuda_ok": "    ✅ torch is a CUDA build: choosing “NVIDIA GPU” as the device will use the GPU.",
        "probe.rocm_ok": "    ✅ torch is a ROCm build: choosing “AMD GPU” as the device will use the GPU.",
        "probe.cpu_only": "    ⚠ torch is a CPU build ({build}): only CPU can be used for now.",
        "probe.nvidia_hint": "       NVIDIA: install the CUDA build of torch into this interpreter (pip install torch --index-url https://download.pytorch.org/whl/cu121)",
        "probe.amd_hint": "       AMD: install the ROCm build of torch (pip install torch --index-url https://download.pytorch.org/whl/rocm6.2)",
        "probe.saved": "Saved as the default interpreter.",
        "probe.fail": "❌ {path}\n    {error}",
        "probe.none": "No candidate interpreter with funasr was found. Please enter .venv-seedvc\\Scripts\\python.exe.",
        "probe.all_failed": "None of the interpreters above are usable (funasr and torch must be importable).",
        "probe.missing_file": "file not found",
        "probe.timeout": "probe timed out (>{timeout:.0f}s)",
        "probe.spawn_failed": "failed to start: {exc}",
        "probe.exit_code": "exit code {code}",
        "probe.no_output": "no output",
        "probe.bad_json": "output is not JSON",
        "probe.missing_pkgs": "missing {names} (not installed in this interpreter)",
        # ---- messages: interpreter selection ----
        "pick.detail_vendor": "- {path}: torch is a {vendor} build, not the target GPU build",
        "pick.detail_fail": "- {path}: {error}",
        "pick.no_funasr": "no interpreter with funasr was found",
        "pick.target_nvidia": "NVIDIA (CUDA)",
        "pick.target_amd": "AMD (ROCm)",
        "pick.vendor_missing": "No interpreter with a {target} torch build was found. Either install the matching torch build into an existing interpreter, enter a ready python.exe in “Python interpreter”, or set the device to “Auto/CPU”.\n{detail}",
        "pick.none": "No usable recognition environment was found (funasr + torch are required). The G:\\XB-SVCB\\.venv-seedvc\\Scripts\\python.exe bundled with XB-SVCB is usually enough; you can also enter a python.exe with funasr installed in “Python interpreter”.\n{detail}",
        "vendor.unknown": "unknown",
        # ---- messages: start ----
        "start.audio_required": "Enter the audio file path first, e.g. G:\\music\\song.mp3.",
        "start.audio_missing": "Audio file not found: {path}",
        "start.bad_format": "Unsupported audio format: {ext} (supported: {exts})",
        "start.bad_output": "Unsupported output format: {key}",
        "start.bad_model": "Unsupported recognition model: {engine}",
        "start.bad_device": "Unsupported compute device: {device}",
        "start.busy": "Job {job} is still running. Wait for it to finish or cancel it first.",
        "start.no_nvidia": "No NVIDIA GPU detected (nvidia-smi not found). Change “Compute device” to “Auto” or “CPU”.",
        "start.cuda_mismatch": "The device is set to NVIDIA GPU, but torch in this interpreter is not a CUDA build ({build}). Install a CUDA build of torch, or change the device to “Auto/CPU”.",
        "start.rocm_mismatch": "The device is set to AMD GPU, but torch in this interpreter is not a ROCm build ({build}). Install a ROCm build of torch (pip install torch --index-url https://download.pytorch.org/whl/rocm6.2), or change the device to “Auto/CPU”.",
        "start.transcriber_missing": "The plugin package is missing transcriber.py; please reinstall the plugin.",
        "start.launch_failed": "Failed to start the recognition process: {exc}",
        "start.stage_queued": "Queued",
        "start.stage_running": "Background process started",
        "start.done": "Lyrics extraction started: {job}",
        "start.audio_line": "Audio: {name}",
        "start.output_line": "Output: {path}",
        "start.formats_line": "Formats: {formats}",
        "start.model_device_line": "Model: {model}, device: {device}, vocal enhancement: {enhance}",
        "start.interpreter_line": "Interpreter: {path}",
        "start.enhance_on": "on",
        "start.enhance_off": "off",
        "start.model_sensevoice": "SenseVoice (more accurate)",
        "start.model_paraformer": "Paraformer (fast)",
        "start.device_auto": "Auto (use GPU if available)",
        "start.device_cpu": "CPU",
        "start.device_nvidia": "NVIDIA GPU (CUDA)",
        "start.device_amd": "AMD GPU (ROCm)",
        "start.note": "The first run downloads the recognition models (Paraformer about 1 GB, SenseVoice about 0.3 GB); later runs use the cache. Recognition runs in a separate process, so closing the page will not stop it; click “View progress” to check.",
        # ---- messages: status ----
        "status.no_job": "No extraction job yet. Enter the audio path and click “Start extraction”.",
        "status.not_found": "Job {job} not found.",
        "status.no_status": "Job {job} has not written any status yet.",
        "status.header": "Job {job}",
        "status.state_line": "Status: {state}  {percent}%",
        "status.stage_line": "Stage: {stage}",
        "status.model_line": "Model: {model}",
        "status.device_line": "Device: {device}",
        "status.device_name": " ({name})",
        "status.dead": "⚠ The background process is no longer running; the job may have been terminated by the system or host. You can click “Start extraction” again.",
        "status.starting": "… The process is starting (the first load of funasr + torch takes a dozen seconds or so)",
        "status.lines": "Lyric lines: {n}",
        "status.outputs": "Output files:",
        "status.preview": "Preview:",
        "status.log": "Log (tail):",
        "status.job_format": "Invalid job ID format: {text} (expected like 20261205-131500)",
        # ---- messages: cancel ----
        "cancel.no_job": "There is no job to cancel.",
        "cancel.not_found": "Job {job} not found.",
        "cancel.finished": "Job {job} has already finished ({state}).",
        "cancel.dead": "The process for job {job} is no longer running; it has been marked as cancelled.",
        "cancel.kill_failed": "Failed to terminate the process: {exc}",
        "cancel.still_running": "Failed to terminate the process (PID {pid} is still running){detail}",
        "cancel.stage": "Cancelled",
        "cancel.msg_dead": "The process had already exited on its own; marked as cancelled.",
        "cancel.msg_user": "Cancelled manually; partially generated files can be deleted and regenerated.",
        "cancel.done": "Job {job} terminated (PID {pid}); marked as cancelled.",
    },
    "ja": {
        # ---- ui: プラグイン / ページ ----
        "plugin.name": "歌詞抽出",
        "plugin.description": "FunASR で曲やボーカル音声から歌詞を認識します。Paraformer（タイムスタンプ付き）または SenseVoice（より高精度・多言語）を選べ、LRC・TXT・SRT を出力。NVIDIA / AMD の GPU 高速化にも対応。使い方：① 音声を入力 ② モデル・形式・デバイスを選択 ③ 環境チェック ④ 抽出を開始。",
        "page.title": "歌詞抽出",
        "page.description": "使い方：① 音声ファイルを指定 ② 認識モデル（Paraformer はタイムスタンプが正確 / SenseVoice はより高精度）と計算デバイス（CPU / NVIDIA / AMD）を選択 ③ 出力形式を選択 ④「環境チェック」をクリック ⑤「抽出を開始」をクリック ⑥「進捗を表示」をクリック。LRC / TXT / SRT は音声ファイルの隣に保存されます。初回実行時はモデルをダウンロードします。",
        # ---- ui: フィールド ----
        "field.audio.label": "音声ファイル",
        "field.audio.help": "wav / mp3 / flac / m4a / aac / ogg / opus / wma に対応。mp3 / m4a は同梱の ffmpeg が必要です",
        "field.formats.label": "出力形式",
        "option.formats.lrc+txt.label": "LRC + TXT（おすすめ）",
        "option.formats.lrc.label": "LRC のみ（タイムスタンプ付き）",
        "option.formats.txt.label": "TXT のみ（歌詞のみ）",
        "option.formats.srt.label": "SRT のみ（字幕）",
        "option.formats.all.label": "すべて（LRC + TXT + SRT）",
        "field.model.label": "認識モデル",
        "field.model.help": "誤字が多いと感じたら SenseVoice に切り替えてください。単語単位ではなく区切りでタイムスタンプを付けます",
        "option.model.paraformer.label": "Paraformer（中国語、文ごとのタイムスタンプ、高速）",
        "option.model.sensevoice.label": "SenseVoice（より高精度、中英日韓粤、区切りで文分割）",
        "field.enhance.label": "ボーカル強化（ノイズ除去＋音量正規化）",
        "field.enhance.help": "伴奏やノイズのある音声ではオンをおすすめします。クリーンなボーカルや録音ではオフにして比較できます",
        "field.device.label": "計算デバイス",
        "field.device.help": "GPU を使うにはインタプリタの torch が対応ビルド（CUDA 版または ROCm 版）である必要があります。+cpu 版の場合は自動で CPU に戻ります。「環境チェック」で確認できます",
        "option.device.auto.label": "自動（GPU があれば使用）",
        "option.device.cpu.label": "CPU",
        "option.device.nvidia.label": "NVIDIA GPU（CUDA）",
        "option.device.amd.label": "AMD GPU（ROCm）",
        "field.output_dir.label": "出力フォルダー（任意）",
        "field.output_dir.placeholder": "空欄 = 音声ファイルの隣に保存",
        "field.output_dir.help": "存在しない場合は自動作成されます",
        "field.punctuate.label": "自動句読点（句読点モデル）",
        "field.punctuate.help": "Paraformer のみ有効：1 行 1 文で句読点付き。SenseVoice は独自の句読点を使うためこのスイッチは無視されます",
        "field.interpreter.label": "Python インタープリター（任意）",
        "field.interpreter.placeholder": "空欄 = 自動検出",
        "field.interpreter.help": "funasr と torch を import できる必要があります。既定では G:\\XB-SVCB\\.venv-seedvc\\Scripts\\python.exe を使用",
        "field.job_id.label": "ジョブ ID（任意）",
        "field.job_id.placeholder": "空欄 = 最新のジョブを表示",
        "field.job_id.help": "形式：20261205-140000",
        # ---- ui: アクション ----
        "action.probe.label": "環境チェック",
        "action.start.label": "抽出を開始",
        "action.status.label": "進捗を表示",
        "action.cancel.label": "ジョブをキャンセル",
        # ---- ui: ページ固定文言 ----
        "ui.strings.run": "実行",
        "ui.strings.busy": "処理中…",
        "ui.strings.result": "結果",
        "ui.strings.empty": "出力はまだありません。",
        "ui.strings.clear": "クリア",
        "ui.strings.preview": "プレビューモード：ホストのアクションは無効です。",
        "ui.strings.loading": "読み込み中…",
        "ui.strings.loadFailed": "画面テキストの読み込みに失敗しました。",
        "ui.strings.offline": "XB-SVCB API はオフラインです。",
        # ---- ジョブ状態 ----
        "state.queued": "待機中",
        "state.running": "実行中",
        "state.done": "完了",
        "state.error": "失敗",
        "state.cancelled": "キャンセル済み",
        # ---- メッセージ：環境チェック ----
        "probe.gpu": "GPU：NVIDIA {status}",
        "probe.gpu_found": "検出済み（nvidia-smi 利用可能）",
        "probe.gpu_missing": "未検出（nvidia-smi 利用不可）",
        "probe.ok": "✅ {path}",
        "probe.detail": "    Python {python} / torch {torch} / funasr {funasr}",
        "probe.cuda_ok": "    ✅ torch は CUDA 版です。デバイスで「NVIDIA GPU」を選ぶと GPU を使用します。",
        "probe.rocm_ok": "    ✅ torch は ROCm 版です。デバイスで「AMD GPU」を選ぶと GPU を使用します。",
        "probe.cpu_only": "    ⚠ torch は CPU 版（{build}）です。現在は CPU のみ使用できます。",
        "probe.nvidia_hint": "       NVIDIA：このインタプリタに CUDA 版 torch をインストール（pip install torch --index-url https://download.pytorch.org/whl/cu121）",
        "probe.amd_hint": "       AMD：ROCm 版 torch をインストール（pip install torch --index-url https://download.pytorch.org/whl/rocm6.2）",
        "probe.saved": "既定のインタープリタとして保存しました。",
        "probe.fail": "❌ {path}\n    {error}",
        "probe.none": "funasr 入りの候補インタープリタが見つかりません。.venv-seedvc\\Scripts\\python.exe を入力してください。",
        "probe.all_failed": "上記のインタープリタはすべて使用できません（funasr と torch を import できる必要があります）。",
        "probe.missing_file": "ファイルが存在しません",
        "probe.timeout": "プローブがタイムアウトしました（>{timeout:.0f}s）",
        "probe.spawn_failed": "起動できません：{exc}",
        "probe.exit_code": "終了コード {code}",
        "probe.no_output": "出力がありません",
        "probe.bad_json": "出力が JSON ではありません",
        "probe.missing_pkgs": "{names} がありません（このインタープリタにはインストールされていません）",
        # ---- メッセージ：インタープリタ選択 ----
        "pick.detail_vendor": "- {path}: torch は {vendor} 版で、対象 GPU のビルドではありません",
        "pick.detail_fail": "- {path}: {error}",
        "pick.no_funasr": "funasr 入りのインタープリタが見つかりません",
        "pick.target_nvidia": "NVIDIA（CUDA）",
        "pick.target_amd": "AMD（ROCm）",
        "pick.vendor_missing": "{target} 版 torch のインタープリタが見つかりません。既存のインタープリタに対応版の torch をインストールするか、「Python インタープリター」に用意済みの python.exe を入力するか、デバイスを「自動/CPU」に変更してください。\n{detail}",
        "pick.none": "使用可能な認識環境が見つかりません（funasr + torch が必要です）。XB-SVCB 同梱の G:\\XB-SVCB\\.venv-seedvc\\Scripts\\python.exe で通常は足ります。「Python インタープリター」に funasr 入りの python.exe を手動で入力することもできます。\n{detail}",
        "vendor.unknown": "不明",
        # ---- メッセージ：抽出開始 ----
        "start.audio_required": "先に音声ファイルのパスを入力してください（例：G:\\music\\song.mp3）。",
        "start.audio_missing": "音声ファイルが存在しません：{path}",
        "start.bad_format": "未対応の音声形式です：{ext}（対応：{exts}）",
        "start.bad_output": "未対応の出力形式です：{key}",
        "start.bad_model": "未対応の認識モデルです：{engine}",
        "start.bad_device": "未対応の計算デバイスです：{device}",
        "start.busy": "ジョブ {job} はまだ実行中です。終了を待つか、先にキャンセルしてください。",
        "start.no_nvidia": "NVIDIA GPU が検出されません（nvidia-smi が見つかりません）。「計算デバイス」を「自動」または「CPU」に変更してください。",
        "start.cuda_mismatch": "デバイスが NVIDIA GPU に設定されていますが、このインタープリタの torch は CUDA 版ではありません（{build}）。CUDA 版 torch をインストールするか、デバイスを「自動/CPU」に変更してください。",
        "start.rocm_mismatch": "デバイスが AMD GPU に設定されていますが、このインタープリタの torch は ROCm 版ではありません（{build}）。ROCm 版 torch をインストールするか（pip install torch --index-url https://download.pytorch.org/whl/rocm6.2）、デバイスを「自動/CPU」に変更してください。",
        "start.transcriber_missing": "プラグインに transcriber.py がありません。プラグインを再インストールしてください。",
        "start.launch_failed": "認識プロセスを起動できません：{exc}",
        "start.stage_queued": "待機中",
        "start.stage_running": "バックグラウンドプロセスを起動しました",
        "start.done": "歌詞の抽出を開始しました：{job}",
        "start.audio_line": "音声：{name}",
        "start.output_line": "出力：{path}",
        "start.formats_line": "形式：{formats}",
        "start.model_device_line": "モデル：{model}、デバイス：{device}、ボーカル強化：{enhance}",
        "start.interpreter_line": "インタープリタ：{path}",
        "start.enhance_on": "オン",
        "start.enhance_off": "オフ",
        "start.model_sensevoice": "SenseVoice（高精度）",
        "start.model_paraformer": "Paraformer（高速）",
        "start.device_auto": "自動（GPU があれば使用）",
        "start.device_cpu": "CPU",
        "start.device_nvidia": "NVIDIA GPU（CUDA）",
        "start.device_amd": "AMD GPU（ROCm）",
        "start.note": "初回実行時は認識モデルをダウンロードします（Paraformer 約 1 GB、SenseVoice 約 0.3 GB）。次回以降はキャッシュを使います。認識は別プロセスで実行されるため、ページを閉じても中断されません。「進捗を表示」で確認できます。",
        # ---- メッセージ：進捗表示 ----
        "status.no_job": "まだ抽出ジョブがありません。音声パスを入力して「抽出を開始」をクリックしてください。",
        "status.not_found": "ジョブ {job} が見つかりません。",
        "status.no_status": "ジョブ {job} はまだステータスを書き込んでいません。",
        "status.header": "ジョブ {job}",
        "status.state_line": "状態：{state}  {percent}%",
        "status.stage_line": "段階：{stage}",
        "status.model_line": "モデル：{model}",
        "status.device_line": "デバイス：{device}",
        "status.device_name": "（{name}）",
        "status.dead": "⚠ バックグラウンドプロセスは実行されていません。システムまたはホストによって終了された可能性があります。「抽出を開始」を再度クリックできます。",
        "status.starting": "… プロセスを起動中です（初回の funasr + torch 読み込みには十数秒かかります）",
        "status.lines": "歌詞の行数：{n}",
        "status.outputs": "出力ファイル：",
        "status.preview": "プレビュー：",
        "status.log": "ログ（末尾）：",
        "status.job_format": "ジョブ ID の形式が正しくありません：{text}（例：20261205-131500）",
        # ---- メッセージ：キャンセル ----
        "cancel.no_job": "キャンセルできるジョブがありません。",
        "cancel.not_found": "ジョブ {job} が見つかりません。",
        "cancel.finished": "ジョブ {job} はすでに終了しています（{state}）。",
        "cancel.dead": "ジョブ {job} のプロセスは実行されていません。キャンセル済みとして記録しました。",
        "cancel.kill_failed": "プロセスの終了に失敗しました：{exc}",
        "cancel.still_running": "プロセスの終了に失敗しました（PID {pid} がまだ実行中です）{detail}",
        "cancel.stage": "キャンセル済み",
        "cancel.msg_dead": "プロセスはすでに終了していたため、キャンセル済みとして記録しました。",
        "cancel.msg_user": "手動でキャンセルしました。生成途中のファイルは削除して再実行できます。",
        "cancel.done": "ジョブ {job}（PID {pid}）を終了し、キャンセル済みとして記録しました。",
    },
}


def _t(lang: str, key: str, **kw: Any) -> str:
    table = _MSG.get(lang) or _MSG["zh"]
    text = table.get(key) or _MSG["zh"].get(key) or key
    return text.format(**kw) if kw else text


def _state_label(lang: str, state: str) -> str:
    return _MSG.get(lang, {}).get(f"state.{state}") or state


def _vendor_label(lang: str, vendor: str) -> str:
    return {"nvidia": "CUDA", "amd": "ROCm", "cpu": "CPU"}.get(vendor) or _t(
        lang, "vendor.unknown"
    )


# --------------------------------------------------------------------- ui 文案

# 字段顺序 = 清单 pages[0].fields 的顺序；label/help/placeholder 由 _MSG 提供。
_FIELDS: list[dict[str, Any]] = [
    {"id": "audio", "type": "text", "default": "", "placeholder": "G:\\music\\song.mp3", "browse": "file"},
    {
        "id": "formats",
        "type": "select",
        "default": "lrc+txt",
        "options": ["lrc+txt", "lrc", "txt", "srt", "all"],
    },
    {
        "id": "model",
        "type": "select",
        "default": "paraformer",
        "options": ["paraformer", "sensevoice"],
    },
    {"id": "enhance", "type": "switch", "default": True},
    {
        "id": "device",
        "type": "select",
        "default": "auto",
        "options": ["auto", "cpu", "nvidia", "amd"],
    },
    {
        "id": "output_dir",
        "type": "text",
        "default": "",
        "placeholder_key": "field.output_dir.placeholder",
        "browse": "dir",
    },
    {"id": "punctuate", "type": "switch", "default": True},
    {
        "id": "interpreter",
        "type": "text",
        "default": "",
        "placeholder_key": "field.interpreter.placeholder",
        "browse": "file",
    },
    {
        "id": "job_id",
        "type": "text",
        "default": "",
        "placeholder_key": "field.job_id.placeholder",
    },
]

_ACTION_IDS = ("probe", "start", "status", "cancel")

# ---------------------------------------------------- 实时/浏览/复制 文案扩展

_MSG_EXTRA: dict[str, dict[str, str]] = {
    "zh": {
        "ui.credits": "创作者：3X科技 · DeepSeek（AI 协作）",
        "ui.strings.credits": "创作者：3X科技 · DeepSeek（AI 协作）",
        "ui.strings.liveTitle": "实时进度",
        "ui.strings.liveRunning": "运行中",
        "ui.strings.liveIdle": "已结束",
        "ui.strings.browse": "浏览…",
        "ui.strings.browseFile": "选择文件",
        "ui.strings.browseDir": "选择文件夹",
        "ui.strings.browseFileTitle": "选择音频文件",
        "ui.strings.browseDirTitle": "选择输出文件夹",
        "ui.strings.useFile": "使用这个文件",
        "ui.strings.useFolder": "使用这个文件夹",
        "ui.strings.browseHint": "单击选择；进入文件夹请点文件夹名或用路径栏。",
        "ui.strings.emptyDir": "这个文件夹是空的",
        "ui.strings.browseNeedPick": "先选一个文件或文件夹。",
        "ui.strings.browseNeedFile": "先选一个文件。",
        "ui.strings.copying": "正在复制…",
        "live.idle": "暂无任务",
        "browse.missing": "路径不存在：{path}",
        "browse.denied": "无法读取这个目录：{error}",
        "copyin.missing": "要复制的文件不存在：{path}",
        "copyin.failed": "复制失败：{error}",
    },
    "en": {
        "ui.credits": "Created by 3X Tech · DeepSeek (AI collaboration)",
        "ui.strings.credits": "Created by 3X Tech · DeepSeek (AI collaboration)",
        "ui.strings.liveTitle": "Live progress",
        "ui.strings.liveRunning": "Running",
        "ui.strings.liveIdle": "Finished",
        "ui.strings.browse": "Browse…",
        "ui.strings.browseFile": "Choose file",
        "ui.strings.browseDir": "Choose folder",
        "ui.strings.browseFileTitle": "Choose an audio file",
        "ui.strings.browseDirTitle": "Choose an output folder",
        "ui.strings.useFile": "Use this file",
        "ui.strings.useFolder": "Use this folder",
        "ui.strings.browseHint": "Click to select; click a folder name to open it, or type a path above.",
        "ui.strings.emptyDir": "This folder is empty",
        "ui.strings.browseNeedPick": "Pick a file or folder first.",
        "ui.strings.browseNeedFile": "Pick a file first.",
        "ui.strings.copying": "Copying…",
        "live.idle": "No active job",
        "browse.missing": "Path not found: {path}",
        "browse.denied": "Cannot read this folder: {error}",
        "copyin.missing": "File to copy not found: {path}",
        "copyin.failed": "Copy failed: {error}",
    },
    "ja": {
        "ui.credits": "制作：3X科技 · DeepSeek（AI 協力）",
        "ui.strings.credits": "制作：3X科技 · DeepSeek（AI 協力）",
        "ui.strings.liveTitle": "リアルタイム進捗",
        "ui.strings.liveRunning": "実行中",
        "ui.strings.liveIdle": "終了",
        "ui.strings.browse": "参照…",
        "ui.strings.browseFile": "ファイルを選択",
        "ui.strings.browseDir": "フォルダーを選択",
        "ui.strings.browseFileTitle": "音声ファイルを選択",
        "ui.strings.browseDirTitle": "出力フォルダーを選択",
        "ui.strings.useFile": "このファイルを使う",
        "ui.strings.useFolder": "このフォルダーを使う",
        "ui.strings.browseHint": "クリックで選択。フォルダー名をクリックすると中に入ります。",
        "ui.strings.emptyDir": "このフォルダーは空です",
        "ui.strings.browseNeedPick": "先にファイルかフォルダーを選んでください。",
        "ui.strings.browseNeedFile": "先にファイルを選んでください。",
        "ui.strings.copying": "コピー中…",
        "live.idle": "タスクはありません",
        "browse.missing": "パスが存在しません：{path}",
        "browse.denied": "このフォルダーを読めません：{error}",
        "copyin.missing": "コピーするファイルが見つかりません：{path}",
        "copyin.failed": "コピーに失敗しました：{error}",
    },
}

for _extra_lang, _extra_table in _MSG_EXTRA.items():
    _MSG.setdefault(_extra_lang, {}).update(_extra_table)

_ACTION_IDS = _ACTION_IDS + ("live",)

_UI_STRINGS = (
    "run", "busy", "result", "empty", "clear", "preview", "loading", "loadFailed", "offline",
    "credits", "liveTitle", "liveRunning", "liveIdle", "browse", "browseFile", "browseDir",
    "browseFileTitle", "browseDirTitle", "useFile", "useFolder", "browseHint", "emptyDir",
    "browseNeedPick", "browseNeedFile", "copying",
    "hosted", "previewBadge",
)


def _field_payload(lang: str, spec: dict[str, Any]) -> dict[str, Any]:
    field_id = spec["id"]
    placeholder_key = spec.get("placeholder_key")
    placeholder = _t(lang, placeholder_key) if placeholder_key else str(spec.get("placeholder") or "")
    options = [
        {"label": _t(lang, f"option.{field_id}.{value}.label"), "value": value}
        for value in spec.get("options") or []
    ]
    return {
        "id": field_id,
        "type": spec["type"],
        "label": _t(lang, f"field.{field_id}.label"),
        "help": _t(lang, f"field.{field_id}.help") if f"field.{field_id}.help" in _MSG["zh"] else "",
        "placeholder": placeholder,
        "default": spec["default"],
        "options": options,
        "browse": spec.get("browse", ""),
    }


def _ui_payload(lang: str) -> dict[str, Any]:
    fields = [_field_payload(lang, spec) for spec in _FIELDS]
    actions = [
        {
            "id": action_id,
            "label": _t(lang, f"action.{action_id}.label"),
            "primary": action_id == "start",
        }
        for action_id in _ACTION_IDS
    ]
    strings = {name: _t(lang, f"ui.strings.{name}") for name in _UI_STRINGS}
    return {
        "lang": lang,
        "plugin": {
            "name": _t(lang, "plugin.name"),
            "description": _t(lang, "plugin.description"),
        },
        "page": {
            "title": _t(lang, "page.title"),
            "description": _t(lang, "page.description"),
        },
        "fields": fields,
        "actions": actions,
        "strings": strings,
        "live": {"action": "live", "interval_ms": 1500, "job_field": "job_id"},
    }

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_DETACHED = (
    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    if os.name == "nt"
    else 0
)

# 只做“包在不在 / 版本多少”的快查，不 import torch / funasr：这两个包冷启动
# 导入要 20 多秒，会超过宿主单次动作 30 秒的上限；真正的导入留给后台进程。
_PROBE_CODE = (
    "import json, sys, importlib.util, importlib.metadata\n"
    "def version(name):\n"
    "    try:\n"
    "        return importlib.metadata.version(name)\n"
    "    except Exception:\n"
    "        return ''\n"
    "def found(name):\n"
    "    try:\n"
    "        return importlib.util.find_spec(name) is not None\n"
    "    except Exception:\n"
    "        return False\n"
    "info = {\n"
    "    'python': sys.version.split()[0],\n"
    "    'executable': sys.executable,\n"
    "    'torch': version('torch'),\n"
    "    'funasr': version('funasr'),\n"
    "    'has_torch': found('torch'),\n"
    "    'has_funasr': found('funasr'),\n"
    "}\n"
    "print(json.dumps(info, ensure_ascii=False))\n"
)


# --------------------------------------------------------------------- 工具


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return default
    if text in ("1", "true", "yes", "on", "y"):
        return True
    if text in ("0", "false", "no", "off", "n"):
        return False
    return default


def _as_path(raw: Any) -> Path | None:
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return None
    return Path(text).expanduser()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _jobs_root(ctx: PluginContext) -> Path:
    root = ctx.data_dir / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_dir(ctx: PluginContext, job_id: str) -> Path:
    return _jobs_root(ctx) / job_id


def _latest_job(ctx: PluginContext) -> str:
    folders = sorted(
        (item for item in _jobs_root(ctx).iterdir() if item.is_dir() and _JOB_ID.match(item.name)),
        key=lambda item: item.name,
    )
    return folders[-1].name if folders else ""


def _tail(path: Path, limit: int = 1200) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def _taskkill_path() -> str:
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    candidate = Path(root) / "System32" / "taskkill.exe"
    return str(candidate) if candidate.is_file() else "taskkill"


def _resolve_job_id(raw: Any, ctx: PluginContext, lang: str = "zh") -> tuple[str, str]:
    text = str(raw or "").strip()
    if not text:
        return _latest_job(ctx), ""
    if not _JOB_ID.match(text):
        return "", _t(lang, "status.job_format", text=text)
    return text, ""


def _status_path(ctx: PluginContext, job_id: str) -> Path:
    return _job_dir(ctx, job_id) / "status.json"


def _pid_alive(pid: int) -> bool:
    """不额外起进程，直接问内核这个 PID 是否还活着。"""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    import ctypes

    still_active = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _merge_status(path: Path, **fields: Any) -> None:
    data = _read_json(path)
    data.update(fields)
    data["updated_at"] = _now()
    _write_json(path, data)


def _seconds_since(text: Any) -> float:
    try:
        return (datetime.now() - datetime.strptime(str(text), "%Y-%m-%d %H:%M:%S")).total_seconds()
    except (TypeError, ValueError):
        return 9999.0


# ----------------------------------------------------------------- 解释器探测


def _runtime_pythons(root: Path) -> list[Path]:
    """v1.0 的合并运行时：runtime.json 里的 python 映射 + runtimes/<stack>。"""
    paths: list[Path] = []

    def add(value: Any) -> None:
        if not value:
            return
        candidate = Path(str(value))
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate not in paths:
            paths.append(candidate)

    try:
        payload = json.loads((root / "runtime.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        payload = {}
    python_map = payload.get("python") if isinstance(payload, dict) else None
    if isinstance(python_map, dict):
        for value in python_map.values():
            add(value)
    for pattern in ("runtimes/*/Scripts/python.exe", "runtimes/*/bin/python", "runtimes/*/python.exe"):
        for candidate in sorted(root.glob(pattern)):
            add(candidate)
    return paths


def _app_roots(ctx: PluginContext) -> list[Path]:
    roots: list[Path] = []
    env_root = os.environ.get("XB_SVCB_HOME", "").strip()
    if env_root:
        roots.append(Path(env_root))

    starts = [Path(sys.executable).resolve(), Path(ctx.plugin_dir).resolve()]
    for start in starts:
        for parent in start.parents:
            if (
                (parent / "XB-SVCB.exe").is_file()
                or (parent / ".venv-seedvc").is_dir()
                or (parent / "runtime.json").is_file()
                or (parent / "runtimes").is_dir()
            ):
                roots.append(parent)
                break

    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _has_funasr(python: Path) -> bool:
    """快速判断一个解释器有没有装 funasr（不启动进程）。"""
    site = python.parent.parent / "Lib" / "site-packages"
    return (site / "funasr").is_dir()


def _torch_build(python: Path) -> str:
    """读 torch 的 dist-info 名字，例如 torch-2.5.1+cpu.dist-info / +cu121。"""
    site = python.parent.parent / "Lib" / "site-packages"
    for item in site.glob("torch-*.dist-info"):
        return item.name
    return ""


def _torch_vendor(python: Path) -> str:
    """按 dist-info 名字判断 torch 是 CPU / CUDA / ROCm 版。"""
    name = _torch_build(python).lower()
    if "rocm" in name or "hip" in name:
        return "amd"
    if "+cu" in name:
        return "nvidia"
    if "+cpu" in name:
        return "cpu"
    return ""


def _torch_is_cuda(python: Path) -> bool:
    return _torch_vendor(python) == "nvidia"


def _has_nvidia() -> bool:
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    return (Path(root) / "System32" / "nvidia-smi.exe").is_file() or bool(shutil.which("nvidia-smi"))


def _candidates(ctx: PluginContext, values: dict[str, Any]) -> list[tuple[Path, bool]]:
    """返回 (解释器, 是否必须自带 funasr)。用户手动填的那个不强制。"""
    ordered: list[tuple[Path, bool]] = []
    seen: list[str] = []

    def add(value: Any, must_have_funasr: bool) -> None:
        if not value:
            return
        candidate = Path(str(value)).expanduser()
        key = os.path.normcase(os.path.abspath(str(candidate)))
        if key in seen:
            return
        seen.append(key)
        ordered.append((candidate, must_have_funasr))

    explicit = str(values.get("interpreter") or "").strip()
    if explicit:
        add(explicit, False)
    stored = str(ctx.config.get("interpreter") or "").strip()
    if stored:
        add(stored, False)
    # v1.0 起每个插件有独立 venv：装了 funasr 就直接用它。
    plugin_python = getattr(ctx, "python_executable", None)
    if plugin_python and _has_funasr(Path(str(plugin_python))):
        add(plugin_python, True)

    for root in _app_roots(ctx):
        for candidate in _runtime_pythons(root):
            add(candidate, True)
        for venv in (".venv-seedvc", ".venv-svc", ".venv-rvc", ".venv-vocal", ".venv-ddsp", ".venv-uvr"):
            add(root / venv / "Scripts" / "python.exe", True)
        add(root / "tools" / "python312" / "python.exe", True)

    add(sys.executable, False)
    add(shutil.which("python"), True)
    add(shutil.which("python3"), True)
    return ordered


def _probe(python: Path, timeout: float = 20.0, lang: str = "zh") -> dict[str, Any]:
    if not python.is_file():
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.missing_file")}
    try:
        completed = subprocess.run(
            [str(python), "-I", "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.timeout", timeout=timeout)}
    except OSError as exc:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.spawn_failed", exc=exc)}

    if completed.returncode != 0:
        lines = (completed.stderr or "").strip().splitlines()
        return {
            "ok": False,
            "path": str(python),
            "error": lines[-1] if lines else _t(lang, "probe.exit_code", code=completed.returncode),
        }
    lines = (completed.stdout or "").strip().splitlines()
    if not lines:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.no_output")}
    try:
        info = json.loads(lines[-1])
    except ValueError:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.bad_json")}
    missing = [name for name, key in (("torch", "has_torch"), ("funasr", "has_funasr")) if not info.get(key)]
    if missing:
        return {
            "ok": False,
            "path": str(python),
            "error": _t(lang, "probe.missing_pkgs", names=" / ".join(missing)),
        }
    info["ok"] = True
    info["path"] = str(python)
    return info


def _ordered_candidates(
    ctx: PluginContext, values: dict[str, Any], want_vendor: str = ""
) -> list[tuple[Path, bool]]:
    """用户手填的解释器优先，其次目标显卡版本的 torch，最后其它。"""
    pairs = _candidates(ctx, values)
    explicit = str(values.get("interpreter") or "").strip()
    explicit_key = os.path.normcase(os.path.abspath(explicit)) if explicit else ""
    ordered: list[tuple[Path, bool]] = []
    seen: set[str] = set()

    def push(pair: tuple[Path, bool]) -> None:
        key = os.path.normcase(os.path.abspath(str(pair[0])))
        if key in seen:
            return
        seen.add(key)
        ordered.append(pair)

    for pair in pairs:
        if explicit_key and os.path.normcase(os.path.abspath(str(pair[0]))) == explicit_key:
            push(pair)
    for pair in pairs:
        vendor = _torch_vendor(pair[0])
        if want_vendor and vendor == want_vendor:
            push(pair)
        elif not want_vendor and vendor in ("nvidia", "amd"):
            push(pair)
    for pair in pairs:
        push(pair)
    return ordered


def _pick_interpreter(
    ctx: PluginContext, values: dict[str, Any], want_vendor: str = "", lang: str = "zh"
) -> Path:
    failures: list[str] = []
    tried = 0
    for python, must_have_funasr in _ordered_candidates(ctx, values, want_vendor):
        if not python.is_file():
            continue
        if must_have_funasr and not _has_funasr(python):
            continue
        tried += 1
        info = _probe(python, lang=lang)
        if info.get("ok"):
            vendor = _torch_vendor(python)
            if want_vendor and vendor != want_vendor:
                failures.append(
                    _t(
                        lang,
                        "pick.detail_vendor",
                        path=python,
                        vendor=_vendor_label(lang, vendor),
                    )
                )
                continue
            ctx.config["interpreter"] = str(python)
            ctx.config["funasr"] = str(info.get("funasr") or "")
            ctx.save_config()
            return python
        failures.append(_t(lang, "pick.detail_fail", path=python, error=info.get("error")))
        if tried >= 4:
            break

    detail = "\n".join(failures) if failures else _t(lang, "pick.no_funasr")
    if want_vendor:
        target = _t(lang, "pick.target_nvidia" if want_vendor == "nvidia" else "pick.target_amd")
        raise RuntimeError(_t(lang, "pick.vendor_missing", target=target, detail=detail))
    raise RuntimeError(_t(lang, "pick.none", detail=detail))


# --------------------------------------------------------------------- 动作


@plugin.on_enable
def on_enable(ctx: PluginContext) -> None:
    ctx.config.setdefault("interpreter", "")
    ctx.config.setdefault("last_job", "")
    ctx.config.setdefault("lang", "zh")
    ctx.save_config()


@plugin.action("ui")
def ui(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    return _ui_payload(lang)


@plugin.action("probe_env")
def probe_env(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    lines: list[str] = []
    gpu = _has_nvidia()
    status = "probe.gpu_found" if gpu else "probe.gpu_missing"
    lines.append(_t(lang, "probe.gpu", status=_t(lang, status)))

    tried = 0
    for python, must_have_funasr in _ordered_candidates(ctx, values):
        if not python.is_file():
            continue
        if must_have_funasr and not _has_funasr(python):
            continue
        tried += 1
        info = _probe(python, lang=lang)
        if info.get("ok"):
            torch_version = str(info.get("torch") or "")
            vendor = _torch_vendor(python)
            lines.append(_t(lang, "probe.ok", path=python))
            lines.append(
                _t(
                    lang,
                    "probe.detail",
                    python=info.get("python"),
                    torch=torch_version,
                    funasr=info.get("funasr"),
                )
            )
            if vendor == "nvidia":
                lines.append(_t(lang, "probe.cuda_ok"))
            elif vendor == "amd":
                lines.append(_t(lang, "probe.rocm_ok"))
            else:
                lines.append(
                    _t(
                        lang,
                        "probe.cpu_only",
                        build=_torch_build(python) or _t(lang, "vendor.unknown"),
                    )
                )
                if gpu:
                    lines.append(_t(lang, "probe.nvidia_hint"))
                lines.append(_t(lang, "probe.amd_hint"))
            ctx.config["interpreter"] = str(python)
            ctx.config["funasr"] = str(info.get("funasr") or "")
            ctx.save_config()
            lines.append(_t(lang, "probe.saved"))
            return "\n".join(lines)
        lines.append(_t(lang, "probe.fail", path=python, error=info.get("error")))
        if tried >= 3:
            break
    if not lines[1:]:
        return _t(lang, "probe.none")
    lines.append(_t(lang, "probe.all_failed"))
    return "\n".join(lines)


@plugin.action("start")
def start(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    audio = _as_path(values.get("audio"))
    if audio is None:
        raise ValueError(_t(lang, "start.audio_required"))
    if not audio.is_file():
        raise ValueError(_t(lang, "start.audio_missing", path=audio))
    if audio.suffix.lower() not in AUDIO_EXTS:
        raise ValueError(
            _t(lang, "start.bad_format", ext=audio.suffix, exts=" ".join(AUDIO_EXTS))
        )

    format_key = str(values.get("formats") or "lrc+txt").strip().lower()
    if format_key not in FORMAT_MAP:
        raise ValueError(_t(lang, "start.bad_output", key=format_key))
    punctuate = _as_bool(values.get("punctuate"), True)

    engine = str(values.get("model") or "paraformer").strip().lower()
    if engine not in ("paraformer", "sensevoice"):
        raise ValueError(_t(lang, "start.bad_model", engine=engine))
    enhance = _as_bool(values.get("enhance"), True)
    device = str(values.get("device") or "auto").strip().lower()
    if device == "cuda":
        device = "nvidia"
    if device not in ("auto", "cpu", "nvidia", "amd"):
        raise ValueError(_t(lang, "start.bad_device", device=device))
    vendor = device if device in ("nvidia", "amd") else ""

    output_dir = _as_path(values.get("output_dir")) or audio.parent
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)

    current = str(ctx.config.get("last_job") or "")
    if current:
        data = _read_json(_status_path(ctx, current))
        if data.get("state") in ("queued", "running") and _pid_alive(int(data.get("pid") or 0)):
            raise ValueError(_t(lang, "start.busy", job=current))

    python = _pick_interpreter(ctx, values, want_vendor=vendor, lang=lang)
    if device == "nvidia":
        if not _has_nvidia():
            raise RuntimeError(_t(lang, "start.no_nvidia"))
        if _torch_vendor(python) != "nvidia":
            raise RuntimeError(
                _t(
                    lang,
                    "start.cuda_mismatch",
                    build=_torch_build(python) or _t(lang, "vendor.unknown"),
                )
            )
    if device == "amd":
        if _torch_vendor(python) != "amd":
            raise RuntimeError(
                _t(
                    lang,
                    "start.rocm_mismatch",
                    build=_torch_build(python) or _t(lang, "vendor.unknown"),
                )
            )
    transcriber = ctx.plugin_dir / "transcriber.py"
    if not transcriber.is_file():
        raise RuntimeError(_t(lang, "start.transcriber_missing"))

    job_id = time.strftime("%Y%m%d-%H%M%S")
    while _job_dir(ctx, job_id).exists():
        time.sleep(0.2)
        job_id = time.strftime("%Y%m%d-%H%M%S")

    job_folder = _job_dir(ctx, job_id)
    job_folder.mkdir(parents=True, exist_ok=True)
    status_path = job_folder / "status.json"
    job_path = job_folder / "job.json"

    job = {
        "job_id": job_id,
        "created_at": _now(),
        "audio": str(audio),
        "output_dir": str(output_dir),
        "formats": list(FORMAT_MAP[format_key]),
        "punctuate": punctuate,
        "model": engine,
        "enhance": enhance,
        "device": device,
        "status_path": str(status_path),
        "lang": lang,
    }
    _write_json(job_path, job)
    _write_json(
        status_path,
        {
            "job_id": job_id,
            "state": "queued",
            "stage": _t(lang, "start.stage_queued"),
            "percent": 0,
            "message": "",
            "audio": str(audio),
            "model": engine,
            "device": device,
            "updated_at": _now(),
        },
    )

    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    # 模型缓存放在插件数据目录里，卸载插件前只下载一次。
    environment["MODELSCOPE_CACHE"] = str(ctx.data_dir / "models")
    environment["HF_HOME"] = str(ctx.data_dir / "models")

    log_path = job_folder / "transcriber.log"
    try:
        with open(log_path, "ab") as log_file:
            process = subprocess.Popen(
                [str(python), "-X", "utf8", str(transcriber), "--job", str(job_path)],
                cwd=str(job_folder),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=environment,
                creationflags=_DETACHED,
                close_fds=True,
            )
    except OSError as exc:
        raise RuntimeError(_t(lang, "start.launch_failed", exc=exc)) from exc

    _merge_status(
        status_path,
        job_id=job_id,
        state="running",
        stage=_t(lang, "start.stage_running"),
        percent=1,
        pid=process.pid,
    )
    ctx.config["last_job"] = job_id
    ctx.save_config()

    model_label = _t(
        lang, "start.model_sensevoice" if engine == "sensevoice" else "start.model_paraformer"
    )
    device_label = _t(lang, f"start.device_{device}")
    return "\n".join(
        [
            _t(lang, "start.done", job=job_id),
            _t(lang, "start.audio_line", name=audio.name),
            _t(lang, "start.output_line", path=output_dir),
            _t(lang, "start.formats_line", formats=" + ".join(FORMAT_MAP[format_key])),
            _t(
                lang,
                "start.model_device_line",
                model=model_label,
                device=device_label,
                enhance=_t(lang, "start.enhance_on" if enhance else "start.enhance_off"),
            ),
            _t(lang, "start.interpreter_line", path=python),
            "",
            _t(lang, "start.note"),
        ]
    )


@plugin.action("status")
def status(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    job_id, error = _resolve_job_id(values.get("job_id"), ctx, lang)
    if not job_id:
        if error:
            return error
        return _t(lang, "status.no_job")

    folder = _job_dir(ctx, job_id)
    if not folder.is_dir():
        return _t(lang, "status.not_found", job=job_id)

    data = _read_json(_status_path(ctx, job_id))
    if not data:
        return _t(lang, "status.no_status", job=job_id)

    state = str(data.get("state") or "unknown")
    lines = [
        _t(lang, "status.header", job=job_id),
        _t(
            lang,
            "status.state_line",
            state=_state_label(lang, state),
            percent=data.get("percent", 0),
        ),
        _t(lang, "status.stage_line", stage=data.get("stage", "")),
    ]
    engine = str(data.get("model") or "")
    if engine:
        lines.append(
            _t(lang, "status.model_line", model="SenseVoice" if engine == "sensevoice" else "Paraformer")
        )
    actual_device = str(data.get("device") or "")
    if actual_device:
        vendor = str(data.get("vendor") or "")
        if actual_device == "cpu":
            device_text = "CPU"
        elif vendor == "nvidia":
            device_text = "NVIDIA GPU"
        elif vendor == "amd":
            device_text = "AMD GPU"
        else:
            device_text = "GPU"
        name = str(data.get("device_name") or "")
        lines.append(
            _t(lang, "status.device_line", device=device_text)
            + (_t(lang, "status.device_name", name=name) if name else "")
        )

    if state in ("queued", "running") and not _pid_alive(int(data.get("pid") or 0)):
        age = _seconds_since(data.get("updated_at"))
        if age > 20:
            lines.append(_t(lang, "status.dead"))
        else:
            lines.append(_t(lang, "status.starting"))

    message = str(data.get("message") or "").strip()
    if message:
        lines.append(message)

    line_count = data.get("lines")
    if line_count is not None:
        lines.append(_t(lang, "status.lines", n=line_count))

    outputs = data.get("outputs") or []
    if outputs:
        lines.append("")
        lines.append(_t(lang, "status.outputs"))
        for item in outputs:
            lines.append(f"  {item}")

    preview = data.get("preview")
    if preview:
        lines.extend(["", _t(lang, "status.preview"), str(preview)])

    log = _tail(folder / "transcriber.log", 800)
    if log and state != "done":
        lines.extend(["", _t(lang, "status.log"), log])
    return "\n".join(lines)


@plugin.action("cancel")
def cancel(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    job_id, error = _resolve_job_id(values.get("job_id"), ctx, lang)
    if not job_id:
        if error:
            return error
        return _t(lang, "cancel.no_job")

    data = _read_json(_status_path(ctx, job_id))
    if not data:
        return _t(lang, "cancel.not_found", job=job_id)

    state = str(data.get("state") or "")
    if state in ("done", "error", "cancelled"):
        return _t(lang, "cancel.finished", job=job_id, state=_state_label(lang, state))

    pid = int(data.get("pid") or 0)
    if not pid or not _pid_alive(pid):
        _merge_status(
            _status_path(ctx, job_id),
            state="cancelled",
            stage=_t(lang, "cancel.stage"),
            message=_t(lang, "cancel.msg_dead"),
            finished_at=_now(),
        )
        return _t(lang, "cancel.dead", job=job_id)

    try:
        completed = subprocess.run(
            [_taskkill_path(), "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(_t(lang, "cancel.kill_failed", exc=exc)) from exc

    if _pid_alive(pid):
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            _t(
                lang,
                "cancel.still_running",
                pid=pid,
                detail=(("：" if lang == "zh" else ": ") + detail) if detail else "",
            )
        )

    _merge_status(
        _status_path(ctx, job_id),
        state="cancelled",
        stage=_t(lang, "cancel.stage"),
        message=_t(lang, "cancel.msg_user"),
        finished_at=_now(),
    )
    return _t(lang, "cancel.done", job=job_id, pid=pid)


# ===================================================== 实时 / 文件浏览 / 复制


def _drives() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if os.name == "nt":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZAB":
            root = Path(f"{letter}:\\")
            try:
                if root.exists():
                    items.append({"label": f"{letter}:", "path": str(root)})
            except OSError:
                continue
    else:
        items.append({"label": "/", "path": "/"})
    home = Path.home()
    if home.is_dir():
        items.append({"label": "~", "path": str(home)})
    return items


def _browse_payload(lang: str, raw: Any, mode: str) -> dict[str, Any]:
    target = _as_path(raw) or Path.home()
    try:
        target = target.resolve()
    except OSError:
        pass
    if not target.exists():
        fallback = target.parent if target.parent.exists() else Path.home()
        return {
            "path": str(fallback),
            "entries": [],
            "drives": _drives(),
            "error": _t(lang, "browse.missing", path=str(target)),
        }
    if target.is_file():
        target = target.parent
    try:
        children = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    except OSError as exc:
        return {"path": str(target), "entries": [], "drives": _drives(), "error": _t(lang, "browse.denied", error=str(exc))}
    entries: list[dict[str, Any]] = []
    for child in children:
        try:
            is_dir = child.is_dir()
            if not is_dir and mode == "dir":
                continue
            stat = child.stat()
            entries.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "dir": is_dir,
                    "size": 0 if is_dir else int(stat.st_size),
                    "mtime": int(stat.st_mtime),
                }
            )
        except OSError:
            continue
        if len(entries) >= 500:
            break
    return {"path": str(target), "entries": entries, "drives": _drives(), "error": ""}


@plugin.action("browse")
def browse(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    mode = str(values.get("mode") or "file").strip().lower()
    return _browse_payload(lang, values.get("path"), "dir" if mode == "dir" else "file")


@plugin.action("copyin")
def copyin(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    source = _as_path(values.get("path"))
    if source is None or not source.is_file():
        raise ValueError(_t(lang, "copyin.missing", path=str(source or "")))
    folder = ctx.data_dir / "files"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    index = 1
    while target.exists():
        target = folder / f"{source.stem}-{index}{source.suffix}"
        index += 1
    try:
        shutil.copy2(source, target)
    except OSError as exc:
        raise RuntimeError(_t(lang, "copyin.failed", error=str(exc))) from exc
    return {"path": str(target.resolve()), "source": str(source), "size": target.stat().st_size}


@plugin.action("live")
def live(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    job_id, _error = _resolve_job_id(values.get("job_id"), ctx, lang)
    if not job_id:
        return {
            "job_id": "",
            "state": "idle",
            "state_label": _t(lang, "live.idle"),
            "percent": 0,
            "stage": "",
            "running": False,
            "log": "",
        }
    folder = _job_dir(ctx, job_id)
    data = _read_json(_status_path(ctx, job_id))
    if not data:
        return {
            "job_id": job_id,
            "state": "unknown",
            "state_label": _t(lang, "live.idle"),
            "percent": 0,
            "stage": "",
            "running": False,
            "log": _tail(folder / "transcriber.log", 2000),
        }
    state = str(data.get("state") or "unknown")
    pid = int(data.get("pid") or 0)
    alive = _pid_alive(pid) if pid else False
    running = state in ("queued", "running") and (alive or _seconds_since(data.get("updated_at")) <= 20)
    return {
        "job_id": job_id,
        "state": state,
        "state_label": _state_label(lang, state),
        "percent": int(data.get("percent") or 0),
        "stage": str(data.get("stage") or ""),
        "running": running,
        "log": _tail(folder / "transcriber.log", 2000),
        "message": str(data.get("message") or ""),
    }


@plugin.on_disable
def on_disable(ctx: PluginContext) -> None:
    """禁用插件时结束仍在跑的后台任务，避免留下 python 进程。"""
    try:
        job_id = str(ctx.config.get("last_job") or "") or _latest_job(ctx)
    except Exception:  # noqa: BLE001
        return
    if not job_id:
        return
    try:
        data = _read_json(_status_path(ctx, job_id))
    except Exception:  # noqa: BLE001
        return
    if str(data.get("state") or "") not in ("queued", "running"):
        return
    pid = int(data.get("pid") or 0)
    if not pid or not _pid_alive(pid):
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        _merge_status(
            _status_path(ctx, job_id),
            state="cancelled",
            stage="已结束",
            message="插件关闭时自动结束。",
        )
    except Exception:  # noqa: BLE001
        pass
