# 歌词提取（XB-SVCB 插件）

从一首歌或一段人声里识别出歌词，输出带时间轴的 **LRC**、纯文本 **TXT** 和字幕
**SRT**。识别在独立后台进程里跑，关掉页面不会中断，可以随时查看进度或取消。

只做一件事：音频 -> 歌词文本 + 时间轴。不做翻译、不联网上传，模型下载完就全在
本机跑。

## 操作步骤（照着点）

1. 插件中心启用本插件（先开插件总开关）；
2. 打开插件页，**音频文件**填路径（wav / mp3 / flac / m4a…）；
3. **识别模型**：Paraformer（默认，时间轴最准）或 SenseVoice（错字少、多语言）；
4. **输出格式**保持默认 LRC + TXT 即可；
5. 点 **环境自检**，要能看到 ✅ 解释器 + funasr 版本；
6. 点 **开始提取**，再点 **查看进度**；首次会下载模型（Paraformer 约 1 GB，SenseVoice 约 0.3 GB）；
7. 结果在音频旁边：`song.lrc`、`song.txt`（选了 SRT 还有 `song.srt`）。

识别在后台跑，关掉页面不中断；想停就点 **取消任务**。

## 语言 / Language

插件页右上角可以切换 **中文 / English / 日本語**，切换后界面文案、环境自检和进度
提示都会立即换成对应语言（语言选择会记住，下次打开还是上次选的）。

- 中文是默认语言；识别出来的歌词文本不受影响，只翻译界面和提示；
- 后台任务的进度阶段文字按启动时的语言写入，切换语言不会回翻已经跑过的旧任务。

## 输出

结果默认写在音频旁边：

```text
song.mp3   -> song.lrc    逐句时间轴，可直接拖进播放器 / 编辑器
           -> song.txt    纯歌词
           -> song.srt    字幕
```

`output_dir` 填了别的目录就写在那里，文件名仍用音频的 stem。

## 为什么不是“一个函数直接转”

宿主每次执行 Python 动作都会新起一个 Worker，**单次调用硬限制 30 秒**，而且
Worker 运行时是 `G:\XB-SVCB\.venv-plugins`（只有标准库和插件 SDK，**没有
funasr / torch**）。所以插件本身只做三件事：

1. 找到带 funasr 的解释器（默认是 XB-SVCB 自带的 `.venv-seedvc`）；
2. 用这个解释器在后台启动 `transcriber.py`；
3. 读 `status.json` 汇报进度、必要时结束进程。

## 文件

```text
xb-svcb-lyrics-extract/
├─ xb-svcb-plugin.json   清单（runtime = python，声明式页面）
├─ plugin.py             宿主侧：探测解释器 / 启动 / 查询 / 取消
├─ transcriber.py        后台侧：ffmpeg 转码、FunASR 识别、写 LRC/TXT/SRT
└─ README.md
```

## 安装

方式一：在“插件中心 → 安装本地插件包”选择
`xb-svcb-lyrics-extract.xbplugin`。

方式二（开发）：把整个目录复制到插件中心的开发目录，刷新列表。

装完先打开插件总开关，再单独启用这个插件。

## 使用

1. 填 **音频文件**，例如 `G:\music\song.mp3`；
2. 选 **识别模型**：Paraformer（快、逐句时间轴）或 SenseVoice（更准、多语言）；
3. 选 **输出格式**（默认 LRC + TXT）；
4. 点 **环境自检**，确认找到了带 funasr 的解释器（会记住）；
5. 点 **开始提取**，拿到任务号；
6. 点 **查看进度**，直到状态变成“已完成”。

第一次运行会提示“加载识别模型（首次运行会下载约 1 GB）”，这是正常的：模型从
ModelScope 下载到插件数据目录，之后就只读缓存，不再联网。

## 识别模型

| 模型 | 语言 | 时间轴 | 首次下载 | 适合 |
| --- | --- | --- | --- | --- |
| `paraformer-zh` + `fsmn-vad` + `ct-punc` | 中文 | 逐句（模型对齐） | 约 1 GB | 一般中文歌，要精确到句 |
| `iic/SenseVoiceSmall` + `fsmn-vad` | 中/英/日/韩/粤 | 按停顿分段 | 约 0.3 GB | 错字多、带伴奏、混合语言 |

- **Paraformer**：默认，速度较快，时间轴来自模型逐字对齐，LRC 最准；
- **SenseVoice**：对噪声、伴奏、口音更稳，文本通常更准，也会自动带标点；代价是
  时间轴只能按 VAD 停顿切，一行可能是一整句甚至两句，精度不如 Paraformer；
- 两种都会先用 VAD 去掉静音段。

模型都从 ModelScope 下载，缓存在
`<数据目录>\plugin-data\com.xbsvcb.lyrics-extract\models`。

## 用显卡加速（NVIDIA / AMD，可选）

页面「计算设备」四选一：

- **自动**（默认）：解释器里的 torch 能认出显卡就用，否则 CPU；
- **CPU**：强制 CPU；
- **NVIDIA 显卡（CUDA）**：强制用 N 卡，检测不到 CUDA 会直接报错；
- **AMD 显卡（ROCm）**：强制用 A 卡，要求 torch 是 ROCm 版。

前提是**解释器里的 torch 是对应版本**。XB-SVCB 自带 venv 里的 torch 目前是
`2.5.1+cpu`，所以在这些解释器上只能跑 CPU。想上显卡：

```bat
:: N 卡（CUDA）
G:\XB-SVCB\.venv-seedvc\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

:: A 卡（ROCm）
G:\XB-SVCB\.venv-seedvc\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/rocm6.2
```

或者自己建一个装了 funasr + 对应 torch 的 venv，把它的 `python.exe` 填到「Python 解释器」。

点「环境自检」会显示：有没有检测到 NVIDIA（nvidia-smi）、torch 是 CPU 版还是
CUDA/ROCm 版、以及对应的安装命令。

显存参考：Paraformer 约 2-3 GB，SenseVoice 约 1-2 GB；不够会 OOM，退回 CPU 或换
SenseVoice。很老的显卡（比如 GTX 750、1 GB 显存）即使装了 CUDA 版 torch 也可能跑不动。

显卡只加速模型识别；转码、降噪、写文件仍然是 CPU + ffmpeg。

## 提高识别准确率

按效果从大到小试：

1. **先分离人声**：带伴奏的成品歌是人声识别最大的敌人。先在 XB-SVCB 里用 UVR
   分出人声，再对 `vocals.wav` 提取，错字会少一大半。
2. **换 SenseVoice**：同样一段音频，SenseVoice 对噪声和混响更稳；代价是时间轴变粗
   （按停顿分段），适合“先要文字准”的场景。
3. **开人声增强**：ffmpeg 的高通 + 降噪 + 音量归一化，对录音偏小、底噪大的素材
   有效；纯人声或很干净的素材可以关掉对比一下。
4. **切短音频**：整首 5 分钟的歌可以按段落切成几段分别识别，错误更少、也方便校对。
5. **人工校对**：LRC 是纯文本，错字直接在播放器/编辑器里改最快。

已知边界：说唱、极端高音、多人合唱、强混响的现场版，任何离线模型都会错得比较多。

## 常见问题

**“没有找到能用的识别环境”**
填 `G:\XB-SVCB\.venv-seedvc\Scripts\python.exe`。这个 venv 里有 funasr 1.1.5 +
torch 2.5.1；如果被删了，就用你自己的、装过 funasr 的 python.exe。

**“没有找到 ffmpeg”**
把 `ffmpeg.exe` 放到 `G:\XB-SVCB\tools\ffmpeg\bin\`，或者先把音频转成 `.wav`。
XB-SVCB 一般自带这个目录。

**“环境自检”只花一秒，靠谱吗**
自检只看解释器里有没有装 `funasr` / `torch`、版本号是多少，**不真正 import**
（这两个包冷启动要 20 多秒，会超过宿主单次动作 30 秒的上限）。真正的导入发生在
后台进程里，装坏了会在任务状态和 `transcriber.log` 里直接报出来。

**换了 SenseVoice 之后时间轴变粗了**
正常。SenseVoice 不输出逐字时间戳，插件用 VAD 的停顿点当分句边界，再把一句话
的时间按字数摊给多行。要精确到句，用 Paraformer。

**卡在 25% 很久**
识别是 CPU 单线程跑完整段音频，3 分钟的歌在普通机器上要几分钟；进度条不会中途
走动是因为 FunASR 一次性返回结果。看日志文件可以确认它没死。

**提示“没有识别到语音”**
纯音乐、伴奏、音量太小都会这样。换人声轨或先做分离。

**想换模型 / 换语言**
当前版本固定中文（paraformer-zh）。要识别英文、日文，得换 SenseVoice 或
Whisper 模型，那是另一套代码，没有放进 1.0.0。

**想删缓存**
删掉 `plugin-data\com.xbsvcb.lyrics-extract\models` 即可，下次会重新下载。

## 创作者

**3X科技 · DeepSeek（AI 协作）**

---

## 更新记录

**1.6.2**

- 进程自结束：禁用插件时结束仍在运行的识别任务；
- 插件不会再在后台留下 python 进程。

**1.6.1（界面现代化）**

- 页面换成新的视觉样式：玻璃质感卡片、渐变主色、圆角 + 悬停反馈、更清晰的进度条与日志区；
- 功能与数据不变。

**1.6.0（实时进度 + 文件浏览 + 三语）**

- 新增实时进度面板：开始提取后自动刷新百分比/阶段，并滚动显示识别日志；
- 新增内置文件浏览器：可浏览任意盘符，选音频文件 / Python 解释器 / 输出目录，支持“复制到插件”；
- 页面支持中文 / English / 日本語；清单作者改为 3X科技 · DeepSeek（AI 协作）。

**1.5.0（中英日三语）**

- 页面改为插件自带的 hybrid 页面（dist/frontend/index.html），右上角可切换 中文 / English / 日本語；
- 新增 ui 动作向页面提供三语字段文案；环境自检、开始、进度、取消的提示都按语言输出；
- 后台 	ranscriber.py 从 job.json 读取 lang，下载模型 / 识别 / 完成 / 失败等阶段文案三语化；
- 说明书补充三语说明。

**1.4.2（支持 v1.0 合并运行时）**

- 新增 `runtimes/<stack>/Scripts/python.exe` 探测，并读取安装根目录的 `runtime.json`；
- v1.0 合并运行时后也能找到带 funasr 的解释器；
- 旧版 `.venv-seedvc` 等继续作为回退。

**1.4.1（兼容 XB-SVCB 0.1.0 与 v1.0）**

- 清单保持旧版字段形状（不写 `python.environment`）：v1.0 默认就是 isolated，0.1.0 也能装；
- 优先用插件自己 venv 里的 funasr，旧版没有 `ctx.python_executable` 时自动退回扫描应用目录；
- 设备枚举保持 CPU / NVIDIA / AMD。

**1.3.0**

- 计算设备扩展为：自动 / CPU / NVIDIA（CUDA）/ AMD（ROCm）；
- 环境自检会区分 CUDA 版、ROCm 版和 CPU 版 torch，并分别给出安装命令；
- 强制选某家显卡但 torch 版本不对时，启动前直接报错。

**1.2.0**

- 新增「计算设备」：自动 / CPU / NVIDIA GPU（CUDA）；
- 环境自检会显示有没有 N 卡、torch 是 CPU 版还是 CUDA 版，并给出装 CUDA torch 的命令；
- GPU 只影响识别推理，转码/降噪/写文件照旧。

**1.1.1**

- 插件页和 README 补上「操作步骤」，照着点就能用。

**1.1.0**

- 新增 SenseVoice 引擎（中英日韩粤，噪声/伴奏下更稳），时间轴按 VAD 停顿切分；
- 新增“人声增强”：ffmpeg 高通 + 降噪 + 音量归一化，可选开关，失败会自动回退；
- 识别模型可在页面上切换，任务状态里会显示用的是哪个；
- 简化后的分句：SenseVoice 一段多句时按标点切开，时间按字数比例摊。

**1.0.0**

- 首版：FunASR paraformer-zh + fsmn-vad + ct-punc，输出 LRC / TXT / SRT；
- 逐句时间戳优先，逐字时间戳兜底，整段一行最后兜底；
- 后台进程 + 状态轮询 + 取消，关页面不中断；
- ffmpeg 自动转 16 kHz 单声道，mp3 / m4a / flac 都能读。
