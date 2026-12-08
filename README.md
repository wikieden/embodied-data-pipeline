# 具身数据采集与管线

**在线阅读：<https://wikieden.github.io/embodied-data-pipeline/>** · [讲义目录](https://wikieden.github.io/embodied-data-pipeline/lessons/index.html) · [全部动画](https://wikieden.github.io/embodied-data-pipeline/animations/index.html) · [复习卡片](https://wikieden.github.io/embodied-data-pipeline/review.html) · [全部讲义书](https://wikieden.github.io/ai-books/)



## 这本书讲什么

机器人策略的天花板，一半在模型架构，另一半在**数据管线**。同一套 VLA（Vision-Language-Action：视觉 / 语言 / 动作模型）或 WAM（World-Action Model：世界动作模型），如果喂进去的数据存在 30 ms 时钟漂移、静止停顿稀释动作块、相机视角命名错位，或者评测集被近重复样本泄漏，无论堆多少张 H100 都训不出能上真机干活的策略。

这本书从零拆解一条完整的具身数据引擎：从四条采集轨（真机遥操作与回流、手持/穿戴同构采集器、人类第一视角视频、仿真增殖）如何分工算账讲起，一路走过纳秒级跨时钟同步、机上抗断电 MCAP 录制与分组存储、幂等入湖与 96 维掩码槽位对齐、四层级联质量门、物理锚点子任务切分与人类视频伪标签工厂、两层向量去重与防评测泄漏，再落到业界五大预训练数据配方、缩放拟合器预算方向盘、四阶段训练与车队 OOD 回流、统计功效与开源许可证审计；**第五部分「灵巧手与模型适配专篇」（第 13–17 章）**系统打通灵巧手传动回差与阻抗控制、对捏重定向与专属质检、雅可比接触损失与 L0–L3 触觉残差闭环、多指仿真迟滞校准与真机百次热衰减验收；**第六部分「远程介入、标杆路线与平台落地实战」（第 18–22 章）**完整补齐跨网远程介入与 `1:N` 坐席排班、`T0/T1/T2` 渐进式自主定档、片段级挖掘与三分支回流诊断、四大行业场景五件套采集方案落地、**NVIDIA GR00T 2 数据路线与开源硬件三件套**，以及终章**机器人公司自建数据平台决策与 30–90 天快速起手模型捷径和开源工具箱**。

## 全链路一张图

![具身数据管线十环全链路总图](https://wikieden.github.io/embodied-data-pipeline/figures/00-global-data-pipeline-flow.png)

*点击查看高清矢量原图：[00-global-data-pipeline-flow.svg](https://wikieden.github.io/embodied-data-pipeline/figures/00-global-data-pipeline-flow.svg)*

| 阶段 | 核心职责 | 对应章节 |
|---|---|---|
| 四轨与采集硬件 | 预算分工、设备五因子构型、遥操接管打点与仿真增殖 | 第 01–03 章 |
| 同步、录制与契约 | 曝光中点纳秒同步、抗断电 MCAP、① 幂等入湖与 96 维掩码对齐 | 第 04–06 章 |
| 策展、伪标与防漏 | ② 三段级联质量门、③ 物理切分与伪标签工厂、④ 去重幂采样与防泄漏 | 第 07–09 章 |
| 训练、闭环与审计 | ⑦⑧ 业界配方与早期骨化、缩放派单与车队回流、统计功效与许可审计 | 第 10–12 章 |
| 灵巧手与模型适配专篇 | 传动回差与阻抗控制、对捏重定向与专属 QC、L0–L3 适配与残差 RL、多指仿真校准与真机四维评测 | 第 13–17 章 |
| 远程介入、标杆与平台落地 | ⑩ 跨网远程介入与 `T0–T2` 渐进式自主、⑤⑥⑨ 挖掘合成诊断、多场景方案应用、GR00T 2 数据路线、公司自建平台与冷启动捷径 | 第 18–22 章 |

## 讲解的特点

- **每章解决一个真工程痛点**：先用白话类比讲清为什么会出事，再给可手算的公式、小数字例和真实场景 Python 代码，最后落到工程验收门槛。
- **全局总图 + 静态图 + 交互动画 + 对照代码**：22 章共配 45 张矢量图（含十环全链路总图与渐进式自主总图）、22 个可交互 HTML/GIF 动画、22 份无重依赖的 Python 对照脚本（62 个单元测试全绿）和 22 个 Colab Notebook，所有手算数字都能一键跑通。
- **严守学术诚实与口径审计**：凡涉及厂商宣传数据一律标注 `⚠️ 厂商自报` 并拆解统计口径，把「怎么不被注水数字骗过去」写成可执行的统计与合规守则。

## 示例动画

| 四轨飞轮预算分配 | 采集设备五因子雷达 | 跨时钟域互相关对齐 |
|---|---|---|
| ![四轨飞轮](https://wikieden.github.io/embodied-data-pipeline/animations/01-flywheel-allocator.gif) | ![设备五因子](https://wikieden.github.io/embodied-data-pipeline/animations/02-device-radar-explorer.gif) | ![时钟对齐](https://wikieden.github.io/embodied-data-pipeline/animations/04-clock-sync-simulator.gif) |
| [第 01 章](https://wikieden.github.io/embodied-data-pipeline/lessons/01-data-flywheel-and-tracks.html) · [交互版](https://wikieden.github.io/embodied-data-pipeline/animations/01-flywheel-allocator.html) | [第 02 章](https://wikieden.github.io/embodied-data-pipeline/lessons/02-capture-devices-and-isomorphism.html) · [交互版](https://wikieden.github.io/embodied-data-pipeline/animations/02-device-radar-explorer.html) | [第 04 章](https://wikieden.github.io/embodied-data-pipeline/lessons/04-clock-domains-and-time-sync.html) · [交互版](https://wikieden.github.io/embodied-data-pipeline/animations/04-clock-sync-simulator.html) |

| 渐进式自主与 1:N 远程坐席 | 片段挖掘与三分支诊断闭环 | 采集方案七因子配型沙盘 |
|---|---|---|
| ![渐进式自主](https://wikieden.github.io/embodied-data-pipeline/animations/18-progressive-autonomy-and-fleet-desk.gif) | ![三分支诊断](https://wikieden.github.io/embodied-data-pipeline/animations/19-diagnostic-loop-simulator.gif) | ![采集方案配型](https://wikieden.github.io/embodied-data-pipeline/animations/20-collection-scheme-planner.gif) |
| [第 18 章](https://wikieden.github.io/embodied-data-pipeline/lessons/18-remote-intervention-and-progressive-autonomy.html) · [交互版](https://wikieden.github.io/embodied-data-pipeline/animations/18-progressive-autonomy-and-fleet-desk.html) | [第 19 章](https://wikieden.github.io/embodied-data-pipeline/lessons/19-mining-synthesis-and-diagnostic-loop.html) · [交互版](https://wikieden.github.io/embodied-data-pipeline/animations/19-diagnostic-loop-simulator.html) | [第 20 章](https://wikieden.github.io/embodied-data-pipeline/lessons/20-collection-scheme-applications.html) · [交互版](https://wikieden.github.io/embodied-data-pipeline/animations/20-collection-scheme-planner.html) |

## 目录

### 第一部分：四轨飞轮与采集硬件

| 章 | 标题 | 核心问题 | 代码与卡片 |
|---|---|---|---|
| 01 | [具身数据飞轮全景与四轨架构](https://wikieden.github.io/embodied-data-pipeline/lessons/01-data-flywheel-and-tracks.html) | 为什么不能靠单一遥操作堆泛化？四轨怎么分工算账？ | ch01 · DP01–DP03 |
| 02 | [采集设备构型学：手持夹爪、穿戴手套与外骨骼灵巧手](https://wikieden.github.io/embodied-data-pipeline/lessons/02-capture-devices-and-isomorphism.html) | UMI、Sunday、TwinDEX、Aria Gen 2 在物理上各换取了什么？ | ch02 · DP04–DP06 |
| 03 | [真机遥操作、接管打点与仿真增殖](https://wikieden.github.io/embodied-data-pipeline/lessons/03-teleop-takeover-and-sim-amplification.html) | 接管前后 ±5 s 怎么变金矿？10 条种子怎样在仿真里放大 100 倍？ | ch03 · DP07–DP09 |

### 第二部分：时钟同步、录制存储与统一契约

| 章 | 标题 | 核心问题 | 代码与卡片 |
|---|---|---|---|
| 04 | [多流时间基准与跨时钟域同步](https://wikieden.github.io/embodied-data-pipeline/lessons/04-clock-domains-and-time-sync.html) | 相机、IMU 与关节晶振各走各的，怎样锁死在同一纳秒轴？ | ch04 · DP10–DP12 |
| 05 | [机上录制端与 MCAP 采集态容器](https://wikieden.github.io/embodied-data-pipeline/lessons/05-onboard-recorder-and-mcap-storage.html) | 现场突然断电或磁盘卡顿，怎样零丢动作并让读取快 2.9 倍？ | ch05 · DP13–DP15 |
| 06 | [入湖流水线（Ingest）与 LeRobotDataset v3 训练态映射](https://wikieden.github.io/embodied-data-pipeline/lessons/06-ingest-and-lerobot-v3-schema.html) | 几万个 MCAP 怎样幂等入湖，跨 20 种本体零错位喂进训练？ | ch06 · DP16–DP18 |

### 第三部分：级联策展、伪标签与防泄漏

| 章 | 标题 | 核心问题 | 代码与卡片 |
|---|---|---|---|
| 07 | [级联质量门与清洗算法选型](https://wikieden.github.io/embodied-data-pipeline/lessons/07-cascaded-qc-and-cleaning-gates.html) | 怎样花一半 GPU 账单拦掉 60% 脏数据，同时绝不误删原始资产？ | ch07 · DP19–DP21 |
| 08 | [子任务分割、事后分层标注与人类视频伪标签工厂](https://wikieden.github.io/embodied-data-pipeline/lessons/08-subtask-segmentation-and-pseudo-labels.html) | 长轨迹怎么精准切原子技能？头戴无动作视频怎样炼出伪标签？ | ch08 · DP22–DP24 |
| 09 | [向量去重、四轴多样性再平衡与防评测泄漏](https://wikieden.github.io/embodied-data-pipeline/lessons/09-dedup-rebalancing-and-leakage-guard.html) | 头部任务占 60% 怎么拉平？怎样堵死评测集近重复泄漏？ | ch09 · DP25–DP27 |

### 第四部分：模型配方、缩放闭环与评测审计

| 章 | 标题 | 核心问题 | 代码与卡片 |
|---|---|---|---|
| 10 | [数据怎么喂模型：业界预训练配方分歧与收敛](https://wikieden.github.io/embodied-data-pipeline/lessons/10-industry-recipes-and-data-model-tiers.html) | 五大头部团队路线分歧背后，哪五条数据与档位铁律已收敛？ | ch10 · DP28–DP30 |
| 11 | [配比律、缩放拟合器与四阶段训练及真机回流](https://wikieden.github.io/embodied-data-pipeline/lessons/11-mixing-laws-scaling-fitter-and-fleet-loop.html) | 无本体掺多少最划算？下一笔采集预算该投向哪一轴？ | ch11 · DP31–DP33 |
| 12 | [评测协议、厂商数字审计与开源数据生态总复盘](https://wikieden.github.io/embodied-data-pipeline/lessons/12-eval-audit-and-ecosystem.html) | 20 次测试涨 10 pp 能信吗？怎样审厂商战报与开源许可证？ | ch12 · DP34–DP36 |

### 第五部分：灵巧手与模型适配专篇

| 章 | 标题 | 核心问题 | 代码与卡片 |
|---|---|---|---|
| 13 | [灵巧手构型、传动非线性与接触阻抗控制](https://wikieden.github.io/embodied-data-pipeline/lessons/13-dexterous-hand-hardware-and-control.html) | 回差放大为何让纯位置控制必翻车？1 kHz 饱和阻抗怎么护硬件？ | ch13 · DP37–DP39 |
| 14 | [灵巧手数据采集、对捏重定向与专属质检门](https://wikieden.github.io/embodied-data-pipeline/lessons/14-dexterous-data-collection-and-qc.html) | 直接拷关节角为何留 9 mm 缝？被动轴禁进掩码与双杀 QC 怎么做？ | ch14 · DP40–DP42 |
| 15 | [灵巧手跨本体模型适配与触觉闭环后训练](https://wikieden.github.io/embodied-data-pipeline/lessons/15-dexterous-model-adaptation-and-rl.html) | 均匀 MSE 为何淹没指尖梯度？L0–L3 配方与高频残差 RL 怎么破接触顶？ | ch15 · DP43–DP45 |
| 16 | [灵巧手仿真评测：接触物理失真、迟滞注入与探针校准](https://wikieden.github.io/embodied-data-pipeline/lessons/16-dexterous-sim-eval-and-calibration.html) | 五指仿真 90% 真机 20% 假在哪？怎么注入迟滞并过排序探针？ | ch16 · DP46–DP48 |
| 17 | [灵巧手真机评测协议：分阶段进度、力安全与百次热衰减](https://wikieden.github.io/embodied-data-pipeline/lessons/17-dexterous-real-world-eval-protocol.html) | 怎么用四阶进度、力安全、配对 McNemar 与百次热衰减做工业验收？ | ch17 · DP49–DP51 |

### 第六部分：远程介入、标杆路线与平台落地实战

| 章 | 标题 | 核心问题 | 代码与卡片 |
|---|---|---|---|
| 18 | [远程介入、渐进式自主定档与车队坐席调度](https://wikieden.github.io/embodied-data-pipeline/lessons/18-remote-intervention-and-progressive-autonomy.html) | 跨网 RTT 超 150 ms 怎么降级？`1:N` 坐席怎么算账？T0–T2 怎么晋降档？ | ch18 · DP52–DP54 |
| 19 | [片段级挖掘、跨源合成与三分支回流诊断闭环](https://wikieden.github.io/embodied-data-pipeline/lessons/19-mining-synthesis-and-diagnostic-loop.html) | 为什么去重向量搜不了动作？合成成本线在哪？失败反查怎么分三路？ | ch19 · DP55–DP57 |
| 20 | [数据采集方案应用：五件套配型、七因子约束与多场景落地全案](https://wikieden.github.io/embodied-data-pipeline/lessons/20-collection-scheme-applications.html) | 末端换代怎么保数据？商业柔顺站点与家庭场景怎样配型并按数据门演进？ | ch20 · DP58–DP60 |
| 21 | [NVIDIA GR00T 2 数据路线全拆解：Human-1M、开源硬件三件套与 X-Adapt](https://wikieden.github.io/embodied-data-pipeline/lessons/21-nvidia-groot2-data-pipeline.html) | 10 万小时开源 `Human-1M-100K`、三件开源采集硬件和 X-Adapt 怎么打通零遥操迁移？ | ch21 · DP61–DP63 |
| 22 | [终章：机器人公司自建数据平台考量 与 快速起手模型捷径和开源工具箱](https://wikieden.github.io/embodied-data-pipeline/lessons/22-building-company-platform-and-fast-start.html) | 自建数据平台哪些必自研、哪些借开源？30–90 天快速训出真机模型有哪些捷径与现成商用资产？ | ch22 · DP64–DP66 |

- [附录 · 缩写与术语表](https://wikieden.github.io/embodied-data-pipeline/lessons/appendix-glossary.html)
- [复习卡片（DP01–DP66）](https://wikieden.github.io/embodied-data-pipeline/review.html)
- 每章对照代码与 Colab Notebook
- [交互动画目录](https://wikieden.github.io/embodied-data-pipeline/animations/index.html)

## 联系与合作

欢迎来信：<wikieden@gmail.com>。可以合作的方向：

- 讲义勘误与建议
- 课程 / 企业内训
- 内容合作与转载授权
- 赞助本系列持续更新

赞助请发邮件联系。

---

本仓库由私有学习仓库里的脚本 `tools/publish-transformer/build.py` 自动生成，内容摘自讲义目录，不要直接修改这里的文件。
