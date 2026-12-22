# PawFund — 把可爱的瞬间，变成第二次机会

[English](README.md) · **简体中文**

**一个面向 PetFinder.my、动物收容所与个人救助者的低成本 AI 数字募款系统**，为 Kaggle 黑客松 [PetFinder.my · AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) 而建。

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed)
[![代码许可](https://img.shields.io/badge/Code-MIT-173F35)](LICENSE)
[![文档许可](https://img.shields.io/badge/Docs-CC%20BY%204.0-F26B4D)](LICENSE-DOCS)

![PawFund 封面](submission/cover.png)

## 项目当前状态

| 交付项 | 状态 |
| --- | --- |
| 可运行的 Flask 应用 + 已训练模型 | ✅ 已在本仓库，安装依赖后可完全离线运行 |
| 公开 Kaggle Notebook | ✅ [zikuanqi/pawfund-validation-notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) — 已运行完成，`Notebook check passed` |
| 配套 Kaggle 数据集 | ✅ [zikuanqi/pawfund-processed](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed) — 公开，已脱敏的评估缓存 |
| GitHub 仓库 | ✅ 即本仓库：[zikuanqi/PawFund](https://github.com/zikuanqi/PawFund) |
| Kaggle 提交素材 | ✅ Writeup、Notebook、封面、截图、视频与元数据均在 [`submission/`](submission/) |
| 在线 Demo 链接 | ⏳ 待部署 — 见 [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) |
| YouTube 演示视频链接 | ⏳ 待上传 — 视频与文案已在 [`submission/`](submission/) 准备好 |
| Kaggle Writeup 正式提交 | ⏳ 未提交 — 需参赛者本人在竞赛页点击 Submit |

> **模拟声明。** 结算、捐款收据、赞助商配捐池和筹款项目路由均为**模拟**：不收集银行卡信息，不发生真实扣款。演示用救助宠物来自历史 starter 数据的少量署名样本，**不是 PetFinder.my 当前在架列表**。公开配套数据集只包含匿名 OOF 预测、汇总统计、指标、合成日志和去标识化项目配置，**不含原始数据行、姓名、描述、图片、RescuerID 或 PetID**。

---

## 目录

1. [PawFund 是什么](#1-pawfund-是什么)
2. [产品闭环](#2-产品闭环)
3. [界面截图](#3-界面截图)
4. [系统架构](#4-系统架构)
5. [机器学习与验证](#5-机器学习与验证)
6. [成本与单位经济模型](#6-成本与单位经济模型)
7. [安全、隐私与负责任的 AI](#7-安全隐私与负责任的-ai)
8. [快速开始](#8-快速开始)
9. [部署](#9-部署)
10. [复现实验结果](#10-复现实验结果)
11. [项目结构](#11-项目结构)
12. [测试](#12-测试)
13. [Kaggle 提交包](#13-kaggle-提交包)
14. [局限与后续计划](#14-局限与后续计划)
15. [许可、致谢与声明](#15-许可致谢与声明)

---

## 1. PawFund 是什么

PetFinder.my 已收录 **23 万+ 只动物**，帮助约 **8.9 万次领养**，服务 2.8 万名救助者与收容所。但救助本身很花钱：粮食、疫苗、绝育和医疗账单往往由个人救助者自掏腰包；而一个孤零零的“Donate Now”按钮，很难让人产生捐款的冲动。

PawFund 把人们本来就喜欢的瞬间——一张可爱的宠物照片、一次分享、一点每日打卡——变成温和、可追溯的募款闭环：

1. **创造**：把照片变成个性化数字收藏卡 **Pawtrait**，同时预测照片吸引力。
2. **分享**：朋友加入 **Packs**，把微小行动变成排行榜上的 **Paws**。
3. **给予**：结合访问情境的建议捐款额、透明的赞助商配捐和模拟收据。
4. **分配**：用公开、可解释的 **Smart Pool** 算法把有限预算分给更需要支持的筹款项目。

这些模型是真正在干活的，而且**单次推理成本近乎为零**：请求路径中没有 LLM、没有图像生成 API、不需要 GPU、没有付费推理服务。项目是一个**可运行的原型**，强调诚实验证与清楚标注的模拟环节，而不是已经上线的支付平台。

### 谁付钱？钱怎么到受助方？

| 来源 | 为什么付费 | 演示中的行为 | 生产环境设计 |
| --- | --- | --- | --- |
| 捐款人 | 数字礼物（RM10/20/30/50）与 Pawtrait Plus（RM12） | 写入模拟账本并生成收据；每笔模拟金额 100% 映射到所选救助项目 | PetFinder.my 现有持牌支付网关；展示手续费，可选捐款人补足；向已验证的救助项目拨付 |
| 本地赞助商 | 配捐池 / 社区好感 | 虚构品牌 `Kopi & Kin Café`、`The Good Boy Bakery`；代码中强制单笔与资金池上限 | 书面赞助协议、按期对账；不暗示真实品牌背书 |
| 救助者 / 收容所 | 免费使用档案和卡片工具 | 免费；演示中无真实拨付 | 审核入驻、向审核通过的筹款项目或兽医诊所拨款 |

**本版本不涉及真实资金流转。** 应用不会收集银行卡字段；每个收据和结算页面都有醒目的“Simulated · no charge”标记。

---

## 2. 产品闭环

- **Pawtrait Studio（`/`、`/studio/<pet_id>`）**：选择演示救助宠物或上传自己的宠物照片。**PawAppeal** 预测照片吸引力（1–100）并给出实用拍摄建议；**Pawsonality** 用透明模板生成性格标签与原型；浏览器 **Canvas** 引擎绘制 1080×1350 的四种配色卡片。免费下载；模拟 **Pawtrait Plus**（RM12）解锁 2160×2700 4K 导出。
- **Packs & Paws（`/packs`）**：分享、每日制卡、加入 Pack、模拟捐款均可获得 Paws。有每周排行榜、连续打卡、每日上限、切换 Pack 不重复计分，以及模拟赞助商配捐池。Paws 只是趣味积分，不是钱，不可兑现。
- **Rescue Radar（`/radar`）**：按 **RescueTriage** 估计的“等待 3 个月以上概率”对演示宠物排序。它是给救助者决定“先帮谁改善照片 / 多分享 / 给支持”的辅助信号，**从不是给领养人的判决**。
- **GiveWise（Studio 捐款面板）**：基于访问情境（用户分群、渠道、照片吸引力、等待风险、亲和度、是否有配捐、连续天数、历史捐赠、设备、周末）在四个预批准金额中建议一个。四个按钮始终可选；没有倒计时、内疚营销或“个性化最低金额”。
- **Smart Pool（`/allocator`）**：每个活跃筹款项目先给 RM40 公平保底，再按边际收益 `priority × Δlog(1 + RM/25)` 每次加 RM5，直至需求上限。页面展示与均分的对比、加权效用以及“为什么排在这里”的解释。
- **How it works（`/about`）**：信任页面，集中展示模型卡、验证、成本假设、支付路径与安全说明。

---

## 3. 界面截图

| 首页 | Pawtrait Studio |
| --- | --- |
| ![首页](submission/screenshots/01-home.png) | ![Studio](submission/screenshots/02-studio.png) |

| 模拟收据 | Packs |
| --- | --- |
| ![收据](submission/screenshots/03-impact.png) | ![Packs](submission/screenshots/04-packs.png) |

| Smart Pool | Rescue Radar |
| --- | --- |
| ![Smart Pool](submission/screenshots/05-smart-pool.png) | ![Rescue Radar](submission/screenshots/06-rescue-radar.png) |

![模型与验证页面](submission/screenshots/07-about-models.png)

更多素材——1600×900 封面、整页长图、独立 Pawtrait 卡片、**2:42** 原创配乐演示视频（无人声）与场景字幕——都在 [`submission/`](submission/)。

---

## 4. 系统架构

```mermaid
flowchart LR
    U[访客 / 捐款人] -->|上传照片或选演示宠物| F[Flask 应用<br/>Waitress · SQLite]
    F --> C[PawAppeal<br/>MobileNetV3-Large → PCA + 统计特征<br/>LightGBM + Ridge]
    F --> T[RescueTriage<br/>LightGBM + 文本 Ridge 融合<br/>分组 OOF 验证]
    F --> G[GiveWise<br/>逻辑回归转化 × Ridge 金额<br/>24 个特征，4 档建议]
    F --> A[Smart Pool<br/>纯 Python 贪心分配器]
    F -->|SQLite| L[(users · packs · events<br/>donations · uploads)]
    C -->|照片吸引力| UI[Pawtrait / Canvas 卡片]
    T -->|等待风险| R[Rescue Radar]
    G -->|建议金额| D[模拟捐款]
    U -->|分享、加入、制卡| P[Packs 与 Paws]
    D -->|收据 / 账本| L
    G -->|期望收益| S[Smart Pool 优先级]
```

**运行时：** Python 3.11 · Flask 3.1 · Waitress · SQLite · Jinja 模板 · 无依赖 JavaScript · 自托管字体。  
**机器学习：** scikit-learn、LightGBM、NumPy、pandas；PyTorch/torchvision 仅用于冻结的 MobileNetV3-Large 推理。**运行时无任何外部 API 请求。**

**存储：** 一个 SQLite 文件 + 按会话保存的上传图片。上传图片会重编码为 JPEG（去 EXIF、存储最长边 1600 px、源图最长边 9000 px、请求上限 8 MB），永不公开展示。演示数据库和上传文件被 git 忽略。

---

## 5. 机器学习与验证

所有主要结果都来自可复现流程和公开 Kaggle Notebook。完整指标、混淆矩阵、子组诊断、置信区间、消融图与模型卡见 [`reports/VALIDATION.md`](reports/VALIDATION.md)、[`reports/MODEL_CARDS.md`](reports/MODEL_CARDS.md) 和 [`notebooks/petfinder_ai_fur_good.ipynb`](notebooks/petfinder_ai_fur_good.ipynb)。

### RescueTriage — 领养等待风险分诊

- **数据：** 14,993 条 PetFinder.my Adoption Prediction 历史标记档案（`AdoptionSpeed` 0–4：同周 → 6 个月以上/未被领养），58,311 张照片，14,442 份情感分析文档；341 条档案无第一张照片，使用零图像嵌入 + `has_photo` 标记。
- **输入：** 宠物属性（物种、年龄、品种、性别、颜色、体型、毛长、疫苗、驱虫、绝育、健康、数量、费用、州属、照片/视频数量）、描述长度与关键词、8 个 Google 情感汇总特征、rescuer/品种/州属频次、TF-IDF（word 1–2 gram，3.2 万词表）→ 48 维 SVD、冻结 MobileNetV3-Large 1280 维嵌入 → PCA 48，以及 11 个低层照片统计量。
- **模型：** 表格 / 表格+文本 / 多模态三个 LightGBM 回归器；TF-IDF Ridge 文本模型；5 类 LightGBM 的期望序数值作为融合输入；以单纯形权重融合，权重与 4 个序数阈值都用 cross-fitted 方式评估。
- **验证：** 按 `RescuerID` 分组的 `StratifiedGroupKFold(5)`，同一 rescuer 不会同时出现在训练和验证折；阈值与融合权重在另一套 rescuer 分组切分上拟合。比随机 shuffle 更严格，更接近原竞赛“测试集 rescuer 不重合”的场景。
- **结果：** 嵌套阈值下 **QWK 0.415**，准确率 **0.378**，macro-F1 **0.314**；最佳单模型为多模态 LightGBM **QWK 0.402**；表格 LightGBM 基线 **0.384**。
- **误差分析：** 多数错误发生在相邻等待档（1↔2、2↔3、3↔4）；稀有的同周领养类（2.7%）最难。子组 QWK：狗 0.426、猫 0.394、幼宠 0.326、老年宠物 0.452（小样本组不确定度大）。标签是观察数据，好照片可能只是相关，并非更快领养的原因。

### PawAppeal — 照片吸引力

- **数据：** 9,912 张 Pawpularity 照片，1–100 分 + 12 个构图 flags。线上模型只使用新上传照片可获得的输入：MobileNetV3-Large ImageNet 嵌入（PCA 128）+ 11 个确定性图像统计量，**不需要人工 flags**。
- **模型：** 原始嵌入的 LightGBM 与 Ridge 按约 0.767 / 0.233 融合；带 flags 的“full”版本仅用于消融与理解。
- **验证 / 结果：** 共享 5 折 CV，**RMSE 18.50** vs 均值基线 **20.59**；MAE 13.64；R² 0.192；带 flags 版本 18.46。误差在高吸引力尾端变大（五分位 RMSE 12.8 → 25.3）。
- **局限：** Pawpularity 是带噪声的页面浏览代理，不等于动物福利；产品只把分数当作估计，并配一条实用拍摄建议，绝非判决。

### GiveWise — 情境化建议金额（合成基准）

- **为何是合成数据：** starter 数据没有真实捐款日志。有文档的模拟器（`src/pawfund/synthetic.py`，seed 2027，**20 万次会话**）显式生成分群、渠道、照片吸引力、等待风险、亲和度、赞助商配捐、连续天数、历史捐赠、设备、周末和随机建议金额效应。RM25 基准转化率约 6%。
- **模型：** 带显式“建议金额 × 情境”交互项的可解释逻辑回归 + 对 log 金额的 Ridge（含 smearing）。每个金额的期望收益 = 预测转化率 × 预测金额。同时报告 LightGBM 基线校准结果。
- **验证：** 80/20 会话 holdout，统一记录倾向概率（1/4）。Brier **0.0561**（LightGBM 基线 0.0565），log-loss **0.2183**（0.2207）；转化条件下平均金额预测 RM23.65 vs 实际 RM23.79。
- **策略结果：** DR **RM1.770/session**；较固定 RM30 **+10.5%**，较最佳固定 RM50 **+2.9%**。两者 **95% 自助法区间都包含 0**。在模拟器已知的 DGP 上，策略达到 oracle 的 99.9%。选择分布：RM20 4.7%、RM30 47.3%、RM50 48.1%。
- **诚实提醒：** 这是模拟决策基准，**不是对真实捐款人的效果证据**；在生产中调整真实建议金额前必须做在线随机化试点。

### Smart Pool — 预算部署

- **公式：** priority = 0.62 × RescueTriage 等待风险 + 0.23 × (1 − 照片吸引力/100) + 0.15 × 项目紧迫度。以 RM5 为步长，依据边际 `priority × Δlog(1 + RM/25)` 分配，每个活跃项目 RM40 公平保底，且不超过各自需求。
- **默认 RM800 示例：** 加权效用 **5.625** vs 均分 **5.604**（+0.4%），预算全部使用。单元测试覆盖可行性、保底和预算单调性。它是透明的规划启发式，不是因果影响估计。

---

## 6. 成本与单位经济模型

以下是规划假设，不是审计过的成本。一个小型常驻 CPU 实例 + SQLite；请求路径没有按次付费 API。**1,000 月活用户**时：

| 情景 | 月成本 | 建模募款 | 成本占募款比例 | 盈亏平衡月活用户 |
| --- | ---: | ---: | ---: | ---: |
| 低 | RM32.60 | RM248 | 13.2% | 131.5 |
| **基准** | **RM25.36** | **RM1,428** | **1.8%** | **17.8** |
| 高 | RM28.48 | RM2,640 | 1.1% | 10.8 |

- 基准假设：4.0% 礼物转化 × 平均 RM31.20，1.5% Pawtrait Plus 附加率 × RM12；主机 RM25/月，推理约 RM0.06/千用户，存储 RM0.30。
- 10,000 月活时，用 RM60.90 的更大实例对应 RM14,280 建模募款，仅占 0.43%。
- **Pawtrait 导出（含 4K）都在访客浏览器完成**，额外渲染不产生服务器图像生成成本。
- 完整表格：[`reports/unit_economics.csv`](reports/unit_economics.csv)、[`reports/COST_AND_SAFETY.md`](reports/COST_AND_SAFETY.md)、假设脚本 [`scripts/cost_model.py`](scripts/cost_model.py)。

---

## 7. 安全、隐私与负责任的 AI

- **支付：** 无真实支付字段与扣款；服务端金额白名单（RM10/20/30/50），Plus 价格由服务端固定，礼物幂等 token，Premium 去重，单会话演示上限 RM500，赞助商单笔和资金池上限，支付与上传限流。
- **Web：** POST 均有 CSRF token；严格 CSP；`X-Frame-Options: DENY`；`nosniff`；无第三方脚本或像素；自托管字体；`X-Robots-Tag: noindex`。
- **反滥用：** 上传/支付蜜罐字段 + 最小停留时间；Paws 全部服务端计算，每日上限；分享奖励每天最多 3 次；每天只能加入一次；事件幂等。
- **上传：** 最大 8 MB，仅 JPEG/PNG/WebP；Pillow 校验并重编码；最小 160 px、源图最大 9000 px；去 EXIF；随机文件名；同一用户按 SHA-256 去重；永不公开展示；不做人脸识别。
- **隐私：** 无登录、无邮箱、无真实捐款人数据；session cookie 仅含随机 UUID 与 CSRF nonce；完整演示数据库只在本地（git 忽略）。见 [`docs/DATA_CARD.md`](docs/DATA_CARD.md)。
- **数据规则：** 从未查询或抓取 PetFinder.my 在线网站/应用/生产接口。starter 数据遵循原条款；公开缓存已脱敏（无原始 starter 行/图像/标识符）。演示用 12 只历史宠物图片带署名，名称和描述有编辑，见 [`app/static/demo/pets/CREDITS.md`](app/static/demo/pets/CREDITS.md)。
- **负责任的模型使用：** 等待风险只用于分诊；GiveWise 保留四个可选项，没有黑暗模式；合成基准结果附有不确定度和局限说明；公开 Notebook 同时呈现结果与局限。

---

## 8. 快速开始

### 环境要求

- Python **3.11+**（已在 Windows 11、Python 3.11.7、纯 CPU 环境测试）
- `pip`，依赖安装约需 2 GB 磁盘（PyTorch CPU 是最大项）
- 运行 Demo 不需要 Kaggle 账号，也不需要联网

```powershell
# Windows PowerShell
cd D:\kaggle\petfinder-ai-fur-good
python -m pip install -r requirements-dev.txt
python app\app.py

# 健康检查:
# http://127.0.0.1:5000/healthz -> {"ok": true, ...}
# 打开:
# http://127.0.0.1:5000/
```

或者使用 Docker（监听 7860 端口）：

```powershell
docker build -t pawfund-demo .
docker run --rm -p 7860:7860 pawfund-demo
# 打开 http://127.0.0.1:7860/healthz
```

可选环境变量：

| 变量 | 默认 | 用途 |
| --- | --- | --- |
| `PAWFUND_SECRET_KEY` | 生成到 `app/.secret_key` | Flask session 签名密钥；生产请设置 |
| `PAWFUND_DB` | `app/data/pawfund.db` | SQLite 路径 |
| `PAWFUND_UPLOADS` | `app/static/uploads` | 上传目录 |
| `PAWFUND_HOST` / `PAWFUND_PORT` | `127.0.0.1` / `5000`（或 `$PORT`） | 绑定地址/端口 |
| `PAWFUND_USE_WAITRESS` | `1` | 使用 Waitress 而非 Flask 开发服务器 |

**30 秒演示路径：** 首页 → 选一只救助宠物 → 查看 Pawtrait → 切换配色 → 滚动到捐款面板 → 选 RM30 → 模拟礼物 → 收据 → Packs 输入 `CAMPUS` → Smart Pool 拖动滑杆 → About。

---

## 9. 部署

带冒烟测试的详细步骤见 [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)。仓库包含：

| 目标平台 | 文件 | 说明 |
| --- | --- | --- |
| Hugging Face Docker Space | `Dockerfile` | 监听 7860，`/healthz`；默认文件系统临时，用于演示足够 |
| Render | `render.yaml` | Docker 服务、`/data` 持久盘、`/healthz` |
| Fly.io | `fly.toml` | 修改 app 名/区域，创建 `pawfund_data` 卷，设置 secret 后部署 |
| 任意 Python 主机 | `requirements.txt`、`Procfile` | `python app/app.py` 读取 `$PORT` |

部署后先确认 `GET /healthz`，再用全新浏览器走一遍 30 秒路径，然后把 [`submission/writeup.md`](submission/writeup.md) 与 [`submission/youtube_metadata.md`](submission/youtube_metadata.md) 的 `[PUBLIC_DEMO_URL]` 换成真实 URL。

---

## 10. 复现实验结果

### 原始数据（仅重训需要；不在 Git 中）

starter 归档较大且不能在此再分发：请放到 `data/raw/competition/extracted/` 下的 `petfinder-adoption-prediction/` 与 `petfinder-pawpularity-score/`。

```powershell
kaggle competitions download -c petfinder-ai-fur-good -p data\raw\competition
# 将 petfinder-ai-fur-good.zip 解压到 data\raw\competition\extracted\
```

### 一条命令（20 线程 CPU 约 25–35 分钟；冻结 CNN 嵌入耗时最多）

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts\run_all.py --resume
python -m pytest -q
python app\app.py
```

各步骤（都在 [`scripts/`](scripts/)）：

| 步骤 | 脚本 | 输出 |
| --- | --- | --- |
| 1 | `build_tabular_features.py` | 工程化领养特征 + 情感文本表 |
| 2 | `extract_embeddings.py --dataset both --threads 16` | 冻结 MobileNetV3-Large 嵌入（1280 维） |
| 3 | `build_image_stats.py` | 11 个确定性照片统计 |
| 4 | `export_embedder.py` | 离线 `mobilenet_v3_large_embedder.pt` 权重 |
| 5 | `train_giving.py` | GiveWise 合成试点与策略指标 |
| 6 | `train_appeal.py` | PawAppeal 模型与指标 |
| 7 | `train_adoption.py` | RescueTriage 融合、OOF 与指标 |
| 8 | `cost_model.py` | 单位经济表 |
| 9 | `build_demo_data.py` | 12 只精选演示宠物、筹款项目、站点摘要 |
| 10 | `make_figures.py`、`make_reports.py` | 图表、`VALIDATION.md`、模型卡、成本/安全文档 |
| 11 | `package_processed.py`、`build_notebook.py` | 脱敏 Kaggle 缓存 + 公开 Notebook 源码 |
| 12 | `make_screenshots.py`、`make_cover.py`、`make_music.py`、`make_video.py` | 图库、封面、原创配乐、场景字幕、2:42 视频 |
| 13 | `check_submission.py` | 提交预检 |

环境/版本快照：[`reports/environment.txt`](reports/environment.txt)。随机种子：CV/PCA 42，合成试点 2027，演示播种捐款 11。

**主要证据文件**

- [`reports/VALIDATION.md`](reports/VALIDATION.md) — 指标、混淆矩阵、子组误差、策略区间与局限
- [`reports/adoption_metrics.csv`](reports/adoption_metrics.csv)、[`adoption_spec.json`](models/adoption_spec.json)，以及 [`submission/pawfund-processed.zip`](submission/pawfund-processed.zip) 中的匿名 OOF 预测（已去除 PetID）
- [`reports/appeal_metrics.csv`](reports/appeal_metrics.csv)、[`appeal_metrics.json`](reports/appeal_metrics.json)
- [`reports/giving_metrics.json`](reports/giving_metrics.json)、[`giving_policy_comparison.csv`](reports/giving_policy_comparison.csv)、[`giving_logit_coefs.csv`](reports/giving_logit_coefs.csv)
- [`reports/figures/`](reports/figures/) — 模型对比、混淆矩阵、校准、策略与误差尾图
- [`reports/kaggle_publish_receipt.json`](reports/kaggle_publish_receipt.json) + [`reports/kaggle_notebook_run.log`](reports/kaggle_notebook_run.log) — 已发布 Notebook/数据集的验证记录

---

## 11. 项目结构

```text
petfinder-ai-fur-good/
├─ app/                         Flask 演示应用（模板、静态 CSS/JS、自托管字体）
│  ├─ app.py                    路由、SQLite 账本、Packs、安全防护、上传处理
│  ├─ data/                     demo_pets.json、demo_selection.json、campaigns.json
│  ├─ templates/                base、index、studio、radar、packs、allocator、receipt、about、error
│  └─ static/
│     ├─ style.css、main.js     UI、交互、预算滑杆
│     ├─ pawtrait.js            浏览器端 1080×1350 / 4K Canvas 渲染器
│     ├─ fonts/                 Fraunces + DM Sans（SIL OFL）本地 woff2
│     └─ demo/pets/             12 张署名演示图片 + CREDITS.md
├─ src/pawfund/                 可复用 ML 代码：特征、CNN、appeal、giving、分配器、性格文案
├─ scripts/                     训练、评估、打包、截图、原创配乐、视频、预检
├─ models/                      已训练模型、规格、离线 MobileNetV3 状态
├─ notebooks/                   petfinder_ai_fur_good.ipynb（已执行的 20 单元格验证 Notebook）
├─ reports/                     验证、模型卡、成本/安全、图、指标、发布回执
├─ submission/                  Kaggle 素材：writeup、封面、截图、视频、字幕、元数据、清单
├─ docs/                        部署、数据卡、竞赛官方页面存档
├─ tests/                       端到端测试（Flask + 策略 + 分配器）
├─ Dockerfile、render.yaml、fly.toml、Procfile
├─ requirements*.txt
├─ LICENSE（MIT）、LICENSE-DOCS（CC BY 4.0）
└─ README.md、README.zh-CN.md
```

被忽略、**不会推送**：`data/raw/`（约 6 GB starter 数据）、`data/processed/`（约 150 MB 缓存）、运行时 SQLite/上传文件、`.secret_key`、`kaggle_upload/` 暂存目录和整仓重复 zip。小的脱敏 [`submission/pawfund-processed.zip`](submission/pawfund-processed.zip)（约 9.3 MB）**已包含**，因为 Kaggle Notebook 需要它。

---

## 12. 测试

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m pytest -q
```

上次本地记录：**9 通过，1 条 Pillow 良性警告，3:42**（当时 CPU 还跑着其他任务，通常更快）。测试覆盖：

- 公共页面与 `/healthz`；安全响应头/CSP；POST 必须带 CSRF
- 分配 API、预算可行性、与均分的效用对比、预算单调性
- 加入 Pack / Paws / 排行榜状态
- 模拟捐款：停留时间防护、成功、幂等重放、服务端金额校验
- Pawtrait Plus 解锁与 4K 状态
- 上传：MIME/图片校验、去 EXIF、最大尺寸、非法字节
- 每日分享 Paws 上限与未知事件拒绝
- AskPolicy 与分配器单元检查

发布前的额外检查：所有页面浏览器控制台无错误；390 px 移动端无横向溢出；Notebook 本地与 Kaggle 均零 error 输出；`scripts/check_submission.py` → `RESULT: PASS`。Notebook 运行日志保存在 [`reports/kaggle_notebook_run.log`](reports/kaggle_notebook_run.log)。

---

## 13. Kaggle 提交包

Kaggle 所需的全部素材都在 [`submission/`](submission/) 与 [`notebooks/`](notebooks/)：

| 项目 | 位置 / 状态 |
| --- | --- |
| Kaggle Writeup（1,097 词，上限 1,500） | [`submission/writeup.md`](submission/writeup.md) — Notebook 与 GitHub 链接已填；**还差 `[PUBLIC_DEMO_URL]`、`[YOUTUBE_URL]` 两个真实链接** |
| 表单可复制字段 | [`submission/writeup_form_fields.md`](submission/writeup_form_fields.md) |
| 公开 Notebook（✅ 已发布） | [Kaggle Notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) · 源码 [`notebooks/petfinder_ai_fur_good.ipynb`](notebooks/petfinder_ai_fur_good.ipynb) |
| 配套数据集（✅ 公开、已脱敏） | [Kaggle Dataset](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed) · 本地 [`submission/pawfund-processed.zip`](submission/pawfund-processed.zip) |
| 封面（1600×900） | [`submission/cover.png`](submission/cover.png) |
| 7 张必需截图 + 额外图 | [`submission/screenshots/`](submission/screenshots/) |
| 演示视频（2:42，≤3 分钟；原创配乐、无人声） | [`submission/demo_video.mp4`](submission/demo_video.mp4) + [`demo_video.srt`](submission/demo_video.srt) + [`video_captions.json`](submission/video_captions.json) |
| YouTube 标题/简介/章节/标签 | [`submission/youtube_metadata.md`](submission/youtube_metadata.md) |
| 分步提交清单 | [`submission/SUBMISSION_CHECKLIST.md`](submission/SUBMISSION_CHECKLIST.md) |
| 自动预检 | `python scripts/check_submission.py` |

### 仍需参赛者完成

1. **部署在线 Demo** — 按 [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)，确认 `/healthz`，把 URL 填入 Writeup 与 YouTube 简介的 `[PUBLIC_DEMO_URL]`。
2. **上传视频到 YouTube**（公开或 Unlisted，不要 Private），使用 [`submission/youtube_metadata.md`](submission/youtube_metadata.md) 与字幕，把链接填入 `[YOUTUBE_URL]`。
3. **在 Kaggle 提交 Writeup** — 标题与正文用 `writeup.md`，Project Files 附加已公开 Notebook，Media Gallery 上传封面、截图与视频，填写在线 Demo 与 GitHub 链接，**点击 Submit**（仅保存草稿不算）。
4. 保持 Demo、Notebook、数据集、仓库与视频在线直到评审结束。截止时间：**2027-02-28 23:59 UTC**（北京时间 2027-03-01 07:59）。

**关于配套数据集：** Kaggle 会自动把上传的 `.csv.gz` 表格转成普通 `.csv`，所以数据集页面显示 `adoption_oof.csv`、`appeal_oof.csv`、`donations_synthetic.csv`。Notebook 同时兼容 `.csv.gz` 与 `.csv`，在 Kaggle 上已零错误运行完成。数据集只包含匿名 OOF 预测（去除 PetID）、汇总统计、指标、合成日志、去标识化项目配置和成本表。

---

## 14. 局限与后续计划

- **演示数据是经过筛选的历史数据**，不是有代表性的当前样本；等待风险只是分诊辅助，不是对某只动物命运的预测。
- **AdoptionSpeed 标签粗糙且是观察性的**；真实收容所运营需要更丰富的医疗/行为记录。
- **PawAppeal** 是弱到中等的预测器（R² ≈ 0.19），Pawpularity 是页面浏览代理；只能作为提示，不能做福利决策。
- **GiveWise 是合成的**，真实捐款人行为会不同；需预注册的随机化试点，并设置投诉、退款、长期留存等护栏。
- **Smart Pool** 的优先级是示例性组合；真实成本须由收容所/救助者核实。
- **生产化缺口：** 真实支付网关（PCI/webhooks/退款）、救助者 KYC/审核、拨款与对账、多 worker 持久限流、备份、数据保留/导出/删除政策、DPIA 与法律审查。
- **后续：** 部署公开 Demo → YouTube 演示 → 提交 Kaggle Writeup → 在线试点并重新校准模型、补充收容所运营功能。

---

## 15. 许可、致谢与声明

- **代码：** MIT — 见 [`LICENSE`](LICENSE)，版权归 Zikuan Qi / PawFund contributors。
- **文档、原创图表、卡片文案和评估输出：** CC BY 4.0 — 见 [`LICENSE-DOCS`](LICENSE-DOCS)。
- **Starter 数据：** PetFinder.my Adoption Prediction 与 Pawpularity 数据集（via Kaggle）仍遵循原竞赛条款；本仓库未重新许可或分发原始数据。演示图片是少量署名历史样本；演示中的名称与描述为简洁和去除联系方式做过编辑。
- **预训练权重/字体：** MobileNetV3-Large ImageNet 权重经 `torchvision`（BSD）；Fraunces 与 DM Sans 来自 Google Fonts（SIL OFL，自托管）。
- **使用了 AI 编程辅助**。所有结果和陈述都在本地实际执行、核对与复现；合成与模拟部分均有明确标注。
- **从未查询或抓取 PetFinder.my 在线网站、应用或生产接口。**
- 竞赛规则与要求存档：[`docs/official_competition/`](docs/official_competition/)。Kaggle Notebook：[zikuanqi/pawfund-validation-notebook](https://www.kaggle.com/code/zikuanqi/pawfund-validation-notebook) · Kaggle Dataset：[zikuanqi/pawfund-processed](https://www.kaggle.com/datasets/zikuanqi/pawfund-processed)。

**English version:** see [`README.md`](README.md) for the full English documentation.
