# AgriDease

**皮层–海马体启发的病虫害视觉问答** · CoHi-ProtoAdapter + EA-RAG

AgriDease 先确定图像中的首选病虫害实体，再从农业知识图谱中筛选该实体的资料。冻结的 Qwen3-VL-8B-Instruct 根据原图、问题、首选实体和证据组织中文回答。程序另行返回检索记录，便于核查事实出处和限定条件。

**版本 v1.0.0** 固定 CoHi 强化实验 14 与实验 21 完整系统的核心代码。工作配置采用种子 17 的单模型、单视图 `k2_mix` 和单实体检索。没有启用生成器 LoRA、全库 BM25 或外部自动评审服务。

## 代码与复现范围

| 文件 | 用途 |
|---|---|
| `train_cohi.py` | 原始 CoHi14 训练代码，含图像编码器适配、专家路由、特征混合与分阶段损失 |
| `eval_cohi.py` | 同版本评估工具，复用训练模型定义，提供权重加载和图像变换 |
| `args14.json` | 三个种子的完整归档参数，路径相对于原运行目录 |
| `agridease.py` | 新整理的便携入口，串联全训练图库评分、EA-RAG 与本地生成 |
| `test_core.py` | 参数一致性、前向与梯度、双路评分、证据筛选测试 |
| `SHA256SUMS` | 发布文件的 SHA-256 清单 |

前三个文件与实验归档逐字节一致。原训练文件头及部分注释保留较早的冻结编码器说明，最终运行以生效代码和参数为准。训练端更新 CLIP 图像 Transformer 的 12 个块及适配器。推理时另加载一份原始冻结 CLIP。单独运行旧评估工具的默认检索逻辑与最终评分不同，使用本仓库的 `agridease.py` 获取双路融合结果。

仓库不包含训练图像、私有标签清单、知识库原文、权重、历史预测或服务器调度脚本。需要自行准备有权使用的输入。依赖清单用于搭建环境，未经原服务器环境逐包锁定。数据集下载地址：https://pan.baidu.com/s/1rNmboMONVGQD5iiOQTSbgg?pwd=7hw9 提取码: 7hw9 


## 安装与自检

建议 Linux、Python 3.11 或 3.12、Git。训练脚本使用 Linux 的 resource 接口。先按设备安装配套的 PyTorch 2.8.0 和 torchvision 0.23.0，完整问答入口要求支持 BF16 的 CUDA GPU。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_core
python agridease.py --help
sha256sum -c SHA256SUMS
```

测试使用合成输入，无需真实权重。发布前已核对三个种子的参数和实验 21 完整系统的 128 条历史提示文本。新入口的真实 GPU 端到端生成没有在本次代码整理中重跑。

## 输入约定

所有数据文件使用 UTF-8。建议 CSV 图像路径写成绝对路径，相对路径按运行目录解析。

| 文件 | 字段与约束 |
|---|---|
| train.csv、val.csv | `filepath,caption`，caption 是精确类别名 |
| prototype.csv | `disease_name,full_path`，每类从训练集按文件哈希排序选 5 张 |
| confusion.json | 类名到混淆邻居类名列表的映射，孤立类保留空列表 |
| gallery.csv | `full_path,disease_name`，仅含完整训练划分，原型和训练查询各出现一次 |
| kg.json | 已核对的事实对象数组，实体名与分类标签一致 |
| 权重 | OpenAI CLIP ViT-B/16 本地文件、可信 CoHi14 检查点、完整的本地 Qwen3-VL-8B-Instruct 目录 |

42 类共 15,036 张图像，训练、验证、测试分别为 10,519、1,509、3,008 张。训练原型 210 张，训练查询 10,309 张，两者互斥。社区图只由训练图像构建，用冻结 CLIP 的单位化类别中心执行余弦 DBSCAN，eps=0.03、min_samples=2，簇内两两相连，噪声类单独成组。归档配置为 19 个真实社区。这里要求提供预先构建的清单和社区图，不从验证或测试数据补齐图库。运行前自行核对图像哈希与内容组，路径唯一性检查无法排除近重复。

知识库每条记录的字符串字段为 `实体、关系、主张、宿主、器官、阶段、条件、层级、来源`。保留 id、URL、原文定位、来源版本和核验状态等元数据。只传入已通过审核的记录。鉴别题选取症状或形态鉴别，条件题选取发生条件，两类题均可使用鉴别细节与确认方法。题型由调用者给定。最多取 8 条、2,000 字符，缺少资料时保持证据为空。返回的 retrieved_facts 表示检索出处，不等同于每条生成语句都已核实。

## 训练与选模

```bash
python train_cohi.py --clip_weights weights/ViT-B-16.pt \
  --train_csv data/train.csv --val_csv data/val.csv \
  --prototype_csv data/prototype.csv --confusion_json data/confusion.json \
  --seed 17 --output_dir runs/run-17
```

分辨率 336，批次 128，100 轮。AdamW 适配头峰值学习率 0.001，最深视觉块 0.00005，向浅层逐层乘 0.85。按验证准确率选取 `best_model_by_acc.pth`。重复实验分别使用种子 17、43、83 和独立输出目录。切勿按测试集成绩选择权重。

路由器读取适配编码器特征，真实社区中最高分专家与向量门控读取皮层特征，虚拟簇不生成专家残差。推理时每条分支对每类取两个最大余弦相似度的均值，再将两路类别分数等权融合，取最高分实体。

## 单图问答

```bash
python agridease.py --clip weights/ViT-B-16.pt \
  --checkpoint weights/best_model_by_acc.pth --gallery data/gallery.csv \
  --kg data/kg.json --qwen weights/Qwen3-VL-8B-Instruct \
  --image query.jpg --kind 条件 \
  --question "请区分图中所见和发生条件或传播线索，给出核查建议。"
```

替换为本地路径，题型可选 `鉴别` 或 `条件`。为避免混用不同版本特征，入口每次重新编码完整图库，单图调用耗时包含图库准备。Qwen 使用贪婪解码，最多生成 240 个词元。仅加载可信权重，勿提交图片、私有资料和访问凭据。

## 归档指标

| 识别设置 | Top-1 | 宏平均 |
|---|---:|---:|
| 种子 17，2,645 / 3,008 | 87.93% | 87.59% |
| 三种子单模型均值 | 88.39% | 88.10% |

历史固定测试划分存在跨集相似场景。问答评测使用 32 类、64 张验证图像、128 题。实验 23 七系统匿名自动评测中，DeepSeek-V4.1-Flash 和 GLM-5.3-Flash 各将 116 条回答评为好或非常好。该指标衡量自动评审下的回答质量，不能用作现场诊断准确率。知识图谱覆盖 33/42 类。

第三方模型和数据遵循各自许可。本仓库未授予额外的再分发许可。
