# NR-Eval

面向自然资源领域的大语言模型“认知—应用—GIS操作方案生成”能力评测题库与工具。

题库含 **3285 道中文题目**，覆盖土地资源、地质勘查、国土空间规划、测绘、林业和海洋六类业务。题目按“层级 → 领域”组织为18个UTF-8 JSON文件。

## 题库分布

| 业务领域 | 知识认知 | 理解应用 | 操作方案生成 | 合计 |
|---|---:|---:|---:|---:|
| 土地资源 | 282 | 154 | 94 | 530 |
| 地质勘查 | 326 | 217 | 91 | 634 |
| 国土空间规划 | 304 | 188 | 92 | 584 |
| 测绘 | 270 | 217 | 95 | 582 |
| 林业 | 279 | 137 | 93 | 509 |
| 海洋 | 222 | 131 | 93 | 446 |
| 合计 | 1683 | 1044 | 558 | 3285 |

## 目录

```text
data/
  01_knowledge/       # 知识认知：六领域单选题
  02_application/     # 理解应用：六领域案例题
  03_operation/       # 操作方案生成：六领域工具题
  manifest.json       # 分文件题数与SHA256
prompts/              # 统一答题、参考答案编写、评分与扰动提示词
configs/              # 模型接口示例、五维评分规程、权重与错误类型
nreval/               # 读取、校验、答题、评分、抽样与统计工具
analysis/             # 混合效应模型、KR检验及Tukey比较
schemas/              # 题目JSON Schema
docs/                 # 完整评测流程及统计输入说明
tests/                # 功能与计算方法测试
```

## 题目字段

| 字段 | 含义 |
|---|---|
| `id` | 题目唯一编号 |
| `level`、`domain`、`question_type` | 能力层级、业务领域、题型 |
| `question` | 完整题干 |
| `options` | A—D四项选项，仅单选题提供 |
| `answer` | 标准选项字母，或完整参考答案 |
| `explanation` | 答案解释；案例题、工具题提取参考答案中的关键依据、推导或检查要点 |
| `sources` | 依据题名、条款/页码/正文定位及原文链接 |
| `knowledge_point` | 考点或题目主题 |

逐题实测难度与区分度由评分矩阵计算，输出至 `item_metrics.json`。定义与运行方法见[评测说明](docs/evaluation.md)。

## 快速使用

需要 Python 3.10 或更新版本。在仓库根目录执行：

```bash
pip install -r requirements.txt
python -m nreval validate
```

读取某个领域：

```python
from nreval.data import load_questions

questions = load_questions(level="理解应用", domain="海洋")
print(len(questions))  # 131
print(questions[0]["question"])
```

将 `configs/models.example.json` 复制为 `configs/models.local.json`，填入平台对应的模型ID、思考模式参数及接口环境变量。环境变量名称见 `.env.example`。程序直接读取系统环境变量。

```bash
python -m nreval answer --model "GLM-5" --output outputs/answers/glm5.jsonl
python -m nreval score --model "GLM-5" --answers outputs/answers/glm5.jsonl --output outputs/scores/glm5.jsonl
python -m nreval analyze --scores outputs/scores/glm5.jsonl --output outputs/analysis
```

可用 `--level`、`--domain` 和 `--limit` 选择运行范围。程序支持断点续跑；作答只输入题干和选项，参考答案用于评分。

## 评分

- 知识认知：先核对选项，错误记0分；正确后从五个维度评价理由。
- 理解应用：评价事实与结论、专业依据、逻辑推理、情景贴合及专业表达；五维权重依次为0.3、0.3、0.1、0.2、0.1。
- 操作方案生成：评价工具选择与使用、方案任务覆盖、逻辑流程、情景贴合及专业表达；五维权重依次为0.20、0.40、0.20、0.10、0.10，以方案任务覆盖度（完成度）为核心，由程序加权计算单题得分。
- 参考答案为8分锚点，各维度0—10分；三层得分按0.3、0.3、0.4合成。

完整评测流程包含一致性检验、提示词与温度敏感性、评分器自偏好、权重敏感性和混合效应分析，见[评测说明](docs/evaluation.md)。

操作方案生成层的评分提示词见下图（[SVG源图](docs/figures/figure2_scoring_prompt.svg)）。

![图2 评分提示词工程构建示例图](docs/figures/figure2_scoring_prompt.png)

GIScience错误类型体系见 [configs/error_taxonomy.json](configs/error_taxonomy.json)，包含七个一级类别及对应二级编码。

## 测试

```bash
python -m unittest discover -s tests -v
```

配套论文：*面向自然资源领域的大语言模型“认知—应用—GIS操作方案生成”能力评测与分析*。引用信息见 [CITATION.cff](CITATION.cff)。
