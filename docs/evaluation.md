# 评测与统计

## 1. 答题与参考答案

基线采用固定“自然资源领域GIS工程师”角色、单轮零样本、分步骤作答，温度0.1。思考模式由模型接口配置控制；Qwen2.5-Instruct-32b使用指令模式，开源模型部署精度为BF16。除温度与思考模式外，基线请求沿用平台默认参数；其他参数可在配置中显式添加。各接口模型ID和思考字段在 `configs/models.local.json` 配置，`extra_body` 原样传给所用平台；服务端默认开启思考时可设置 `thinking_enabled_by_default: true`。不支持温度调节时设 `supports_temperature: false`。

作答记录包含实际请求/返回模型名、参数、时间、响应ID、题目内容哈希和提示词配置哈希。答题输入为题目原文与选项；评分输入另含参考答案、解释和来源。

参考答案编写提示词见 `prompts/reference.json`。准备含 `question`、`source_texts` 的JSON文件；选择题另含 `options` 与 `given_correct_option`：

```bash
python -m nreval reference --model "GLM-5" --input source_materials.json --output outputs/reference.json
```

### 操作方案生成题的五维评分

AI分别输出五个维度的0—10分评分，程序按下表计算单题得分。方案任务覆盖度用于评价完成度，权重为0.40。

| 维度 | JSON key | 权重 |
|---|---|---|
| 工具选择与使用正确性 | `tools` | 0.20 |
| 方案任务覆盖度（完成度） | `coverage` | 0.40 |
| 逻辑流程合理性 | `logic` | 0.20 |
| 情景贴合程度 | `scenario` | 0.10 |
| 表达完整度与专业度 | `expression` | 0.10 |

`S = 0.20 × tools + 0.40 × coverage + 0.20 × logic + 0.10 × scenario + 0.10 × expression`

参考答案为8分锚点。合理的替代工具与流程可按质量评分；评价方案文本中的任务覆盖与技术合理性。单题分数在每层汇总后，再按三层权重0.3/0.3/0.4计算综合得分。

完整模板见 [`prompts/judge_operation.txt`](../prompts/judge_operation.txt)，图示见[图2](figures/figure2_scoring_prompt.png)和[可编辑SVG](figures/figure2_scoring_prompt.svg)。图中内容由同一模板与评分配置生成；运行 `python docs/figures/render_figure2.py` 可重建图片，可用 `--font` 和 `--bold-font` 指定本机中文字体文件。

评分文件应对应实际使用的五维评分规程。更改权重后应使用对应的评分记录重算受影响的统计；更改评分提示词时，应按新规程重新评分。程序将提示词与评分规程计入配置哈希，分析时检查评分配置的一致性。

## 2. 答题条件变体

| 参数值 | 设置 |
|---|---|
| `baseline` | 基线协议，温度0.1 |
| `paraphrase` | P1：角色与指令同义改写，题目保持原文 |
| `free_format` | P2：放宽输出格式 |
| `numbered` | P2：编号列表、每步至多两句 |
| `temperature_05` | P3：基线提示词，温度0.5 |

```bash
python -m nreval sample --scheme prompt180 --output outputs/prompt180.json
python -m nreval answer --model "Kimi K3" --sample outputs/prompt180.json --protocol paraphrase --output outputs/answers/kimi_p1.jsonl
```

180题按每层60题、每领域每层10题抽样，四款代表模型为Kimi K3、Qwen3.6-Max、Qwen2.5-Instruct-32b和MiniMax M2.5-229b。

对各条件完成评分后，准备CSV：`question_id,model,baseline,p1,p2_relaxed,p2_strict,p3`。同一道题先对同一组模型取均值，再以题为配对单位比较：

```bash
python -m nreval prompt-sensitivity --input prompt_scores.csv --output outputs/prompt_sensitivity
```

输出Pearson r、MAE、平均差及配对t区间、配对t检验、d_z、ICC(2,1)与Bootstrap区间。差值方向为变体减基线。

## 3. 一致性与评分器偏好

```bash
python -m nreval sample --scheme consistency500 --output outputs/consistency500.json
```

500份回答对应500道不同题目，理解应用326题、操作方案生成174题。按土地资源、地质勘查、国土空间规划、测绘、林业、海洋排序，应用题为48/68/58/68/43/41，工具题为29/28/29/30/29/29；前五款模型各56份，其余四款各55份。随机种子默认42。

同一回答在两轮、多个评分器、两种表达扰动及三组专家条件下分别评分。输入CSV包含：

```text
response_id,candidate_model,baseline,repeat,qwen_judge,kimi_judge,deepseek_judge,synonym,format,expert_1,expert_2,expert_3
```

`baseline`是GLM-5基准评分，`repeat`是其重复评分；三款交叉评分器依次为Qwen3.6-Max、Kimi K3、DeepSeek-V4-Pro。评分间隔由两轮实际运行时间记录。扰动提示词见 `prompts/perturb_response.json`。

```bash
python -m nreval consistency --input validation_scores.csv --output outputs/consistency --bootstrap 2000
python -m nreval self-preference --input validation_scores.csv --output outputs/self_preference
```

一致性分析输出r、MAE、平均偏差及95% t区间、ICC(2,1)、2000次按回答重采样的ICC区间和Bland–Altman界限。多评分器的r、MAE与ICC先逐对计算再求平均；偏差按GLM-5相对三评分器均值计算。专家参照为三组评分的逐回答均值，另计算专家间ICC与含并列校正的Kendall’s W。

自偏好模型为 `score ~ 回答固定效应 + 评分器固定效应 + GLM-5自评指示项`，标准误按回答聚类。另逐一剔除四款评分器中的一款，在相同回答样本上重算模型均分与排名，并与四评分器合成排名比较。

## 4. 逐题统计与权重敏感性

```bash
python -m nreval analyze --scores outputs/scores/model1.jsonl outputs/scores/model2.jsonl --output outputs/analysis
```

输入使用同一题集、同一评分器和同一答题协议的完整配对评分面板。输出：

- `summary.json`：模型层级均分、层级×领域均分、三层加权总分、五种权重的分数和排名、闭源/开源比较。
- `item_metrics.json`：逐题难度（各模型平均分÷10）、区分度（该题跨模型得分与同层其余题目总分的Pearson相关）。
- `scores_long.csv`：逐题长表，供混合模型读取。

根据上述结果绘制层级柱状图和六领域能力折线图：

```bash
python analysis/plot_results.py outputs/analysis/summary.json outputs/figures
```

先在每层对题目取均分，再按0.3/0.3/0.4合成综合得分。五种权重依次为基线、等权、认知强化0.4/0.3/0.3、方案强化0.2/0.3/0.5、极端方案0.15/0.25/0.6。闭源/开源比较以模型为单位，计算Welch t、穷举分组的双侧精确置换检验及标准化均值差。

## 5. 混合效应模型与Tukey比较

安装R依赖：

```r
install.packages(c("lme4", "lmerTest", "pbkrtest", "emmeans", "jsonlite"))
```

```bash
Rscript analysis/mixed_models.R outputs/analysis/scores_long.csv outputs/mixed_models balanced
```

对每层及综合加权贡献分拟合：`analysis_score ~ model + domain + (1|question_id)`。综合贡献分为 `score × 层级权重 × 总题数 / 该层题数`，从而各模型的贡献分均值等于其三层加权总分。输出模型固定效应F检验、KR自由度、边际/条件R²和Tukey校正两两比较。

完整平衡面板使用与标准KR相同的题内对比协方差和自由度 `(题数−1)×(模型数−1)`；`standard`参数调用lmerTest/pbkrtest与emmeans的标准KR计算。两种计算在 `tests/test_mixed_models.R` 中对照验证。

闭源/开源敏感性模型为 `analysis_score ~ group + (1|model) + (1|question_id)`。软件版本随输出写入 `R_sessionInfo.txt`。

方法接口：[lmerTest KR检验](https://search.r-project.org/CRAN/refmans/lmerTest/html/anova.lmerModLmerTest.html)、[emmeans自由度与比较](https://rvlenth.github.io/emmeans/articles/sophisticated.html)。

## 6. 去重与语义候选

```bash
python -m nreval deduplicate --output outputs/duplicate_candidates.json
python -m nreval deduplicate --against external_questions.json --output outputs/source_candidates.json
python -m nreval deduplicate --embeddings question_embeddings.json --output outputs/semantic_candidates.json
```

对题干和四项选项计算字符2—4 gram TF-IDF余弦相似度，使用平滑IDF和对数TF，相似度超过0.85列为候选。外部对照文件使用相同题目字段且ID应互不相同；语义向量文件为 `{题目ID: [向量值...]}`。输出题对及连通分组，供同义题合并或改写时定位。

## 7. GIScience错误类型体系

`configs/error_taxonomy.json` 保存论文采用的两级错误分类体系，包含空间对象理解、空间关系推理、坐标参考系统、空间度量、拓扑约束、空间分析流程、业务概念与规范七个一级类别及对应二级编码，供查阅。
