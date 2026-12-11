# ACL论文初稿

标题：**Graph-Aware Online Calibration for Cost-Efficient Speculative Decoding**

采用未修改的ACL官方 `acl.sty` 与 `acl_natbib.bst`，英文、A4、双栏、匿名review模式。这里是基于现有实验的完整初稿，不是已经满足投稿证据要求的终稿。

## 选用的方法

第三种方案命名为 **GACV-1024**：融合在线逐位置bias校准＋token/KV成本拟合＋最低验证前缀2＋活跃请求≤32时全验证＋1%预测效率松弛，并在原28个target FULL图之外**仅新增1024桶**。不启用survival深度修正，不增加640/768/896桶，也不改变piecewise或draft捕获计划。

## 文件

- `main.pdf`：已编译的论文。
- `main.tex`：正文、方法公式、图表、局限、伦理与复现附录。
- `references.bib`：7项已核对真实来源的引用；DSpark已有硬件感知验证和离线校准，正文明确归属，不重复宣称创新。
- `data_tables.tex`：由既有JSON自动生成的数值和图坐标。
- `build_tables.py`：核验70次主实验输出配额、接受/验证界限、逐步计时求和、cap和capture路径及监测记录，再生成表格。
- `evidence_manifest.json`：原始证据映射与SHA256。
- `validation.json`：PDF/引用/字体/样式完整性检查结果。
- `gacv_acl_source.zip`：可导入LaTeX编辑器的源码包；不含模型权重、数据集原文或编译器。

## 证据边界

1. **主实验只覆盖128并发**：30次独立初始化系列测量＋40次无观察到GPU共享负载的同引擎交错复核。
2. GACV-1024相对Cap512，独立初始化合并优势0.505%，同引擎合并优势0.152%。论文如实写成接近持平，新增capture显存约0.75GiB；不写成大幅、显著或普适提速。
3. 16/32/64/128/256并发的表格是此前 **CalFit**（融合校准＋成本拟合，未启用最低前缀/收尾/slack/额外graph）的支持性实验，**不冒充最终GACV-1024的多并发结果**。
4. 只计pure decode的target事件＋draft proposal事件＋全部新增校准/admission事件，排除prefill/mixed、独立target sampling、CPU预算/调度、初始化/capture；不是wall、纯kernel求和或端到端serving吞吐。
5. 默认FP8输出轨迹有差异，未做正式答案准确率/质量等价评测；融合内核的精确一致性检查不能替代不同策略的质量验证。
6. 首次受GPU共享负载干扰的配对整组排除。1024成本预测使用≤512训练的系数外推，不伪造重拟合结果。
7. 120个prompt变体来自30条LongBench v2样本，经过截短；是systems workload，不是官方LongBench v2准确率评测。

## 重建

在已有vLLM环境中生成表格：

~~~bash
cd /data/workspace/chenpengfei/vllm
uv run --no-project .venv/bin/python ../dspark_longbench/paper/build_tables.py
~~~

然后在本目录编译（Tectonic只进行本地排版，首次使用需要下载TeX宏包）：

~~~bash
tectonic main.tex --keep-logs --keep-intermediates
~~~

本次环境无系统LaTeX，使用临时本地编译器：

~~~bash
/tmp/dspark-acl-compiler/tectonic main.tex --keep-logs --keep-intermediates
~~~

已有TeX Live环境也可以使用：

~~~bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
~~~

ACL样式自动设置参考文献样式，无须额外调用 `\bibliographystyle`。匿名模式下不填真实作者/单位；正式署名和AI辅助披露请在投稿前由人类作者核对。原始JSON在上级实验目录；源码包自带生成后的表格，所以仅编译PDF不依赖那些大文件。

## 投稿前仍须补齐

- 最终GACV-1024与Raw/Fixed-7在同一输入、同一初始化协议下的完整对照，尤其其他并发；不能跨历史实验拼接收益。
- task accuracy或适当的输出分布/质量验证，更多模型/输入与独立初始化；目前不声称这些已经完成。
- DSpark原始held-out Sequential Temperature Scaling等更强校准对照，以及各方法组件的充分消融。
- 目标ACL/ARR年度的页数、伦理、AI使用和作者身份要求。若要主张serving收益，再补相应服务指标；本文目前只主张明确范围的decode成本结果。

未修改实验算法默认值、未提交、未推送，也未上传到外部文稿服务。
