from pathlib import Path
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
ABLATION_DIRS = {
    "lstm": ROOT / "results_ablation_lstm",
    "transformer": ROOT / "results_ablation_transformer",
    "dtt": ROOT / "results_ablation_dtt",
}


def fmt_metric(row, key):
    mean = row[f"{key}_mean"]
    std = row[f"{key}_std"]
    return f"{mean:.4f} $\\pm$ {std:.4f}"


def fmt_metric_short(row, key):
    mean = row[f"{key}_mean"]
    std = row[f"{key}_std"]
    return f"{mean:.1f} $\\pm$ {std:.1f}"


def load_rows():
    summary_path = RESULTS / "metrics_summary.csv"
    if not summary_path.exists():
        return None
    summary = pd.read_csv(summary_path)
    rows = {}
    for _, row in summary.iterrows():
        rows[(row["model"], int(row["horizon"]))] = row
    return rows


def load_ablation_rows():
    frames = []
    for directory in ABLATION_DIRS.values():
        summary_path = directory / "metrics_summary.csv"
        if summary_path.exists():
            frames.append(pd.read_csv(summary_path))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    rows = {}
    for _, row in df.iterrows():
        rows[(row["model"], int(row["token_dim"]), row["decode_mode"], int(row["horizon"]))] = row
    return rows


def table_body(rows):
    if rows is None:
        return (
            "LSTM & 90 & 待运行 & 待运行 \\\\\n"
            "LSTM & 365 & 待运行 & 待运行 \\\\\n"
            "Transformer & 90 & 待运行 & 待运行 \\\\\n"
            "Transformer & 365 & 待运行 & 待运行 \\\\\n"
            "Decomp-TCN-Transformer & 90 & 待运行 & 待运行 \\\\\n"
            "Decomp-TCN-Transformer & 365 & 待运行 & 待运行 \\\\"
        )
    lines = []
    names = {
        "lstm": "LSTM",
        "transformer": "Transformer",
        "dtt": "Decomp-TCN-Transformer",
    }
    for model in ["lstm", "transformer", "dtt"]:
        for horizon in [90, 365]:
            row = rows.get((model, horizon))
            if row is None:
                continue
            lines.append(
                f"{names[model]} & {horizon} & {fmt_metric(row, 'mse')} & {fmt_metric(row, 'mae')} \\\\"
            )
    return "\n".join(lines)


def training_data_body():
    return (
        "90 & 90 & 14 & 1,263 & 1,010 & 253 \\\\\n"
        "90 & 365 & 14 & 988 & 790 & 198 \\\\"
    )


def model_param_body():
    return (
        "LSTM & 90 & 1层LSTM(64) + LayerNorm + MLP & 30,618 \\\\\n"
        "LSTM & 365 & 1层LSTM(64) + LayerNorm + MLP & 48,493 \\\\\n"
        "Transformer & 90 & Linear(14,64) + 2层Encoder + MLP & 111,066 \\\\\n"
        "Transformer & 365 & Linear(14,64) + 2层Encoder + MLP & 128,941 \\\\\n"
        "Decomp-TCN-Transformer & 90 & 分解 + 3层TCN + 2层Encoder + MLP & 186,522 \\\\\n"
        "Decomp-TCN-Transformer & 365 & 分解 + 3层TCN + 2层Encoder + MLP & 204,397 \\\\"
    )


def copy_figures():
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    copied = []
    for src in sorted((RESULTS / "figures").glob("*.png")):
        dst = REPORT / "figures" / src.name
        shutil.copyfile(src, dst)
        copied.append(dst.name)
    return copied


def figure_block(name, caption):
    path = f"figures/{name}"
    if not (REPORT / path).exists():
        return ""
    return rf"""
\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\linewidth]{{{path}}}
\caption{{{caption}}}
\end{{figure}}
"""


def pseudocode_block(lines):
    body = " \\\\\n".join(
        f"({idx}) {line}" for idx, line in enumerate(lines, start=1)
    )
    return (
        "\\vspace{1mm}\n"
        "\\noindent\\begin{minipage}{0.97\\linewidth}\n"
        "\\hrule\n"
        "\\vspace{1mm}\n"
        "\\small\n"
        "\\noindent\\textbf{伪代码：}\\\\\n"
        "\\begin{tabular}{@{}p{0.96\\linewidth}@{}}\n"
        f"{body}\n"
        "\\end{tabular}\n"
        "\\normalsize\n"
        "\\vspace{1mm}\n"
        "\\hrule\n"
        "\\end{minipage}\n"
        "\\vspace{1mm}"
    )


def ablation_metric(rows, model, token_dim, decode_mode, horizon, key):
    if rows is None:
        return "待运行"
    row = rows.get((model, token_dim, decode_mode, horizon))
    if row is None:
        return "待运行"
    return fmt_metric_short(row, key)


def ablation_table_body(rows, model):
    decode_names = {
        "last": "最后token+MLP",
        "pool": "全时序均值池化+MLP",
        "ar": "自回归解码",
    }
    lines = []
    for token_dim in [64, 256]:
        for decode_mode in ["last", "pool", "ar"]:
            lines.append(
                " & ".join(
                    [
                        str(token_dim),
                        decode_names[decode_mode],
                        ablation_metric(rows, model, token_dim, decode_mode, 90, "mse"),
                        ablation_metric(rows, model, token_dim, decode_mode, 90, "mae"),
                        ablation_metric(rows, model, token_dim, decode_mode, 365, "mse"),
                        ablation_metric(rows, model, token_dim, decode_mode, 365, "mae"),
                    ]
                )
                + r" \\"
            )
    return "\n".join(lines)


def build_tex(rows, ablation_rows):
    return rf"""\documentclass[10.5pt,compsoc]{{CjC}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{amsmath,amssymb}}
\usepackage{{float}}
\usepackage{{url}}
\usepackage{{caption}}
\usepackage{{fontspec}}
\usepackage{{xeCJK}}
\setCJKmainfont[BoldFont={{simhei.ttf}}]{{NotoSansSC-VF.ttf}}
\graphicspath{{{{figures/}}}}
\setcounter{{page}}{{1}}

\begin{{document}}
\begin{{center}}
{{\Large\bfseries 基于LSTM、Transformer与分解卷积注意力网络的家庭电力消耗预测}}

\vspace{{3mm}}
{{20255227134 周博}}

\vspace{{2mm}}
{{2026年7月}}
\end{{center}}

\noindent\textbf{{代码仓库}}\quad \url{{https://github.com/<username>/<repo-name>}}

\begin{{abstract}}
本文围绕UCI Individual household electric power consumption数据集开展家庭总有功功率预测实验。
按照课程要求，将分钟级用电记录汇总到日粒度，并融合Hauts-de-Seine省月度气象变量作为外部输入。
实验采用过去90天多变量曲线预测未来90天和365天总有功功率，分别训练LSTM、Transformer和Decomposition-TCN-Transformer三类模型。
每个模型在每个预测长度上运行五轮随机种子实验，并使用均方误差和平均绝对误差评估稳定性。
\end{{abstract}}

\noindent\textbf{{关键词}}\quad 家庭用电预测；多变量时间序列；LSTM；Transformer；均方误差；平均绝对误差

\section{{问题介绍}}
家庭电力消耗受季节、用户行为、用电设备和天气等因素影响，具有明显的周期性、波动性和噪声。
课程指定的UCI家庭用电数据记录了法国一户家庭从2006年12月到2010年11月的分钟级用电情况。
本文的预测目标为每日总有功功率，即根据最近90天的历史曲线预测未来90天和未来365天的变化曲线。

\section{{数据处理}}
原始用电数据包含2,075,259条分钟级记录，字段包括全局有功功率、全局无功功率、电压、电流强度和三个分表能耗。
按照题目提示，\texttt{{Global\_active\_power}}、\texttt{{Global\_reactive\_power}}和三个分表字段按天求和，
\texttt{{Voltage}}与\texttt{{Global\_intensity}}按天求均值。
此外，根据题目给出的公式计算剩余分表能耗，记$GAP$为每日全局有功功率，$S_i$为第$i$个分表能耗：
\[
\begin{{aligned}}
\texttt{{remainder}} = GAP\times1000/60-(S_1+S_2+S_3).
\end{{aligned}}
\]
天气变量来自法国月度气候数据中Hauts-de-Seine省气象站记录，选取\texttt{{RR}}、\texttt{{NBJRR1}}、
\texttt{{NBJRR5}}、\texttt{{NBJRR10}}和\texttt{{NBJBROU}}，按月份聚合后合并到每日样本。
最终得到1,442天的日粒度多变量序列。
原始分钟级用电记录中共有25,979行测量字段存在缺失，预处理时先将无法解析的测量值统一记为缺失值，
日聚合阶段仅使用有效观测参与求和或求均值，并保留\texttt{{minute\_records}}记录当日有效分钟数。
在合并月度天气变量后，训练脚本将所有特征转为数值型，对仍存在的缺失值按时间顺序线性插值，
序列首尾无法插值的位置再以前向填充、后向填充和0值兜底补齐。

\subsection{{训练样本构造}}
输入变量共14维，包括9个用电统计变量和5个天气变量。用电变量为\texttt{{Global\_active\_power}}、
\texttt{{Global\_reactive\_power}}、\texttt{{Sub\_metering\_1}}、\texttt{{Sub\_metering\_2}}、
\texttt{{Sub\_metering\_3}}、\texttt{{Sub\_metering\_remainder}}、\texttt{{Voltage}}、
\texttt{{Global\_intensity}}和\texttt{{minute\_records}}；天气变量为\texttt{{RR}}、\texttt{{NBJRR1}}、
\texttt{{NBJRR5}}、\texttt{{NBJRR10}}和\texttt{{NBJBROU}}。
采用滑动窗口构造监督样本，每个样本由过去90天输入序列和未来$H$天目标序列组成，目标变量为
\texttt{{Global\_active\_power}}。目标数据网站仅提供原始全量数据，未提供单独的
\texttt{{train.csv}}与\texttt{{tes.csv}}，因此本文按时间顺序划分窗口，前80\%作为训练集，后20\%作为测试集；
标准化参数仅由训练集估计，并在预测后反标准化回原始量纲。

\begin{{table}}[H]
\centering
\caption{{训练样本划分}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{cccccc}}
\toprule
输入长度/天 & 预测长度/天 & 特征维度 & 总样本数 & 训练样本数 & 测试样本数 \\
\midrule
{training_data_body()}
\bottomrule
\end{{tabular}}
}}
\end{{table}}

\section{{模型}}
\subsection{{LSTM模型}}
LSTM模型以长度为90的多变量序列作为输入，输入张量形状为$90\times14$。
模型使用单层LSTM编码历史状态，隐藏维度为64，并将最后一个隐藏状态输入预测头。
预测头由LayerNorm、Linear(64,64)、ReLU和Linear(64,$H$)组成。
预测头直接输出未来$H$天的总有功功率，其中$H\in\{{90,365\}}$。
短期预测和长期预测分别训练，模型参数互不共享。
{pseudocode_block([
    r"Input: history sequence $X\in\mathbb{R}^{90\times14}$ and forecast horizon $H$.",
    r"Encode $X$ with a one-layer LSTM and obtain hidden states $(h_1,\ldots,h_{90})$.",
    r"Take the last hidden state $h_{90}$ as the summary of the historical window.",
    r"Compute $\hat{y}=\mathrm{Linear}(\mathrm{ReLU}(\mathrm{Linear}(\mathrm{LayerNorm}(h_{90}))))$.",
    r"Return $\hat{y}\in\mathbb{R}^{H}$ as the direct multi-step forecast of \texttt{Global\_active\_power}.",
])}

\subsection{{Transformer模型}}
Transformer模型首先将每日14维特征映射到$d=64$维表示，并加入正弦位置编码。
随后使用两层Transformer Encoder建模90天历史窗口内的长期依赖关系，最后取最后一个时间步的编码表示，
通过全连接预测头直接输出未来$H$天的功率曲线。
每层Encoder包含4个注意力头，前馈网络维度为256，激活函数为GELU，dropout为0.1。
预测头由LayerNorm、Linear(64,64)、GELU和Linear(64,$H$)组成。
{pseudocode_block([
    r"Input: history sequence $X\in\mathbb{R}^{90\times14}$ and forecast horizon $H$.",
    r"Map each day to a token by $T=\mathrm{Linear}(X)$, where $T\in\mathbb{R}^{90\times64}$.",
    r"Add sinusoidal positional encoding: $T\leftarrow T+\mathrm{PosEnc}$.",
    r"Feed $T$ into a two-layer Transformer Encoder with $4$ heads and $d_{ff}=256$, and get $Z$.",
    r"Take the last token $z_{90}$ and compute $\hat{y}=\mathrm{MLP}(z_{90})$.",
    r"Return $\hat{y}\in\mathbb{R}^{H}$ as the direct multi-step forecast of \texttt{Global\_active\_power}.",
])}

\subsection{{Decomposition-TCN-Transformer改进模型}}
改进模型首先使用长度为25的移动平均核对输入序列进行趋势-残差分解，将平滑趋势项和短期波动项分开处理。
趋势分支通过Linear(14,64)映射到隐空间；残差分支先用$1\times1$卷积映射到64维，
再经过三层膨胀TCN块提取局部波动模式，膨胀率分别为1、2和4。
每个TCN块包含两层一维卷积、GELU、dropout和BatchNorm，并使用残差连接稳定训练。
随后将趋势表示与残差表示相加，加入位置编码后输入两层Transformer Encoder，
最后通过与Transformer相同的MLP预测头输出未来$H$天曲线。
该结构的设计动机是：趋势分解缓解长期预测中的非平稳性，TCN捕获局部用电峰谷和短周期扰动，
Transformer负责建模跨月份、跨季节的长期依赖。
{pseudocode_block([
    r"Input: history sequence $X\in\mathbb{R}^{90\times14}$ and forecast horizon $H$.",
    r"Decompose $X$ with moving average kernel size $25$: $(X_{trend},X_{res})=\mathrm{Decompose}(X)$.",
    r"Project the trend branch by $T_{trend}=\mathrm{Linear}(X_{trend})$.",
    r"Project the residual branch by $T_{res}=\mathrm{Conv1D}_{1\times1}(X_{res})$, then apply dilated TCN blocks with rates $1,2,4$.",
    r"Fuse both branches by $T_0=T_{trend}+T_{res}+\mathrm{PosEnc}$ and encode it with a two-layer Transformer Encoder.",
    r"Take the last token $z_{90}$ and compute $\hat{y}=\mathrm{MLP}(z_{90})$.",
    r"Return $\hat{y}\in\mathbb{R}^{H}$ as the direct multi-step forecast of \texttt{Global\_active\_power}.",
])}

\begin{{table}}[H]
\centering
\caption{{模型架构与参数量}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccl}}
\toprule
模型 & 预测长度/天 & 结构摘要 & 可训练参数量 \\
\midrule
{model_param_body()}
\bottomrule
\end{{tabular}}
}}
\end{{table}}

\subsection{{训练参数}}
三类模型均使用AdamW优化器，学习率为$1\times10^{{-3}}$，权重衰减为$1\times10^{{-4}}$，
batch size为32，训练25个epoch。损失函数为标准化目标空间中的MSE，反向传播时将梯度范数裁剪到1.0。
每组实验使用5个随机种子重复训练，并报告MSE和MAE的均值与标准差。实验环境CPU为AMD Ryzen 5 7600
6-Core Processor，共6个物理核心、12个逻辑处理器；NVIDIA驱动报告的CUDA版本为13.1。

\section{{结果与分析}}
实验采用时间顺序划分训练集和测试集，前80\%窗口用于训练，后20\%窗口用于测试。
每个模型、每个预测长度均运行五轮实验，并报告MSE与MAE的均值和标准差。

\begin{{table}}[H]
\centering
\caption{{三种模型预测结果}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccc}}
\toprule
模型 & 预测长度/天 & MSE & MAE \\
\midrule
{table_body(rows)}
\bottomrule
\end{{tabular}}
}}
\end{{table}}

{figure_block("lstm_horizon_90.png", "LSTM未来90天预测曲线")}
{figure_block("transformer_horizon_90.png", "Transformer未来90天预测曲线")}
{figure_block("dtt_horizon_90.png", "Decomposition-TCN-Transformer未来90天预测曲线")}
{figure_block("lstm_horizon_365.png", "LSTM未来365天预测曲线")}
{figure_block("transformer_horizon_365.png", "Transformer未来365天预测曲线")}
{figure_block("dtt_horizon_365.png", "Decomposition-TCN-Transformer未来365天预测曲线")}

\section{{消融实验}}
\subsection{{设置}}
为了分析表征宽度与解码方式对性能的影响，本文对三类模型统一进行了$2\times3$组消融实验。
其中token维度分别取64和256；解码方式包含三种：1）最后一个时间步表示接MLP直接多步输出；
2）对全部时间步表示做均值池化后接MLP直接多步输出；3）使用自回归解码器逐步预测未来序列。
在自回归解码设置中，模型每一步预测未来一天的9维电力统计量，再将该步预测的9维电力向量与已知的未来天气真值拼接，
作为下一步解码输入。为了保证三种解码方式可比，消融实验统一采用9维电力统计量的联合预测进行训练，
但最终仍以题目要求的\texttt{{Global\_active\_power}}为主，报告其MSE与MAE。

\begin{{table}}[H]
\centering
\caption{{LSTM消融实验结果}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Token维度 & 解码方式 & 90天MSE & 90天MAE & 365天MSE & 365天MAE \\
\midrule
{ablation_table_body(ablation_rows, "lstm")}
\bottomrule
\end{{tabular}}
}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{Transformer消融实验结果}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Token维度 & 解码方式 & 90天MSE & 90天MAE & 365天MSE & 365天MAE \\
\midrule
{ablation_table_body(ablation_rows, "transformer")}
\bottomrule
\end{{tabular}}
}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{Decomposition-TCN-Transformer消融实验结果}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Token维度 & 解码方式 & 90天MSE & 90天MAE & 365天MSE & 365天MAE \\
\midrule
{ablation_table_body(ablation_rows, "dtt")}
\bottomrule
\end{{tabular}}
}}
\end{{table}}

\subsection{{消融分析}}
从LSTM的结果可以看出，短期90天预测中，自回归解码在64维token下取得了最低的主指标误差，
但当预测长度扩展到365天时，误差和标准差明显增大，说明递推式解码更容易受到误差累积影响。
对LSTM而言，增大token维度到256并未带来稳定收益，尤其在长预测中反而更容易过拟合。

Transformer的趋势更加清晰：无论90天还是365天，直接使用最后一个时间步表示接MLP的方案最稳定，
64维token已经足够支撑模型建模，而256维token虽然在部分配置上略有改善，但整体均值和标准差并未优于64维。
均值池化可以缓解只依赖最后一个token的信息压缩问题，但在本任务数据规模下并没有稳定超过最后token方案。
自回归解码即使使用了未来天气真值作为已知外生变量，仍然显著劣于直接多步回归，说明当前数据量不足以支撑更复杂的解码器。

对于改进模型Decomposition-TCN-Transformer，直接多步输出依旧是最佳选择。
在90天预测上，256维token配合最后token+MLP取得了最佳MAE；在365天预测上，64维token配合最后token+MLP表现最好。
这表明趋势分解与TCN已经显著增强了表示能力，进一步增大宽度只对短期预测有边际收益，而对长期预测帮助有限。
综合三类模型的消融结果可见，在当前约1,442天的日粒度样本规模下，结构更简单的直接多步输出头往往比更重的池化或自回归解码更稳健。

\section{{讨论}}
LSTM通过门控循环结构递推编码历史序列，适合捕获平滑的局部动态，但在长期预测中容易受到误差积累和记忆容量限制影响。
Transformer依靠自注意力机制直接比较不同历史日期之间的关系，理论上更适合捕获跨季节或跨周期依赖。
Decomposition-TCN-Transformer在两个预测长度上均取得最低误差，说明先分离趋势与残差、再用TCN提取局部波动，
可以为注意力编码器提供更稳定的时序表示。尤其在365天长期预测中，该模型的标准差也较低，表明趋势分解对稳定性有帮助。
消融实验进一步说明：在当前数据规模下，增大token维度并不能稳定提升结果，而逐步自回归解码会因为误差传递而恶化长期预测。
因此，对于本任务这类样本规模有限、预测跨度较长且外生变量粒度较粗的场景，直接多步回归仍然是更具性价比的设计选择。
后续可进一步引入节假日、星期、月份等日历变量，或将输出头改为分段预测结构以提升长期曲线的细节拟合能力。

\section{{参考文献}}
\begin{{enumerate}}
\item UCI Machine Learning Repository. Individual household electric power consumption Data Set.
\item Météo-France. Données climatologiques de base - mensuelles.
\item Hochreiter S, Schmidhuber J. Long Short-Term Memory. Neural Computation, 1997.
\item Vaswani A, et al. Attention Is All You Need. NeurIPS, 2017.
\item Bai S, Kolter J Z, Koltun V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.
\end{{enumerate}}

\end{{document}}
"""


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    ablation_rows = load_ablation_rows()
    copy_figures()
    tex = build_tex(rows, ablation_rows)
    (REPORT / "report.tex").write_text(tex, encoding="utf-8")
    print(REPORT / "report.tex")


if __name__ == "__main__":
    main()
