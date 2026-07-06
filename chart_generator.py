# chart_generator.py
#  图表生成模块：检测图表意图 → LLM 提取数据 → matplotlib 渲染 → base64 输出
#  设计为独立模块，便于扩展新图表类型或替换渲染后端（如 plotly）

import json
import logging
import base64
import re
from io import BytesIO
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Callable

import matplotlib
matplotlib.use("Agg")  # 非交互后端，服务器环境安全
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

logger = logging.getLogger(__name__)

# ============================================================
# 数据结构
# ============================================================

@dataclass
class ChartSpec:
    """LLM 提取出的图表规格"""
    chart_type: str          # "bar" | "pie" | "line"
    title: str               # 图表标题
    x_label: str = ""        # X 轴标签
    y_label: str = ""        # Y 轴标签
    labels: List[str] = field(default_factory=list)   # 类别标签
    values: List[float] = field(default_factory=list) # 数值

    def is_valid(self) -> bool:
        """检查数据是否合理，防止生成无意义的图表"""
        if not self.chart_type or self.chart_type not in CHART_HANDLERS:
            return False
        if not self.labels or not self.values:
            return False
        if len(self.labels) != len(self.values):
            return False
        if len(self.labels) > 30:  # 超过30个类别难以阅读
            return False
        return True


# ============================================================
# 关键词检测（零成本快速过滤）
# ============================================================

CHART_KEYWORDS = [
    "画出", "图表", "柱状图", "饼图", "折线图", "分布",
    "对比", "统计图", "可视化", "比例", "占比",
    "画一个", "生成图", "绘制", "作图", "图示",
    "条形图", "直方图", "扇形图", "趋势图",
]


def should_generate(question: str) -> bool:
    """快速关键词检测，判断用户是否可能想要图表。即使误判，LLM 提取阶段也会过滤。"""
    return any(kw in question for kw in CHART_KEYWORDS)


# ============================================================
# LLM 数据提取
# ============================================================

EXTRACTION_PROMPT = """你是一个数据分析助手。请从以下参考资料中提取可用于生成图表的数据。

参考资料：
__CONTEXT__

请判断：这些资料中是否包含可以用于生成图表（柱状图/饼图/折线图）的数值数据？
如果包含，请以严格的JSON格式返回图表规格：
{
  "has_data": true,
  "chart_type": "bar",
  "title": "图表标题",
  "x_label": "X轴标签",
  "y_label": "Y轴标签",
  "labels": ["类别1", "类别2", "类别3"],
  "values": [数值1, 数值2, 数值3]
}

规则：
- chart_type 可选: bar（柱状图）, pie（饼图）, line（折线图）
  * 对比数量时用 bar
  * 展示占比时用 pie
  * 展示趋势时用 line
- 所有中文文本、标签保持原样，不要翻译
- values 必须是数字类型（整数或小数），不要加引号
- labels 和 values 一一对应，长度必须相等
- title 用中文简要描述图表内容

如果资料中没有可用于图表的数据，返回：{"has_data": false}

只返回JSON，不要任何其他文字。"""


def extract_chart_spec(context: str, llm) -> Optional[ChartSpec]:
    """
    让 LLM 从检索到的上下文中提取结构化图表数据。

    Args:
        context: 从向量库检索到的文档内容拼接成的字符串
        llm: ChatTongyi 实例（复用 rag_engine 的 LLM，避免重复创建）

    Returns:
        ChartSpec 如果成功提取；None 如果无数据或提取失败
    """
    prompt = EXTRACTION_PROMPT.replace("__CONTEXT__", context)

    try:
        response = llm.invoke(prompt)
        raw_text = response.content if hasattr(response, "content") else str(response)
        logger.debug(f"LLM 图表提取原始响应: {raw_text[:300]}")

        # 尝试解析 JSON（可能被包裹在 ```json ... ``` 中）
        json_str = _extract_json(raw_text)
        data = json.loads(json_str)

        # 检查 has_data 标志
        if not data.get("has_data", False):
            logger.info("LLM 判断上下文中无可用图表数据")
            return None

        # 构建 ChartSpec
        spec = ChartSpec(
            chart_type=data.get("chart_type", "bar"),
            title=data.get("title", "数据图表"),
            x_label=data.get("x_label", ""),
            y_label=data.get("y_label", ""),
            labels=data.get("labels", []),
            values=data.get("values", []),
        )

        if not spec.is_valid():
            logger.warning(f"LLM 返回的图表数据不合理: type={spec.chart_type}, "
                           f"labels={len(spec.labels)}, values={len(spec.values)}")
            return None

        logger.info(f"图表数据提取成功: {spec.chart_type} - {spec.title}")
        return spec

    except json.JSONDecodeError as e:
        logger.warning(f"LLM 图表响应 JSON 解析失败: {e}")
        return None
    except Exception as e:
        logger.error(f"图表数据提取异常: {e}")
        return None


def _extract_json(text: str) -> str:
    """从 LLM 响应中提取 JSON 字符串（兼容 ```json ... ``` 包裹的情况）"""
    # 尝试匹配 ```json ... ``` 或 ``` ... ```
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # 尝试找到第一个 { 到最后一个 } 之间的内容
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text.strip()


# ============================================================
# 图表渲染（matplotlib → base64 PNG）
# ============================================================

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei",
                                     "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题


def render_chart(spec: ChartSpec) -> str:
    """
    根据 ChartSpec 生成图表，返回 base64 编码的 PNG 字符串。

    Args:
        spec: 图表规格

    Returns:
        base64 编码的 PNG 图片字符串
    """
    handler = CHART_HANDLERS.get(spec.chart_type)
    if handler is None:
        raise ValueError(f"不支持的图表类型: {spec.chart_type}")

    plt.clf()
    fig = handler(spec)
    plt.close(fig)

    # 渲染为 base64
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ---- 各个图表类型的绘制函数 ----

def _draw_bar_chart(spec: ChartSpec) -> plt.Figure:
    """绘制柱状图"""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Set2.colors[:len(spec.labels)] if len(spec.labels) <= 8 else plt.cm.viridis(
        [i / len(spec.labels) for i in range(len(spec.labels))]
    )
    bars = ax.bar(spec.labels, spec.values, color=colors, edgecolor="white", linewidth=0.8)

    # 在柱顶显示数值
    for bar, val in zip(bars, spec.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val}", ha="center", va="bottom", fontsize=9)

    ax.set_title(spec.title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(spec.x_label, fontsize=11)
    ax.set_ylabel(spec.y_label, fontsize=11)
    ax.tick_params(axis="x", rotation=25, labelsize=9)
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def _draw_pie_chart(spec: ChartSpec) -> plt.Figure:
    """绘制饼图"""
    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.cm.Set3.colors[:len(spec.labels)]

    wedges, texts, autotexts = ax.pie(
        spec.values,
        labels=spec.labels,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.6,
        labeldistance=1.1,
    )
    for t in autotexts:
        t.set_fontsize(9)
    for t in texts:
        t.set_fontsize(10)

    ax.set_title(spec.title, fontsize=14, fontweight="bold", pad=15)

    fig.tight_layout()
    return fig


def _draw_line_chart(spec: ChartSpec) -> plt.Figure:
    """绘制折线图"""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(spec.labels, spec.values, marker="o", linewidth=2,
            markersize=6, color="#2E86AB", markerfacecolor="white",
            markeredgewidth=1.5)

    # 在数据点旁显示数值
    for x, y in zip(spec.labels, spec.values):
        ax.annotate(f"{y}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)

    ax.set_title(spec.title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(spec.x_label, fontsize=11)
    ax.set_ylabel(spec.y_label, fontsize=11)
    ax.tick_params(axis="x", rotation=25, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


# ============================================================
# 图表类型注册表（扩展点）
# ============================================================

CHART_HANDLERS: Dict[str, Callable[[ChartSpec], plt.Figure]] = {
    "bar": _draw_bar_chart,
    "pie": _draw_pie_chart,
    "line": _draw_line_chart,
}


def register_chart_type(name: str, handler: Callable[[ChartSpec], plt.Figure]):
    """
    注册新的图表类型，供未来扩展。

    Usage:
        def _draw_radar(spec: ChartSpec) -> plt.Figure:
            ...
        register_chart_type("radar", _draw_radar)
    """
    CHART_HANDLERS[name] = handler
    logger.info(f"已注册新图表类型: {name}")
