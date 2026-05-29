"""
每日 AI 资讯全自动工具 - Agent 版
------------------------------------
采用 Tool-use Agent 架构: LLM 自主编排任务流程, 通过调用工具完成:
  1) 抓取 RSS -> 按日期过滤 -> 去重
  2) 评估资讯价值 -> 过滤广告/低质内容
  3) 逐条生成公众号文案 + 视频提示词 (不满意可自主重新生成)
  4) 保存当日 A/B 双版本 txt 报告

使用步骤:
1) pip install -r requirements.txt
2) 填写下方 LLM_API_KEY (或设置环境变量)
3) python main.py
"""

from __future__ import annotations

import os
import re
import time
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, List, Optional, TypeVar

import feedparser
import requests
import schedule

# ---------- 线程安全的 HTTP Session ----------

_thread_local = threading.local()

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36 Edg/147.0.0.0"
)


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
        _thread_local.session.headers.update({"User-Agent": _UA})
    return _thread_local.session


# =========================
# 1) RSS 源配置
# =========================
RSS_SOURCES: Dict[str, str] = {
    "量子位": "https://www.qbitai.com/feed",
    "OpenAI官网新闻": "https://openai.com/news/rss.xml",
    "arXiv cs.AI": "https://rss.arxiv.org/rss/cs.AI",
    "arXiv cs.CV": "https://rss.arxiv.org/rss/cs.CV",
}


# =========================
# 2) 大模型 API 配置（请按需修改）
# =========================
# 推荐优先用环境变量，避免把密钥写死在代码里
# PowerShell 示例：
#   setx LLM_API_KEY "你的真实密钥"
# 重新打开终端后生效
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "在这里填写你的API_KEY")

# 兼容 OpenAI 风格 Chat Completions 的接口（可替换成你自己的服务地址）
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.6-plus")

# 仅输出 Top N 条高价值内容（默认 10）
TOP_N = int(os.getenv("TOP_N", "5"))

# 大模型广告判定的特殊返回标记
AD_REJECT_MARKER = "[[AD_REJECT]]"

# =========================
# 3) Agent 工具框架
# =========================


@dataclass
class Tool:
    """LLM 可调用的工具定义。"""
    name: str
    description: str
    parameters: dict          # JSON Schema
    func: Callable[..., str]  # 实际执行函数


class ToolRegistry:
    """工具注册中心：注册、导出 OpenAI tool schema、执行。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get_schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"错误：未注册工具 '{name}'"
        try:
            return tool.func(**args)
        except Exception as exc:
            return f"工具 '{name}' 执行异常：{exc}"


# =========================


T = TypeVar("T")


def setup_logger() -> None:
    """配置日志：同时输出到控制台和日志文件。"""
    os.makedirs("logs", exist_ok=True)
    log_file = os.path.join("logs", "ai_daily.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def retry_call(
    func: Callable[[], T],
    *,
    action_name: str,
    retries: int = 3,
    delay_seconds: float = 1.5,
) -> T:
    """
    通用重试包装器。
    - retries: 最大尝试次数
    - delay_seconds: 基础等待秒数（指数退避）
    """
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            logging.warning(
                "%s 第 %s/%s 次尝试失败：%s",
                action_name,
                attempt,
                retries,
                exc,
            )
            if attempt < retries:
                time.sleep(delay_seconds * (2 ** (attempt - 1)))
    raise RuntimeError(f"{action_name} 重试失败") from last_exc


@dataclass
class NewsItem:
    source: str
    title: str
    published_at: datetime
    summary: str
    link: str
    version_a: str = ""
    version_b: str = ""


def clean_text(text: str) -> str:
    """清理摘要中的 HTML 标签、空白字符。"""
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_entry_datetime(entry) -> Optional[datetime]:
    """
    尽可能稳健地解析发布时间，并转换为本地时区的 datetime。
    优先使用 published / updated 字段。
    """
    candidate_fields = ["published", "updated", "pubdate"]
    for field in candidate_fields:
        raw = entry.get(field)
        if not raw:
            continue
        try:
            dt = parsedate_to_datetime(raw)
            if dt is None:
                continue
            if dt.tzinfo is None:
                # 若源没有时区信息，按本地时间理解
                dt = dt.astimezone()
            else:
                dt = dt.astimezone()
            return dt
        except Exception:
            continue
    return None


def is_today(dt: Optional[datetime], today: date) -> bool:
    """判断是否为今天。"""
    if dt is None:
        return False
    return dt.date() == today


def normalize_title(title: str) -> str:
    """标题归一化：用于去重。"""
    title = title.lower().strip()
    title = re.sub(r"\s+", " ", title)
    return title


def deduplicate_items(items: List[NewsItem]) -> List[NewsItem]:
    """按标题和链接去重，保留发布时间更新的一条。"""
    dedup_map: Dict[str, NewsItem] = {}
    for item in items:
        title_key = normalize_title(item.title)
        link_key = item.link.strip().lower()
        key = f"{title_key}||{link_key}"
        existing = dedup_map.get(key)
        if existing is None or item.published_at > existing.published_at:
            dedup_map[key] = item
    return list(dedup_map.values())


def call_llm(prompt: str, temperature: float = 0.4, max_tokens: int = 700) -> str:
    """
    调用大模型 API（OpenAI 兼容接口）。
    如果 API_KEY 未配置或请求失败，返回空字符串。
    """
    if not LLM_API_KEY or LLM_API_KEY == "在这里填写你的API_KEY":
        return ""

    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "你是资深AI科技编辑与短视频策划。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        session = _get_session()

        def _do_request() -> str:
            resp = session.post(url, headers=headers, json=payload, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        return retry_call(_do_request, action_name="LLM 调用", retries=2, delay_seconds=5.0)
    except Exception as exc:
        logging.warning("LLM 调用最终失败：%s", exc)
        return ""


def build_version_a(item: NewsItem) -> str:
    """生成版本A：精简干货总结（适合图文/社群）。"""
    prompt = f"""
请基于以下资讯生成"精简干货总结"，要求：
1. 中文输出，120~220字
2. 信息密度高，先结论后要点
3. 语气专业易懂，适合社群传播
4. 末尾必须附上"原文链接：{item.link}"
5. 若判断该资讯为广告/营销性质内容，只返回：{AD_REJECT_MARKER}
6. 非广告内容全文保持客观中性，严禁夸大宣传、引导关注点赞、营销口号

资讯信息：
标题：{item.title}
发布时间：{item.published_at.strftime("%Y-%m-%d %H:%M:%S")}
摘要：{item.summary}
来源：{item.source}
"""
    output = call_llm(prompt, temperature=0.3, max_tokens=500)
    if output:
        if output.strip() == AD_REJECT_MARKER:
            return AD_REJECT_MARKER
        if f"原文链接：{item.link}" not in output:
            output += f"\n原文链接：{item.link}"
        return output

    # API 未配置或失败时的降级方案
    fallback = (
        f"【{item.source}】{item.title}\n"
        f"核心信息：{item.summary[:180]}{'...' if len(item.summary) > 180 else ''}\n"
        f"发布时间：{item.published_at.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"原文链接：{item.link}"
    )
    return fallback


def build_version_b(item: NewsItem) -> str:
    """生成版本B：剪映 AI 视频提示词。"""
    prompt = f"""
请把下面资讯改写成"剪映AI可直接用的视频提示词"，中文输出，结构必须包含并明确标注：
1) 口播文案
2) 画面风格
3) 科技感背景
4) 配音要求

补充要求：
- 口播文案：节奏紧凑、有信息量、减少专业术语、要容易理解
- 画面描述要具体，可落地（镜头/元素/转场），场景数量要贴合文案长度，不要过多
- 科技感背景要有统一审美关键词
- 让背景声音小一点
- 配音要求包含：快语速、 清晰的日常表达 、合适的情绪、 性别建议（可选）
- 若判断该资讯为广告/营销性质内容，只返回：{AD_REJECT_MARKER}
- 非广告内容全文保持客观中性，严禁夸大宣传、引导关注点赞、营销口号

资讯信息：
标题：{item.title}
发布时间：{item.published_at.strftime("%Y-%m-%d %H:%M:%S")}
来源：{item.source}
原文链接：{item.link}
"""
    output = call_llm(prompt, temperature=0.5, max_tokens=800)
    if output:
        if output.strip() == AD_REJECT_MARKER:
            return AD_REJECT_MARKER
        return output

    # API 未配置或失败时的降级方案
    return (
        "口播文案："
        f"今天带你看一条AI前沿动态：{item.title}。"
        f"这条消息来自{item.source}。"
        "它反映了当前大模型与计算机视觉方向的最新趋势，后续可持续观察其落地与行业影响。\n"
        "画面风格：未来科技风，蓝紫霓虹色调，HUD信息面板，快节奏转场。\n"
        "科技感背景：数据流、芯片纹理、城市夜景光轨、粒子网格。\n"
        "配音要求：普通话，青年中性声线，语速中快，语气专业有力量。\n"
    )


def _fetch_single_source(source_name: str, feed_url: str, today: date) -> list[NewsItem]:
    """抓取单个 RSS 源，返回今日且有效的条目。"""
    items: list[NewsItem] = []
    try:
        def _do_fetch():
            session = _get_session()
            resp = session.get(feed_url, timeout=25)
            resp.raise_for_status()
            return feedparser.parse(resp.content)

        feed = retry_call(_do_fetch, action_name=f"抓取RSS[{source_name}]", retries=3, delay_seconds=2.0)
    except Exception as exc:
        logging.error("抓取失败，跳过该源：%s，错误：%s", source_name, exc)
        return items

    for entry in getattr(feed, "entries", []):
        title = clean_text(entry.get("title", ""))
        summary = clean_text(entry.get("summary", "") or entry.get("description", ""))
        link = entry.get("link", "").strip()
        published_at = parse_entry_datetime(entry)

        if not title or not link:
            continue
        if not is_today(published_at, today):
            continue

        items.append(NewsItem(
            source=source_name,
            title=title,
            published_at=published_at,  # type: ignore[arg-type]
            summary=summary,
            link=link,
        ))
    return items


def fetch_today_relevant_news() -> List[NewsItem]:
    """并行抓取所有 RSS 源，筛选今天且相关的条目。"""
    today = datetime.now().date()
    results: List[NewsItem] = []

    with ThreadPoolExecutor(max_workers=len(RSS_SOURCES)) as executor:
        futures = {
            executor.submit(_fetch_single_source, name, url, today): name
            for name, url in RSS_SOURCES.items()
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                items = future.result()
            except Exception as exc:
                logging.error("抓取异常 %s：%s", name, exc)
                continue
            results.extend(items)
            logging.info("抓取完成：%s → %s 条", name, len(items))

    before_dedup = len(results)
    results = deduplicate_items(results)
    logging.info("去重完成：%s -> %s", before_dedup, len(results))

    results.sort(key=lambda x: x.published_at, reverse=True)
    results = results[:TOP_N]
    return results


def save_to_txt(items: List[NewsItem]) -> List[str]:
    """按当天日期输出 A/B 两个 txt 文件到对应目录。"""
    today_str = datetime.now().strftime("%Y-%m-%d")
    version_a_dir = "公众号文案"
    version_b_dir = "口播文案"
    os.makedirs(version_a_dir, exist_ok=True)
    os.makedirs(version_b_dir, exist_ok=True)

    file_name_a = os.path.join(version_a_dir, f"AI_Daily_{today_str}_A.txt")
    file_name_b = os.path.join(version_b_dir, f"AI_Daily_{today_str}_B.txt")

    with open(file_name_a, "w", encoding="utf-8") as fa, open(file_name_b, "w", encoding="utf-8") as fb:
        fa.write(f"AI 每日资讯汇总 - {today_str}\n")
        fa.write("=" * 80 + "\n\n")
        fb.write(f"AI 每日资讯汇总 - {today_str}\n")
        fb.write("=" * 80 + "\n\n")

        if not items:
            fa.write("今天未筛选到符合条件的内容。\n")
            fb.write("今天未筛选到符合条件的内容。\n")
            return [file_name_a, file_name_b]

        for idx, item in enumerate(items, start=1):
            fa.write(f"[{idx}] {item.title}\n")
            fa.write(f"来源：{item.source}\n")
            fa.write(f"发布时间：{item.published_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
            fa.write(f"摘要：{item.summary}\n")
            fa.write(f"原文链接：{item.link}\n\n")
            fa.write("讯息总结：\n")
            fa.write(item.version_a + "\n")
            fa.write("-" * 80 + "\n\n")

            fb.write(f"[{idx}] {item.title}\n")
            fb.write(f"来源：{item.source}\n")
            fb.write(f"发布时间：{item.published_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
            fb.write(f"原文链接：{item.link}\n\n")
            fb.write("剪映AI视频提示词：\n")
            fb.write(item.version_b + "\n")
            fb.write("-" * 80 + "\n\n")

    return [file_name_a, file_name_b]


# =========================
# 4) AIAgent — Tool-use 自主编排
# =========================


class AIAgent:
    """基于 OpenAI tool-calling 的自主 Agent。

    将任务编排权交给 LLM：抓取 → 评估 → 生成 → 保存，
    LLM 自主决定调用哪些工具、处理顺序、是否需要重新生成。
    """

    def __init__(self) -> None:
        self.tools = ToolRegistry()
        self.news_items: list[NewsItem] = []
        self.messages: list[dict[str, Any]] = []
        self.timing_events: list[dict[str, Any]] = []  # {label, duration_s, level}
        self._timing_depth = 0
        self._register_tools()

    # ---------- 工具注册 ----------

    def _register_tools(self) -> None:
        self.tools.register(Tool(
            name="fetch_today_news",
            description="从所有RSS源抓取今日发布的AI资讯。自动按日期过滤、去重、排序。须最先调用。",
            parameters={"type": "object", "properties": {}, "required": []},
            func=self._tool_fetch_news,
        ))
        self.tools.register(Tool(
            name="evaluate_news_items",
            description="评估已抓取的新闻价值：判断AI相关度、是否广告、综合评分(0-10)。过滤低质/广告内容后返回保留条目。fetch后建议立即调用。",
            parameters={"type": "object", "properties": {}, "required": []},
            func=self._tool_evaluate_news,
        ))
        self.tools.register(Tool(
            name="generate_article",
            description="为指定索引的新闻生成公众号精简干货文案（120-220字，末尾附原文链接）。索引从1开始，来自evaluate_news_items返回的保留条目编号。",
            parameters={
                "type": "object",
                "properties": {
                    "index": {"type": "integer", "description": "新闻条目索引（从1开始）"}
                },
                "required": ["index"],
            },
            func=self._tool_generate_article,
        ))
        self.tools.register(Tool(
            name="generate_video_prompt",
            description="为指定索引的新闻生成剪映AI视频提示词，包含口播文案/画面风格/科技感背景/配音要求。索引从1开始。",
            parameters={
                "type": "object",
                "properties": {
                    "index": {"type": "integer", "description": "新闻条目索引（从1开始）"}
                },
                "required": ["index"],
            },
            func=self._tool_generate_video_prompt,
        ))
        self.tools.register(Tool(
            name="save_daily_report",
            description="将所有已生成内容的新闻保存为当日A/B双版本txt文件。返回文件路径。须最后调用。",
            parameters={"type": "object", "properties": {}, "required": []},
            func=self._tool_save_report,
        ))

    # ---------- 工具实现 ----------

    def _tool_fetch_news(self) -> str:
        t0 = time.perf_counter()
        self.news_items = fetch_today_relevant_news()
        elapsed = time.perf_counter() - t0
        self.timing_events.append({"label": "RSS 抓取", "duration_s": round(elapsed, 2), "level": 0})
        if not self.news_items:
            return "今日未抓取到符合条件的AI资讯，可能暂无更新。"
        lines = [f"已抓取 {len(self.news_items)} 条今日AI资讯："]
        for i, item in enumerate(self.news_items, 1):
            lines.append(f"  [{i}] {item.source} | {item.title[:60]} | {item.published_at.strftime('%H:%M')}")
        return "\n".join(lines)

    def _tool_evaluate_news(self) -> str:
        if not self.news_items:
            return "无新闻可评估，请先调用 fetch_today_news。"

        payload = []
        for i, item in enumerate(self.news_items, 1):
            payload.append({
                "id": i,
                "title": item.title,
                "source": item.source,
                "summary": item.summary[:200],
            })

        prompt = f"""请评估以下AI资讯，对每条判定：
1. 是否与AI/大模型/CV/科技强相关
2. 是否为广告/营销/推广内容
3. 新闻价值评分（0-10）

严格返回纯JSON数组：
[{{"id":1,"relevant":true,"is_ad":false,"score":8,"reason":"简短理由"}}]

资讯列表：
{json.dumps(payload, ensure_ascii=False)}"""

        t0 = time.perf_counter()
        result = call_llm(prompt, temperature=0.2, max_tokens=1200)
        self.timing_events.append({"label": "  LLM 价值评估", "duration_s": round(time.perf_counter() - t0, 2), "level": 1})
        evaluated = self._parse_eval_json(result)

        if not evaluated:
            logging.warning("评估解析失败，保留全部条目。")
            return f"评估解析失败，保留全部 {len(self.news_items)} 条。请根据 fetch 结果自行判断。"

        kept: list[NewsItem] = []
        rejected: list[tuple[NewsItem, str]] = []
        eval_map = {e["id"]: e for e in evaluated}

        for i, item in enumerate(self.news_items, 1):
            ev = eval_map.get(i)
            if ev is None:
                rejected.append((item, "LLM未返回评估"))
            elif ev.get("is_ad"):
                rejected.append((item, f"广告/营销: {ev.get('reason', '')}"))
            elif not ev.get("relevant", True):
                rejected.append((item, f"与AI无关: {ev.get('reason', '')}"))
            elif ev.get("score", 5) < 4:
                rejected.append((item, f"价值偏低(评分{ev.get('score')}): {ev.get('reason', '')}"))
            else:
                kept.append(item)

        self.news_items = kept

        lines = [f"评估完成：保留 {len(kept)} 条 / 过滤 {len(rejected)} 条"]
        for item, reason in rejected:
            lines.append(f"  ✗ [{reason}] {item.title[:50]}")
        for i, item in enumerate(kept, 1):
            ev = eval_map.get(self._orig_index(item, kept, evaluated), {})
            lines.append(f"  ✓ [{i}] (评分{ev.get('score','?')}) {item.title[:50]}")
        return "\n".join(lines)

    @staticmethod
    def _orig_index(item: NewsItem, kept: list[NewsItem], evaluated: list[dict]) -> int:
        """回推条目在原始评估结果中的 id。"""
        idx = kept.index(item) + 1
        for e in evaluated:
            if e.get("id") == idx:
                return idx
        return idx

    @staticmethod
    def _parse_eval_json(raw: str) -> list[dict[str, Any]]:
        if not raw:
            return []
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
        m = re.search(r"\[\s*\{.*?\}\s*\]", raw, flags=re.S)
        if m:
            try:
                data = json.loads(m.group())
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                pass
        return []

    def _tool_generate_article(self, index: int) -> str:
        if not self.news_items or index < 1 or index > len(self.news_items):
            return f"索引 {index} 无效，当前共 {len(self.news_items)} 条。"
        t0 = time.perf_counter()
        item = self.news_items[index - 1]
        item.version_a = build_version_a(item)
        elapsed = round(time.perf_counter() - t0, 2)
        self.timing_events.append({"label": f"  A版文案 [{index}]", "duration_s": elapsed, "level": 1})
        if item.version_a == AD_REJECT_MARKER:
            return f"[{index}] 大模型判定为广告，已跳过：{item.title[:50]}"
        preview = item.version_a[:250].replace("\n", "\\n")
        return f"[{index}] 公众号文案已生成：\n{preview}"

    def _tool_generate_video_prompt(self, index: int) -> str:
        if not self.news_items or index < 1 or index > len(self.news_items):
            return f"索引 {index} 无效，当前共 {len(self.news_items)} 条。"
        t0 = time.perf_counter()
        item = self.news_items[index - 1]
        item.version_b = build_version_b(item)
        elapsed = round(time.perf_counter() - t0, 2)
        self.timing_events.append({"label": f"  B版提示词 [{index}]", "duration_s": elapsed, "level": 1})
        if item.version_b == AD_REJECT_MARKER:
            return f"[{index}] 大模型判定为广告，已跳过：{item.title[:50]}"
        preview = item.version_b[:250].replace("\n", "\\n")
        return f"[{index}] 视频提示词已生成：\n{preview}"

    def _tool_save_report(self) -> str:
        valid = [it for it in self.news_items if it.version_a and it.version_a != AD_REJECT_MARKER]
        if not valid:
            return "无有效内容可保存。请先生成公众号文案或视频提示词。"
        files = save_to_txt(valid)
        return f"报告已保存：\n  A版(公众号): {files[0]}\n  B版(口播): {files[1]}"

    # ---------- LLM 交互 ----------

    def _call_llm_with_tools(self) -> dict[str, Any]:
        if not LLM_API_KEY or LLM_API_KEY == "在这里填写你的API_KEY":
            raise RuntimeError("LLM_API_KEY 未配置，Agent 无法运行。请设置 OPENAI_API_KEY 环境变量。")

        url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": LLM_MODEL,
            "messages": self.messages,
            "temperature": 0.3,
            "max_tokens": 2000,
            "tools": self.tools.get_schemas(),
            "tool_choice": "auto",
        }

        def _do_request() -> dict[str, Any]:
            session = _get_session()
            resp = session.post(url, headers=headers, json=payload, timeout=180)
            resp.raise_for_status()
            return resp.json()

        return retry_call(_do_request, action_name="Agent LLM 调用", retries=2, delay_seconds=5.0)

    # ---------- 主循环 ----------

    def run(self, task: str, max_steps: int = 10) -> str:
        """Agent 自主推理循环。"""
        self.messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": task},
        ]
        self.timing_events = []
        total_t0 = time.perf_counter()

        for step in range(1, max_steps + 1):
            step_t0 = time.perf_counter()
            logging.info("Agent 推理步骤 %s/%s", step, max_steps)

            try:
                response = self._call_llm_with_tools()
            except Exception as exc:
                logging.error("Agent LLM 调用失败：%s", exc)
                total_elapsed = round(time.perf_counter() - total_t0, 2)
                self._print_timing_report(total_elapsed)
                return f"任务中断：LLM 调用失败 — {exc}"

            step_elapsed = round(time.perf_counter() - step_t0, 2)
            choice = response["choices"][0]
            message = choice["message"]
            self.messages.append(message)

            tool_calls = message.get("tool_calls", [])
            if tool_calls:
                tool_names = ", ".join(tc["function"]["name"] for tc in tool_calls)
                self.timing_events.append({"label": f"Agent 编排 [步骤{step}] → {tool_names}", "duration_s": step_elapsed, "level": 0})

                # 并行执行同一步骤中的所有工具调用
                tasks: list[tuple[Any, str, dict[str, Any]]] = []
                for tc in tool_calls:
                    tool_name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except (json.JSONDecodeError, KeyError):
                        args = {}
                    logging.info("  → 调用工具：%s(%s)", tool_name, args)
                    tasks.append((tc, tool_name, args))

                tool_results: dict[str, str] = {}
                with ThreadPoolExecutor(max_workers=min(len(tasks), 8)) as executor:
                    future_map = {
                        executor.submit(self.tools.execute, tool_name, args): tc["id"]
                        for tc, tool_name, args in tasks
                    }
                    for future in as_completed(future_map):
                        tc_id = future_map[future]
                        try:
                            result = future.result()
                        except Exception as exc:
                            result = f"工具执行异常：{exc}"
                        tool_results[tc_id] = result

                for tc, tool_name, args in tasks:
                    result = tool_results[tc["id"]]
                    logging.info("  ← 工具结果：%.200s", result)
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    })
            else:
                content = message.get("content", "")
                self.timing_events.append({"label": f"Agent 编排 [步骤{step}] → 完成", "duration_s": step_elapsed, "level": 0})
                logging.info("Agent 任务完成（%s 步）", step)
                total_elapsed = round(time.perf_counter() - total_t0, 2)
                self._print_timing_report(total_elapsed)
                return content

        total_elapsed = round(time.perf_counter() - total_t0, 2)
        self._print_timing_report(total_elapsed)
        logging.warning("Agent 达到最大步数限制 %s", max_steps)
        return "达到最大步数限制，任务可能未完成。可尝试减少 TOP_N 或增加 max_steps。"

    def _print_timing_report(self, total_s: float) -> None:
        """打印格式化的耗时报告。"""
        if not self.timing_events:
            return
        lines = ["", "=" * 50, "  耗时统计", "=" * 50]
        for ev in self.timing_events:
            prefix = ev["label"]
            dur = ev["duration_s"]
            bar = "█" * max(1, int(dur * 5))
            lines.append(f"  {prefix:<38} {dur:>6.1f}s  {bar}")
        lines.append(f"  {'─' * 48}")
        lines.append(f"  {'总计':<38} {total_s:>6.1f}s")
        lines.append("=" * 50)
        logging.info("\n".join(lines))

    def _system_prompt(self) -> str:
        return f"""你是 AI 每日资讯处理助手（Agent），可调用工具自主完成任务。

建议流程：
1. fetch_today_news → 获取今日资讯
2. evaluate_news_items → 评估价值、过滤广告和低质内容
3. 在同一次响应中批量调用 generate_article + generate_video_prompt（可并行执行，提高效率）
4. save_daily_report → 保存

自主决策原则：
- 优先处理新闻价值最高的条目（控制在 TOP_N={TOP_N} 条以内）
- 生成内容时，将多个 generate_article/generate_video_prompt 放在同一轮 tool_calls 中，系统会自动并行执行
- 若生成内容质量不佳，可重新调用生成工具覆写
- 低分条目（<4）和不相关条目直接跳过
- 广告/营销内容绝不处理
- 完成后简要总结，不再调用工具"""


# =========================
# 5) 入口 & 定时调度
# =========================


def job() -> None:
    """每日任务：启动 Agent 自主完成日报生成。"""
    logging.info("%s 开始执行每日任务 %s", "=" * 30, "=" * 30)
    t0 = time.perf_counter()
    agent = AIAgent()
    result = agent.run(
        "请生成今日 AI 资讯日报，包含公众号文案（版本A）和短视频提示词（版本B）两个版本。"
    )
    total_s = round(time.perf_counter() - t0, 2)
    logging.info("Agent 返回：%s", (result or "(无文本输出)")[:500])
    logging.info("任务总耗时：%.1fs  |  %s 任务执行完成 %s", total_s, "=" * 30, "=" * 30)


def main() -> None:
    """启动后立即执行一次，随后每天 08:00 常驻自动运行。"""
    setup_logger()
    logging.info("AI Agent 程序已启动。先执行一次任务，然后每天 08:00 自动执行。")
    job()

    schedule.every().day.at("08:00").do(job)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()

