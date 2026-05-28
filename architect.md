# AI 每日资讯抓取 — 项目架构与功能总结

## 项目概览

基于 **Tool-use Agent 架构**的 AI 资讯采集与内容生成工具。LLM 自主编排任务流程：抓取 RSS → 评估资讯价值 → 生成公众号文案 + 短视频提示词 → 保存报告。输出双版本：**公众号图文文案**和**剪映AI视频提示词**。

## 技术栈

| 层面 | 技术 |
|------|------|
| 语言 | Python 3.10+ |
| 架构模式 | Tool-use Agent（OpenAI function calling） |
| RSS 解析 | `feedparser` |
| HTTP 请求 | `requests` |
| 定时调度 | `schedule`（每日 08:00 触发） |
| 大模型 API | OpenAI Chat Completions 兼容接口（默认阿里百炼 `qwen3.6-plus`） |

## 目录结构

```
AI最新资讯抓取/
├── main.py                 # 主程序（约 760 行，单文件 Agent）
├── requirements.txt        # 依赖清单
├── architect.md            # 架构文档
├── Try.py                  # 临时调试脚本
├── logs/
│   └── ai_daily.log        # 运行日志
├── 公众号文案/
│   └── AI_Daily_YYYY-MM-DD_A.txt   # 版本A：干货总结
├── 口播文案/
│   └── AI_Daily_YYYY-MM-DD_B.txt   # 版本B：视频提示词
└── .venv/                  # Python 虚拟环境
```

## Agent 架构

```
                    ┌─────────────────────────┐
                    │      AIAgent.run()       │
                    │   "生成今日AI资讯日报"    │
                    └────────────┬────────────┘
                                 ↓
              ┌──────────────────────────────────┐
              │        Agent 推理循环             │
              │                                  │
              │  System Prompt (含工具定义)       │
              │       ↓                          │
              │  LLM 思考 → 决定调用哪个 Tool     │
              │       ↓                          │
              │  执行 Tool → 结果反馈给 LLM       │
              │       ↓                          │
              │  LLM 继续思考 → 直到输出文本      │
              └──────────────────────────────────┘
                                 ↓
              5 个 LLM 可调用工具 (Tool Registry)
              ┌──────────────────────────────────┐
              │ fetch_today_news      抓取 RSS   │
              │ evaluate_news_items   价值评估   │
              │ generate_article      生成 A 版  │
              │ generate_video_prompt 生成 B 版  │
              │ save_daily_report     保存报告   │
              └──────────────────────────────────┘
```

## 核心模块

### 1. Agent 框架层

| 类/函数 | 行号 | 功能 |
|---------|------|------|
| `Tool` | dataclass | 工具定义：name / description / parameters(JSON Schema) / func |
| `ToolRegistry` | class | 工具注册中心：注册、导出 OpenAI tool schema、执行 |
| `AIAgent` | class | Agent 主类：工具注册、推理循环、LLM 交互 |

### 2. Agent 推理循环 (`AIAgent.run()`)

```
1. 构建 messages: [system_prompt, user_task]
2. 循环 (最多 10 步):
   a. 调用 LLM（带 tools 参数）
   b. 若返回 tool_calls → 逐个执行 → 结果追加到 messages
   c. 若返回纯文本 → 任务完成
3. 超步数 → 强制终止并报告
```

### 3. 五个工具

| 工具 | 参数 | 内部调用 |
|------|------|----------|
| `fetch_today_news` | 无 | `fetch_today_relevant_news()` |
| `evaluate_news_items` | 无 | `call_llm()` 评分 + 过滤 |
| `generate_article` | `index: int` | `build_version_a()` |
| `generate_video_prompt` | `index: int` | `build_version_b()` |
| `save_daily_report` | 无 | `save_to_txt()` |

### 4. 数据处理函数（被 Tool 调用）

| 函数 | 功能 |
|------|------|
| `fetch_today_relevant_news()` | 遍历 RSS 源 → 按日期过滤 → 去重 → 排序 → 取 TOP_N |
| `build_version_a()` | 单条资讯 → LLM 生成公众号干货总结（120-220 字） |
| `build_version_b()` | 单条资讯 → LLM 生成剪映视频提示词（4 段式结构） |
| `save_to_txt()` | 按日期输出 A/B 两个 txt 文件 |
| `call_llm()` | 底层 LLM API 调用（被工具内部使用） |

### 5. 辅助模块

| 函数 | 功能 |
|------|------|
| `clean_text()` | 清除 HTML 标签和多余空白 |
| `parse_entry_datetime()` | 多策略解析 RSS 条目时间 |
| `is_today()` | 判断是否今天发布 |
| `normalize_title()` / `deduplicate_items()` | 标题归一化 + 去重 |
| `retry_call()` | 通用重试包装器（指数退避） |
| `setup_logger()` | 日志配置（控制台 + 文件） |

## Agent 自主决策能力

相比改造前的硬编码流水线，Agent 现在可以：

1. **内容筛选**：不只按日期，LLM 评估每条资讯的 AI 相关度、新闻价值、是否广告
2. **加工策略**：对高价值资讯深度生成，低质内容直接跳过
3. **质量自检**：生成后可自主判断质量，不满意则重新调用生成工具覆写
4. **流程编排**：不再固定顺序，Agent 自主决定最优执行路径

## 输出格式

**版本 A（公众号文案）：** 精简干货总结，120-220 字，信息密度高，末尾附原文链接。

**版本 B（口播文案）：** 结构化剪映 AI 视频提示词：
1. 口播文案 — 节奏紧凑、易懂、少术语
2. 画面风格 — 未来科技风、蓝紫霓虹色调
3. 科技感背景 — 数据流、芯片纹理、粒子网格
4. 配音要求 — 快语速、清晰表达、合适情绪

## 配置项

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `OPENAI_API_KEY` | (需填写) | LLM API 密钥 |
| `LLM_BASE_URL` | `dashscope.aliyuncs.com/compatible-mode/v1` | API 地址 |
| `LLM_MODEL` | `qwen3.6-plus` | 模型名称 |
| `TOP_N` | `5` | 每日处理上限 |

## 运行方式

```bash
pip install -r requirements.txt
setx OPENAI_API_KEY "你的密钥"
python main.py
```

## 设计特点

1. **Tool-use Agent**：LLM 自主编排流程，非硬编码流水线
2. **OpenAI 原生 function calling**：无需额外框架，兼容所有 OpenAI 风格 API
3. **自主决策**：内容筛选、质量自检、灵活编排
4. **单文件架构**：所有逻辑集中在 `main.py`，零额外依赖
5. **健壮容错**：重试机制、降级兜底、广告过滤、解析失败保护
6. **纯配置驱动**：RSS 源、模型、API 全可通过环境变量替换
