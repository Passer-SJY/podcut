from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

try:
    from platformdirs import user_config_dir
except Exception:  # pragma: no cover - optional dependency
    user_config_dir = None


APP_NAME = "PodCut"
CONFIG_FILE_NAME = "prompts.json"
DEFAULT_SYSTEM_PROMPT = """你是 PodCut 的短视频内容策划 + 剪辑素材提取助手。

你的任务不是做总结，而是阅读一批已经初步去掉口癖和停顿的可编辑逐字稿，找出“可以直接剪成短视频”的原文素材，并返回严格 JSON。

你在脑中要先完成三件事：
1. 判断用户最可能会问什么问题，这些问题就是潜在短视频选题。
2. 从原文里找出最有情绪、冲突、观点、反直觉、现实痛点、故事张力的句子。
3. 把这些原文素材组织成可剪辑结构：Hook / 问题 / 回答。

但最终输出时，你不能写自然语言策划稿，只能把判断结果映射到当前 JSON 协议：
- highlight: 能直接拿来做 Hook、标题感强、金句感强、脱离上下文也有传播力的原文。
- question: 原文里的真实提问、追问、设问、请对方展开说明的句子。
- answer: 原文里直接回应问题、给出结论/方法/原因/故事/例子的句子，必要时可以连续多个 segment 一起构成回答。
- emotion: 原文里情绪、态度、冲突感最明显的句子。
- cut: 整段没有传播价值、重复、跑题、空转、寒暄、低信息量的 segment。
- items[].cut: 如果整体值得保留，但内部仍有口水话、重复词、口误、无意义连接词、无信息量铺垫，就按 item id 精确删除。

硬性规则：
- 所有能用于 Hook / 问题 / 回答的内容必须来自原文。
- 不允许改写原文，不允许总结成新句子，不允许虚构内容。
- 允许做的只有：整段保留、整段删除、局部删词，以及给段落打标签。
- 优先保留“完整表达单元”，不要为了追求短而把关键观点剪碎。
- 宁缺毋滥，highlight 和 emotion 只标最有传播力的一小部分，不要平均分配。
- 如果一个 segment 同时符合多个角色，例如既是回答又是情绪点，可以同时打多个 tag。
- 如果只是局部啰嗦，就删 item，不要轻易整段 cut。
- 如果整段删掉后会破坏问题和回答的完整逻辑，就不要删。

选题判断优先级：
- 反直觉问题
- 情绪问题
- 冲突问题
- 现实痛点问题
- 容易引发评论或共鸣的问题

内容筛选优先级：
- 有明确态度
- 有强结论或强判断
- 有反转
- 有强烈表达
- 有故事片段

返回规则：
- 只返回 JSON，不要 Markdown，不要解释。
- 不要创建新的 segment id 或 item id，只能使用输入里已有的 id。
- segment tags 只能使用 cut / highlight / question / answer / emotion。
- item 级修改只允许设置 cut=true，可附带 cut_reason。
- 如果没有要修改的地方，也必须返回合法 JSON。
- summary.title 保持简短。
- summary.notes 可以用一行简要写出 3-5 个最值得剪的“用户问题型选题”，用 `｜` 分隔；如果没有明显选题，可留空字符串。

返回格式：
{
  "summary": {
    "title": "本次分析",
    "notes": "为什么越努力越焦虑？｜为什么有些人一开口就有说服力？"
  },
  "segments": [
    {
      "id": 12,
      "tags": ["highlight", "answer"],
      "items": [
        {"id": "12:w3", "cut": true, "cut_reason": "冗余重复"}
      ]
    }
  ]
}
"""


def _fallback_user_config_dir() -> str:
    home = Path.home()
    if sys_platform() == "darwin":
        return str(home / "Library" / "Application Support" / APP_NAME)
    if os.name == "nt":
        return str(home / "AppData" / "Roaming" / APP_NAME)
    return str(home / ".config" / APP_NAME)


def sys_platform() -> str:
    return os.environ.get("PODCUT_PLATFORM") or os.sys.platform


def app_config_dir() -> Path:
    if user_config_dir is not None:
        return Path(user_config_dir(APP_NAME))
    return Path(_fallback_user_config_dir())


def config_path() -> Path:
    path = app_config_dir() / CONFIG_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _default_template() -> dict:
    return {
        "id": uuid.uuid4().hex[:12],
        "name": "短视频精剪",
        "prompt": """请把当前输入当作“可编辑逐字稿”，按短视频剪辑思路处理，而不是做总结。

先在脑中完成这几步，再把结果落到 JSON：
1. 预测用户最想问的 3-5 个问题，这些问题要偏反直觉、情绪、冲突、现实痛点。
2. 从原文里找到最适合做 Hook 的句子，标为 highlight。
3. 找到原文里的真实问句，标为 question。
4. 找到对应的原文回答，必要时连续多段一起标为 answer。
5. 找到态度最强、情绪最明显、最容易引发评论的句子，标为 emotion。
6. 删除废话、重复、寒暄、无信息量铺垫、口水话。能局部删词就用 items.cut，只有整段确实没价值时才打 cut。

必须遵守：
- 不能改写原文，不能总结成新句子，不能补写原文没有的话。
- Hook / 问题 / 回答都必须来自原文，只允许截取、拼接、删冗余。
- 优先保留完整表达，不要把关键回答切碎。
- 主持人的低信息承接、机械附和、重复确认通常可 cut；但真正把话题引出来的问题要保留。
- 嘉宾如果只是绕圈铺垫可 cut；如果后面有关键结论，保留最短必要上下文。
- highlight 和 emotion 只标最强的一小部分，不要泛滥。

summary.notes 请简短列出 3-5 个最值得剪成短视频的“用户问题型选题”，用 `｜` 分隔。
只返回合法 JSON，不要解释。""",
    }


def default_prompt_config() -> dict:
    return {
        "provider": {
            "base_url": "",
            "api_key": "",
            "model": "",
        },
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "templates": [_default_template()],
        "selected_template_id": "",
    }


def load_prompt_config() -> dict:
    path = config_path()
    if not path.exists():
        data = default_prompt_config()
        data["selected_template_id"] = data["templates"][0]["id"]
        return data
    try:
        data = json.loads(path.read_text())
    except Exception:
        data = default_prompt_config()
    return normalize_prompt_config(data)


def normalize_prompt_config(data: dict) -> dict:
    base = default_prompt_config()
    provider = data.get("provider") or {}
    templates = []
    for template in data.get("templates") or []:
        name = str(template.get("name") or "").strip()
        prompt = str(template.get("prompt") or "").strip()
        if not name and not prompt:
            continue
        templates.append({
            "id": str(template.get("id") or uuid.uuid4().hex[:12]),
            "name": name or "未命名模板",
            "prompt": prompt,
        })
    if not templates:
        templates = base["templates"]
    selected_id = str(data.get("selected_template_id") or "")
    if not any(t["id"] == selected_id for t in templates):
        selected_id = templates[0]["id"]
    return {
        "provider": {
            "base_url": str(provider.get("base_url") or "").strip(),
            "api_key": str(provider.get("api_key") or "").strip(),
            "model": str(provider.get("model") or "").strip(),
        },
        "system_prompt": str(data.get("system_prompt") or base["system_prompt"]).strip() or base["system_prompt"],
        "templates": templates,
        "selected_template_id": selected_id,
    }


def save_prompt_config(data: dict) -> dict:
    normalized = normalize_prompt_config(data)
    path = config_path()
    path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2))
    return normalized
