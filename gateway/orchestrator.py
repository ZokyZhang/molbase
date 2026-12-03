
import time
from typing import List, Any, Tuple

class Orchestrator:
    SYSTEM_EXEC = "你是一个专业的任务执行助手，请根据用户指令和上下文信息，生成精炼、准确的结论。"
    # 复核层必须输出「干净正文」，严禁输出"复核分析/原问题/修改建议"等过程性元评论，
    # 否则下游置信度模型会把元评论判为低置信并误拦截
    SYSTEM_REVIEW = "你是一个严谨的复核助手。请复核以下内容的准确性与逻辑，然后直接输出修正后的最终答案正文。禁止输出'复核分析''原问题''修改建议'等任何过程性说明或元评论，只输出最终答案本身。"
    SYSTEM_APPROVE = "你是审批员。判断给定的候选知识是否有价值并值得沉淀，只输出一行结论'有价值'或'无价值'，若'有价值'另起一行输出标题，再一行输出逗号分隔的标签。"

    def __init__(self, exec_inference, review_inference, molbase_client, router, budget=None, telemetry=None):
        self.exec_inference = exec_inference
        self.review_inference = review_inference
        self.molbase_client = molbase_client
        self.router = router
        self.budget = budget
        self.telemetry = telemetry  # 可选：查询事件埋点（None 则不埋点，向后兼容）
        self.last_query_rowid = None  # 最近一次查询埋点的 rowid，供 server 补记置信度/耗时

    MAX_CONTEXT_ITEMS = 2
    MAX_ITEM_CHARS = 2000
    MAX_CONTEXT_CHARS = 4000

    def build_exec_prompt(self, pipeline, query, retrieved) -> str:
        items = []
        if isinstance(retrieved, dict):
            items = retrieved.get("results", [])
        elif retrieved:
            items = list(retrieved)

        context_items = []
        total = 0
        for item in items[:self.MAX_CONTEXT_ITEMS]:
            text = item["content"] if isinstance(item, dict) and "content" in item else str(item)
            text = (text or "")[:self.MAX_ITEM_CHARS]
            if total + len(text) > self.MAX_CONTEXT_CHARS:
                text = text[:self.MAX_CONTEXT_CHARS - total]
            if text:
                context_items.append(text)
                total += len(text)
            if total >= self.MAX_CONTEXT_CHARS:
                break

        context_str = "\n".join(context_items) if context_items else "无相关上下文信息。"
        prompt = f"任务类型：{pipeline}\n用户查询：{query}\n参考上下文：\n{context_str}\n\n请基于以上信息生成回答。"
        if self.budget is not None:
            prompt = self.budget.trim(prompt)
        return prompt

    def execute(self, pipeline, query, retrieved) -> str:
        prompt = self.build_exec_prompt(pipeline, query, retrieved)
        result = self.exec_inference.chat(self.SYSTEM_EXEC, prompt, num_predict=512)
        return result

    def review(self, content, query) -> str:
        prompt = f"待复核内容：{content}\n原始查询：{query}\n\n请直接输出修正后的最终答案正文。"
        result = self.review_inference.chat(self.SYSTEM_REVIEW, prompt, num_predict=512)
        return result

    def approve_and_writeback(self, entry_id, content) -> bool:
        prompt = f"候选知识：\n{content}\n\n请判断是否有价值。"
        response = self.review_inference.chat(self.SYSTEM_APPROVE, prompt, num_predict=256)
        lines = response.strip().split("\n")
        valuable = False
        title = entry_id
        tags = []
        first_line = lines[0].strip()
        if first_line == "有价值":
            valuable = True
            if len(lines) > 1:
                for line in lines[1:]:
                    if line.strip():
                        title = line.strip()
                        break
            tag_line = ""
            for line in lines:
                if "标签" in line or "," in line:
                    tag_line = line
                    break
            if tag_line:
                if "标签：" in tag_line:
                    tag_content = tag_line.split("标签：", 1)[1]
                else:
                    tag_content = tag_line
                tags = [t.strip() for t in tag_content.split(",") if t.strip()]
        if valuable:
            self.molbase_client.ingest(entry_id, title, content, tags)
            return True
        return False

    def run(self, query, session_id=None) -> Tuple[str, str]:
        start_ts = time.time()
        pipeline, retrieved = self.router.route(query)
        final_content = self.execute(pipeline, query, retrieved)
        reviewed_content = self.review(final_content, query)

        # 查询事件埋点：记录命中条目与 token 信息，供监测体系做「可区分」分析
        self.last_query_rowid = None
        if self.telemetry is not None:
            hit_entry_ids = []
            rewritten = query
            actual_tokens = 0
            baseline_tokens = 0
            if isinstance(retrieved, dict):
                rewritten = retrieved.get("rewritten", query)
                actual_tokens = retrieved.get("token_estimate", 0) or 0
                baseline_tokens = retrieved.get("baseline_tokens", 0) or 0
                for item in retrieved.get("results", []):
                    if isinstance(item, dict) and item.get("entry_id"):
                        hit_entry_ids.append(item["entry_id"])
            self.last_query_rowid = self.telemetry.record_query(
                query, rewritten, pipeline, hit_entry_ids,
                actual_tokens, baseline_tokens, start_ts)

        return (reviewed_content, pipeline)
