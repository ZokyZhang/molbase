import time
import json
from typing import Any, Dict, Tuple, List

# 模块：gateway/flywheel.py
# 功能：飞轮触发逻辑，对治 MolBase harvest=0 责任真空
# 依赖：molbase_client, exec_inference, review_inference (外部注入)

class Flywheel:
    # 9B 提炼助手系统提示
    SYSTEM_EXTRACT = "你是知识提炼助手。从会话转录中提炼出值得沉淀的新知识，输出一段精炼的知识描述。若无值得沉淀的内容，只输出一个'无'字。"
    # 27B 审批员系统提示
    SYSTEM_APPROVE = "你是审批员。判断候选知识是否有价值值得沉淀，只输出一行'有价值'或'无价值'；若'有价值'，另起一行输出标题，再一行输出逗号分隔的标签。"
    # 会话转录最大字符数：防止超长转录超过 9B context（8192 token）触发 Ollama 400。
    # 保留尾部（最近内容），丢弃更早的头部。
    MAX_TRANSCRIPT_CHARS = 6000

    def __init__(self, exec_inference, review_inference, molbase_client, idle_timeout: int = 300, telemetry=None):
        self.exec_inference = exec_inference
        self.review_inference = review_inference
        self.molbase_client = molbase_client
        self.idle_timeout = idle_timeout
        self.telemetry = telemetry  # 可选：飞轮监测埋点（None 则不埋点，向后兼容）
        self._last_active = time.time()
        self._seq = 0  # 进程内自增序号，保证 entry_id 唯一（毫秒时间戳仍可能同毫秒碰撞）

    def touch(self):
        """更新最后活跃时间，防止会话因短暂空闲被误判为结束。"""
        self._last_active = time.time()

    def is_idle(self) -> bool:
        """检查当前会话是否已达到空闲超时阈值。"""
        return (time.time() - self._last_active) > self.idle_timeout

    def _parse_verdict(self, verdict: str, candidate: str) -> Tuple[str, List[str]]:
        """
        解析 27B 评价模型的返回文本，提取标题和标签。
        逻辑：按行分割，跳过首行（判定行）；第二行非空作为 title；第三行按逗号分隔作为 tags。
        若解析失败（行数不足），title 取 candidate 前 20 字符，tags 取空列表。
        """
        lines = verdict.strip().split('\n')
        if len(lines) < 3:
            return candidate[:20], []
        
        title = lines[1].strip() if len(lines) > 1 else ""
        tags_line = lines[2].strip() if len(lines) > 2 else ""
        tags = [t.strip() for t in tags_line.split(',') if t.strip()]
        
        return title, tags

    def _record(self, session_id: str, status: str, reason: str, entry_id: str,
                title: str, candidate: str, tags: List[str], start_ts: float):
        """
        飞轮事件埋点。telemetry 为 None 时静默跳过（向后兼容，不影响既有单测）。
        """
        if self.telemetry is not None:
            duration_ms = (time.time() - start_ts) * 1000
            self.telemetry.record_flywheel(
                session_id, status, reason, entry_id, title, candidate, tags, duration_ms)

    def on_session_end(self, session_id: str, transcript: str) -> Dict[str, Any]:
        """
        会话结束时的完整三层处理逻辑：
        1. 9B 提炼候选新知识。
        2. 27B 评价候选知识价值。
        3. 有价值则 ingest 回写，无价值则丢弃。
        全程埋点飞轮事件，供监测体系验证飞轮是否真实闭环。
        """
        start_ts = time.time()
        # 裁剪超长转录（保留尾部最近内容），避免超过 9B context 触发 Ollama 400 导致静默丢弃
        transcript = transcript or ""
        if len(transcript) > self.MAX_TRANSCRIPT_CHARS:
            transcript = transcript[-self.MAX_TRANSCRIPT_CHARS:]

        # 第一层：9B 提炼候选
        candidate = self.exec_inference.chat(
            self.SYSTEM_EXTRACT, 
            f"会话转录：\n{transcript}\n\n请提炼候选新知识。", 
            num_predict=512
        )
        
        # 若候选为空或为"无"，直接丢弃
        if not candidate or candidate.strip().rstrip("。. ") == "无":
            self._record(session_id, "discarded", "no_candidate", None, "", candidate, [], start_ts)
            return {"status": "discarded", "reason": "no_candidate", "session_id": session_id}
        
        # 第二层：27B 评价
        verdict = self.review_inference.chat(
            self.SYSTEM_APPROVE, 
            f"候选知识：\n{candidate}\n\n请判断是否有价值。", 
            num_predict=256
        )
        
        # 第三层：回写或丢弃
        # 精确判定首行是否为"有价值"，避免"这不是有价值"等子串误判
        first_line = verdict.strip().split("\n")[0].strip() if verdict else ""
        if first_line.startswith("有价值"):
            title, tags = self._parse_verdict(verdict, candidate)
            self._seq += 1
            entry_id = f"{session_id}_{int(time.time() * 1000)}_{self._seq}"
            # 回写时打 source=flywheel 标记，双保险「可区分」飞轮条目与种子条目
            result = self.molbase_client.ingest(entry_id, title, candidate, tags, meta={"source": "flywheel"})
            # 校验回写结果：失败（含 "error"）时如实上报，避免"harvested"谎报导致飞轮假闭环
            if isinstance(result, dict) and result.get("error"):
                self._record(session_id, "ingest_failed", None, entry_id, title, candidate, tags, start_ts)
                return {"status": "ingest_failed", "session_id": session_id,
                        "entry_id": entry_id, "error": result["error"]}
            self._record(session_id, "harvested", None, entry_id, title, candidate, tags, start_ts)
            return {"status": "harvested", "session_id": session_id, "entry_id": entry_id}
        else:
            self._record(session_id, "discarded", "no_value", None, "", candidate, [], start_ts)
            return {"status": "discarded", "reason": "no_value", "session_id": session_id}

    def check_idle_timeout(self, session_id: str, transcript: str) -> Dict[str, Any]:
        """
        检查会话是否因空闲超时而结束，若是则触发 on_session_end 进行知识沉淀。
        返回结构与 on_session_end 保持一致。
        """
        if self.is_idle():
            return self.on_session_end(session_id, transcript)
        return {"status": "active", "message": "会话未超时，无需触发 harvest"}