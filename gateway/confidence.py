class ConfidenceGate:
    """置信度闸类，支持 27B 模型打分与规则兜底机制。"""
    SYSTEM_CONF = "你是置信度评估员。判断给定回答的置信度，只输出一个 0 到 1 之间的小数，例如 0.8。不要输出任何其它文字。"

    def __init__(self, low=0.6, high=0.7, review_inference=None):
        """
        初始化置信度闸。
        :param low: 低置信度阈值，低于此值将被拦截。
        :param high: 高置信度阈值，高于此值视为高质量。
        :param review_inference: 27B 模型实例，用于语义置信度打分。若为 None 则仅使用规则兜底。
        """
        self.low = low
        self.high = high
        self.review_inference = review_inference

    def _get_uncertainty_keywords(self):
        """获取表示不确定性的关键词列表，用于规则兜底判断。"""
        return ['无法', '不确定', '没有找到', '抱歉', '不知道', '可能', '也许']

    def assess(self, text):
        """
        评估文本的置信度分数。
        优先调用 review_inference (27B) 进行语义打分，若不可用或解析失败则回退至规则兜底。
        :param text: 待评估的回答文本。
        :return: 0.0 到 1.0 之间的置信度分数。
        """
        # 优先尝试 27B 模型打分
        if self.review_inference is not None:
            try:
                raw = self.review_inference.chat(self.SYSTEM_CONF, f"回答：\n{text}\n\n请给出置信度分数。", num_predict=32)
                score = float(raw.strip())
                return max(0.0, min(1.0, score))
            except Exception:
                # 解析失败或调用异常，自动回退到规则兜底
                pass

        # 规则兜底逻辑
        if not text or not isinstance(text, str):
            return 0.3

        keywords = self._get_uncertainty_keywords()
        for kw in keywords:
            if kw in text:
                return 0.3

        if len(text) < 10:
            return 0.4

        length_score = 0.6 + (len(text) / 100.0) * 0.2
        word_count = len(text.split())
        if word_count > 20:
            length_score += 0.1

        return min(length_score, 0.9)

    def should_block(self, score):
        """
        判断是否应拦截当前置信度分数。
        :param score: 置信度分数。
        :return: 若分数低于 low 阈值则返回 True，否则返回 False。
        """
        return score < self.low

    def is_high(self, score):
        """
        判断当前置信度分数是否属于高质量。
        :param score: 置信度分数。
        :return: 若分数大于等于 high 阈值则返回 True，否则返回 False。
        """
        return score >= self.high