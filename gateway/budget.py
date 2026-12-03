class BudgetGate:
    def __init__(self, input_budget=4000, output_budget=512):
        self.input_budget = input_budget
        self.output_budget = output_budget
        self._output_consumed = 0

    def estimate_tokens(self, text):
        '''
        估算文本的 token 数量。
        逻辑：文本长度乘以 0.6 并取整。
        '''
        return int(len(text) * 0.6)

    def check(self, input_text):
        '''
        检查输入文本是否超预算。
        若估算 token 数超过 input_budget，返回 False；否则返回 True。
        '''
        estimated = self.estimate_tokens(input_text)
        if estimated > self.input_budget:
            return False
        return True

    def trim(self, input_text):
        '''
        对输入文本进行滑动窗口裁剪。
        若输入未超预算，原样返回；若超预算，按比例截断至预算内（保留开头部分）。
        
        参数:
            input_text (str): 待处理的输入文本。
        
        返回:
            str: 处理后的文本。若未超预算返回原文本，若超预算返回截断后的文本。
        '''
        estimated = self.estimate_tokens(input_text)
        if estimated <= self.input_budget:
            return input_text
        else:
            max_chars = int(self.input_budget / 0.6)
            return input_text[:max_chars]

    def charge(self, text):
        '''
        对输出文本进行记账并检查是否超预算。
        若累计消耗超过 output_budget，返回 False；否则更新消耗量并返回 True。
        '''
        consumed = self.estimate_tokens(text)
        total_output = self._output_consumed + consumed
        if total_output > self.output_budget:
            return False
        self._output_consumed = total_output
        return True