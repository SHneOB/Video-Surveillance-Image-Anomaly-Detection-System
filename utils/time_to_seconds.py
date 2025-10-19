class time_to_seconds():
    def time_to_seconds(self, time_str):
        # 将"MM:SS"转换为总秒数
        m, s = map(int, time_str.split(':'))
        return m * 60 + s
