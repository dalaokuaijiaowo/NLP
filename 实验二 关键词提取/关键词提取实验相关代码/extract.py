import jieba
import jieba.posseg as pseg
import numpy as np
from collections import Counter

def extract_keywords_by_freq_position(text, topk=8, alpha=2.0):
    """
    结合词频和位置信息的关键词提取
    alpha: 位置权重系数，控制位置影响程度
    """
    
    # 1. 文本预处理：分词+词性过滤
    words = []
    positions = []  # 记录每个词首次出现的位置
    pos_tags = ['n', 'nz', 'v', 'vn', 'a']  # 保留名词、动词、形容词
    
    seg = pseg.cut(text)
    word_pos_dict = {}  # 记录每个词的首次出现位置
    
    for i, (word, flag) in enumerate(seg):
        if len(word) > 1 and flag in pos_tags:  # 只保留实词
            words.append(word)
            if word not in word_pos_dict:  # 只记录首次出现位置
                word_pos_dict[word] = i / len(text)  # 归一化位置 [0,1]
    
    if not words:
        return []
    
    # 2. 计算词频(TF)
    word_freq = Counter(words)
    total_words = len(words)
    
    # 3. 计算综合得分
    word_scores = {}
    
    for word, freq in word_freq.items():
        # 词频得分（归一化）
        tf_score = freq / total_words
        
        # 位置得分：考虑开头和结尾的重要性
        pos = word_pos_dict[word]
        # 距离文本开头和结尾的相对位置权重
        start_weight = 1 - pos  # 越靠近开头权重越高
        end_weight = pos        # 越靠近结尾权重越高
        position_weight = 1 + alpha * max(start_weight, end_weight)
        
        # 综合得分 = 词频 × 位置权重
        combined_score = tf_score * position_weight
        word_scores[word] = combined_score
    
    # 4. 按得分排序并返回topk
    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 输出详细计算过程（用于分析）
    print("=" * 60)
    print("词频+位置方法详细计算过程：")
    print("-" * 60)
    for word, score in sorted_words[:12]:  # 多显示几个看过程
        tf = word_freq[word]/total_words
        pos = word_pos_dict[word]
        pos_weight = 1 + alpha * max(1-pos, pos)
        print(f"{word:8} | 频次: {word_freq[word]:2d} | 位置: {pos:.3f} | TF: {tf:.4f} | 位置权重: {pos_weight:.3f} | 综合: {score:.6f}")
    
    return [word for word, score in sorted_words[:topk]]

# 测试文本
test_text = """本发明公开了一种永磁电机驱动的纯电动大巴车坡道起步防溜策略，即本策略当制动踏板已踩下、永磁电机转速小于设定值并持续一定时间，整车控制单元产生一个刹车触发信号，当油门踏板开度小于设定值，且档位装置为非空档时，电机控制单元产生一个防溜功能使能信号并自动进入防溜控制使永磁电机进入转速闭环控制于某个目标转速，若整车控制单元检测到制动踏板仍然踩下，则限制永磁电机输出力矩，否则，恢复永磁电机输出力矩；当整车控制单元检测到油门踏板开度大于设置值、档位装置为空档或手刹装置处于驻车位置，则退出防溜控制，同时切换到力矩控制。本策略无需更改现有车辆结构或添加辅助传感器等硬件设备，实现车辆防溜目的。"""

# 执行提取
print("结合词频和位置的关键词提取结果：")
keywords_custom = extract_keywords_by_freq_position(test_text, topk=8)
print("\n最终提取的8个关键词：")
print(" | ".join(keywords_custom))